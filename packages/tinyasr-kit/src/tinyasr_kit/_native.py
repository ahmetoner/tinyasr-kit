"""ctypes bindings for the C API of TinyASR (include/tinyasr.h and include/tinylid.h)."""

import ctypes
import json
import os
import sys
import weakref
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import numpy as np

# The C API version these bindings are written for, see tinyasr_version() in tinyasr.h
API_VERSION = 10
ERROR_SIZE = 512
# Audio is handed over in pieces so that segments become available while the rest is still being recognized
CHUNK_SAMPLES = 5 * 16000

_PTR, _STR, _SIZE = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
_U32, _I32, _FLOAT = ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
_SIGNATURES = {
    "tinyasr_version": (_U32, []),
    "tinyasr_load_file": (_PTR, [_STR, _STR, _STR, _SIZE]),
    "tinyasr_set_para_file": (_I32, [_PTR, _STR, _STR, _SIZE]),
    "tinyasr_set_threads": (None, [_PTR, _U32]),
    "tinyasr_free": (None, [_PTR]),
    "tinyasr_file_new": (_PTR, [_PTR, _STR, _U32, _STR, _SIZE]),
    "tinyasr_file_set_context": (None, [_PTR, _STR, _STR, _STR, _FLOAT]),
    "tinyasr_file_push": (None, [_PTR, _PTR, _SIZE]),
    "tinyasr_file_finish": (None, [_PTR]),
    "tinyasr_file_next": (_STR, [_PTR]),
    "tinyasr_file_free": (None, [_PTR]),
    "tinylid_load": (_PTR, [_STR, _SIZE]),
    "tinylid_free": (None, [_PTR]),
    "tinylid_set_vad": (_I32, [_PTR, _STR, _SIZE]),
    "tinylid_set_threads": (None, [_PTR, _U32]),
    "tinylid_detect": (_I32, [_PTR, _PTR, _SIZE, _STR, _STR, _SIZE, ctypes.POINTER(_FLOAT)]),
}


class NativeError(RuntimeError):
    """The TinyASR library is missing, or rejected a model file or a request."""


def _library_path() -> Path:
    name = {"win32": "tinyasr.dll", "darwin": "libtinyasr.dylib"}.get(sys.platform, "libtinyasr.so")
    path = Path(os.getenv("TINYASR_LIBRARY") or Path(__file__).with_name(name))
    if not path.exists():
        raise NativeError(f"The TinyASR library was not found at {path}")
    return path


@cache
def library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_library_path()))
    for name, (result, arguments) in _SIGNATURES.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if lib.tinyasr_version() != API_VERSION:
        raise NativeError(f"TinyASR has API version {lib.tinyasr_version()}, but version {API_VERSION} is required")
    return lib


def _c_string(text: str | None) -> bytes | None:
    # A NUL would silently cut the text short in C
    return text.replace("\0", " ").encode() if text else None


def _samples(audio: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(audio, dtype=np.float32)


class Recognizer:
    """A loaded speech model, freed when it is garbage collected. Several threads can use it at the same time."""

    def __init__(self, model: Path, vad: Path, paragraphs: Path | None, threads: int):
        self._lib = library()
        error = ctypes.create_string_buffer(ERROR_SIZE)
        self._handle = self._lib.tinyasr_load_file(os.fsencode(model), os.fsencode(vad), error, ERROR_SIZE)
        if not self._handle:
            raise NativeError(f"Could not load {model.name}: {error.value.decode()}")
        weakref.finalize(self, self._lib.tinyasr_free, self._handle)
        if paragraphs and not self._lib.tinyasr_set_para_file(self._handle, os.fsencode(paragraphs), error, ERROR_SIZE):
            raise NativeError(f"Could not load {paragraphs.name}: {error.value.decode()}")
        self._lib.tinyasr_set_threads(self._handle, threads)

    def transcribe(
        self,
        audio: np.ndarray,
        language: str,
        beam_size: int,
        keywords: str | None = None,
        prompt: str | None = None,
    ) -> Iterator[list[dict]]:
        """
        Yields the recognized pieces, about a sentence each, as lists of {"text", "start", "end"} words. "join": true
        marks a word written without a space before it, and "\\n" or "\\n\\n" as text marks a line or paragraph break.
        """
        error = ctypes.create_string_buffer(ERROR_SIZE)
        file = self._lib.tinyasr_file_new(self._handle, language.encode(), beam_size, error, ERROR_SIZE)
        if not file:
            raise NativeError(error.value.decode())
        try:
            # TinyASR gives the title the highest weight, then the caption
            if keywords or prompt:
                self._lib.tinyasr_file_set_context(file, _c_string(keywords), None, _c_string(prompt), 0.0)
            for start in range(0, len(audio), CHUNK_SAMPLES):
                chunk = _samples(audio[start : start + CHUNK_SAMPLES])
                self._lib.tinyasr_file_push(file, chunk.ctypes.data, len(chunk))
                yield from self._ready_pieces(file)
            self._lib.tinyasr_file_finish(file)
            yield from self._ready_pieces(file)
        finally:
            self._lib.tinyasr_file_free(file)

    def _ready_pieces(self, file) -> Iterator[list[dict]]:
        while (piece := self._lib.tinyasr_file_next(file)) is not None:
            yield json.loads(piece)


class LanguageIdentifier:
    """tinylid, the spoken language identification model. It can be shared between threads."""

    def __init__(self, model: Path, vad: Path, threads: int):
        self._lib = library()
        data = model.read_bytes()
        self._handle = self._lib.tinylid_load(data, len(data))
        if not self._handle:
            raise NativeError(f"Could not load {model.name}")
        weakref.finalize(self, self._lib.tinylid_free, self._handle)
        data = vad.read_bytes()
        if self._lib.tinylid_set_vad(self._handle, data, len(data)) != 0:
            raise NativeError(f"Could not load {vad.name}")
        self._lib.tinylid_set_threads(self._handle, threads)

    def detect(self, audio: np.ndarray, candidates: list[str]) -> tuple[str, float] | None:
        """Returns the most likely candidate and its probability among them, or None when nobody speaks."""
        samples = _samples(audio)
        language, probability = ctypes.create_string_buffer(64), _FLOAT()
        status = self._lib.tinylid_detect(
            self._handle, samples.ctypes.data, len(samples), ",".join(candidates).encode(),
            language, len(language), ctypes.byref(probability),
        )  # fmt: skip
        if status < 0:
            raise NativeError("Language identification failed")
        return (language.value.decode(), probability.value) if status else None
