import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from tinyasr_kit import _native
from tinyasr_kit.audio import SAMPLE_RATE, AudioSource, load_audio
from tinyasr_kit.downloads import default_model_dir
from tinyasr_kit.languages import find_language
from tinyasr_kit.models import LANGUAGE_ID_FILE, MODEL_FILES, PARAGRAPH_FILE, VAD_FILE, fetch_model
from tinyasr_kit.results import Segment, Transcript, Word

logger = logging.getLogger(__name__)

# tinylid listens to at most 30 seconds of speech, so a minute of audio is enough unless nobody speaks in it
DETECTION_WINDOW = 60 * SAMPLE_RATE


class UnsupportedLanguageError(ValueError):
    pass


class DetectedLanguage(NamedTuple):
    code: str
    # Among the languages to choose from
    probability: float


def default_threads() -> int:
    """All CPUs this process may use, but at most 4."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(available, 4)


class Transcriber:
    """
    Transcribes audio in the language spoken in it. Models are downloaded and loaded when they are first needed.
    It can be shared between threads.

    languages: the languages to expect, as codes ("en", "zh-Hant") or English names. Language detection only chooses
        among them, which makes it more accurate. By default all languages are possible.
    paragraphs: whether to split long transcripts into paragraphs.
    max_loaded_models: how many speech models to keep in memory, of about 50 MB each. A model covers 1 to 12 languages.
    model_dir: where the models are stored, by default ~/.cache/tinyasr.
    """

    def __init__(
        self,
        languages: Iterable[str] | None = None,
        *,
        threads: int | None = None,
        paragraphs: bool = True,
        max_loaded_models: int = 4,
        model_dir: str | os.PathLike | None = None,
    ):
        self.languages = self._find_languages(languages, MODEL_FILES) if languages else list(MODEL_FILES)
        self.threads = threads or default_threads()
        self.paragraphs = paragraphs
        self.max_loaded_models = max(1, max_loaded_models)
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self._recognizers: OrderedDict[str, _native.Recognizer] = OrderedDict()
        self._identifier: _native.LanguageIdentifier | None = None
        self._lock = Lock()

    def transcribe(self, audio: AudioSource, language: str | None = None, **options) -> Transcript:
        """Transcribes a file or array. See stream() for the options, and load_audio() for what audio can be."""
        audio = load_audio(audio)
        segments = list(self.stream(audio, language, **options))
        return Transcript(segments, segments[0].language if segments else None, len(audio) / SAMPLE_RATE)

    def stream(
        self,
        audio: AudioSource,
        language: str | None = None,
        *,
        beam_size: int = 1,
        keywords: Iterable[str] = (),
        prompt: str | None = None,
    ) -> Iterator[Segment]:
        """
        Yields the segments as soon as they are recognized.

        language: a code or English name. By default the language is detected at the beginning of the speech.
        beam_size: more than 1, e.g. 4, is slightly more accurate for clear speech, but can lose whole sentences of
            fast speech (https://github.com/dkaraush/tinyasr/issues/91).
        keywords: names and terms that are likely to be said, to get their spelling right.
        prompt: text about the recording, whose words are also considered more likely.
        """
        audio = load_audio(audio)
        if language is not None:
            language = self._find_languages([language], MODEL_FILES)[0]
        elif len(self.languages) == 1:
            language = self.languages[0]
        elif detected := self.detect_language(audio):
            language = detected.code
        else:
            return
        recognizer = self._recognizer(MODEL_FILES[language])
        for piece in recognizer.transcribe(audio, language, beam_size, ", ".join(keywords), prompt):
            if words := _build_words(piece):
                yield Segment(words, language)

    def detect_language(self, audio: AudioSource, languages: Iterable[str] | None = None) -> DetectedLanguage | None:
        """
        Returns the language spoken first, or None if there is no speech. It is chosen among the given languages, by
        default those of the transcriber. At least 3 seconds of speech are needed for a reliable result.
        """
        audio = load_audio(audio)
        candidates = self._find_languages(languages, MODEL_FILES) if languages else self.languages
        identifier = self._load_identifier()
        for start in range(0, len(audio), DETECTION_WINDOW):
            if detected := identifier.detect(audio[start : start + DETECTION_WINDOW], candidates):
                logger.debug("Detected language %s (%.2f)", *detected)
                return DetectedLanguage(*detected)
        return None

    @staticmethod
    def _find_languages(values: Iterable[str], available: Iterable[str]) -> list[str]:
        if isinstance(values, str):
            raise TypeError("languages must be a list, not a string")
        codes = {}
        for value in values:
            code = find_language(value, available)
            if code is None:
                raise UnsupportedLanguageError(f"Unsupported language: {value}")
            codes[code] = None
        return list(codes)

    def _load_identifier(self) -> _native.LanguageIdentifier:
        with self._lock:
            if self._identifier is None:
                self._identifier = _native.LanguageIdentifier(
                    fetch_model(LANGUAGE_ID_FILE, self.model_dir), fetch_model(VAD_FILE, self.model_dir), self.threads
                )
            return self._identifier

    def _recognizer(self, name: str) -> _native.Recognizer:
        with self._lock:
            if name not in self._recognizers:
                # A dropped model that another thread still uses is only freed when that thread is done
                while len(self._recognizers) >= self.max_loaded_models:
                    self._recognizers.popitem(last=False)
                self._recognizers[name] = _native.Recognizer(
                    fetch_model(name, self.model_dir), fetch_model(VAD_FILE, self.model_dir),
                    fetch_model(PARAGRAPH_FILE, self.model_dir) if self.paragraphs else None, self.threads,
                )  # fmt: skip
            self._recognizers.move_to_end(name)
            return self._recognizers[name]


def _build_words(piece: list[dict]) -> list[Word]:
    words, line_break = [], ""
    for item in piece:
        if not item["text"].strip("\n"):
            line_break = item["text"]
            continue
        # A break stands in place of the space, so the word after it is always marked as joined
        separator = line_break or ("" if item.get("join") else " ")
        words.append(Word(separator + item["text"], item["start"], item["end"]))
        line_break = ""
    return words
