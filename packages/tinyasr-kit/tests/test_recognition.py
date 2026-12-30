"""Tests with the real library and models."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from tinyasr_kit import NativeError, Transcriber, _native

pytestmark = pytest.mark.models

QUOTE = "ask not what your country can do for you. ask what you can do for your country."


@pytest.fixture(scope="module")
def transcriber():
    return Transcriber()


def test_transcribes(transcriber, jfk):
    transcript = transcriber.transcribe(jfk)
    assert QUOTE in transcript.text.lower()
    assert (transcript.language, transcript.duration) == ("en", 11.0)
    words = [word for segment in transcript.segments for word in segment.words]
    assert all(0 <= word.start <= word.end <= 11 for word in words)
    assert words == sorted(words, key=lambda word: word.start)


def test_threads_share_a_model(transcriber, jfk):
    with ThreadPoolExecutor(3) as executor:
        texts = list(executor.map(lambda _: transcriber.transcribe(jfk, "en").text, range(3)))
    assert len(set(texts)) == 1 and QUOTE in texts[0].lower()


def test_silence(transcriber):
    silence = np.zeros(32000, np.float32)
    assert transcriber.detect_language(silence) is None
    assert transcriber.transcribe(silence, "en").segments == []


def test_stopping_early_frees_the_recognition(transcriber, jfk):
    segments = transcriber.stream(jfk, "en")
    next(segments)
    segments.close()


def test_rejects_other_files(tmp_path):
    path = tmp_path / "model.tzf"
    path.write_bytes(b"not a model" * 100)
    with pytest.raises(NativeError, match="Could not load model.tzf"):
        _native.Recognizer(path, path, None, 1)
    with pytest.raises(NativeError, match="Could not load model.tzf"):
        _native.LanguageIdentifier(path, path, 1)
