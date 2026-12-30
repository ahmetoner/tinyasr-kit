from pathlib import Path

import numpy as np
import pytest
from tinyasr_kit import _native, transcriber


def words(text: str, start: float = 0.0) -> list[dict]:
    return [
        {"text": word, "start": start + index / 2, "end": start + index / 2 + 0.4}
        for index, word in enumerate(text.split())
    ]


class Fakes:
    """Stands in for the native library and the downloads, so that most tests need neither."""

    def __init__(self):
        self.pieces = [words("Hello world."), words("How are you?", 1.0)]
        self.detected = ("en", 0.99)
        self.loaded, self.freed, self.calls, self.candidates = [], [], [], []


@pytest.fixture
def fakes(monkeypatch):
    fakes = Fakes()

    class Recognizer:
        def __init__(self, model, vad, paragraphs, threads):
            self.name = model.name
            fakes.loaded.append(self.name)

        def transcribe(self, audio, language, *options):
            fakes.calls.append((self.name, language, *options))
            yield from fakes.pieces

        def __del__(self):
            fakes.freed.append(self.name)

    class LanguageIdentifier:
        def __init__(self, model, vad, threads):
            pass

        def detect(self, audio, candidates):
            fakes.candidates.append(candidates)
            return fakes.detected if audio.any() else None

    monkeypatch.setattr(_native, "Recognizer", Recognizer)
    monkeypatch.setattr(_native, "LanguageIdentifier", LanguageIdentifier)
    monkeypatch.setattr(transcriber, "fetch_model", lambda name, model_dir: Path(name))
    return fakes


@pytest.fixture
def tone():
    return (np.sin(np.arange(16000) / 10) / 2).astype(np.float32)


@pytest.fixture
def jfk():
    return Path(__file__).parent / "data" / "jfk.flac"
