import numpy as np
import pytest
from tinyasr_kit import Transcriber, UnsupportedLanguageError


def test_detects_the_language(fakes, tone):
    fakes.detected = ("de", 0.9)
    transcript = Transcriber().transcribe(tone)
    assert (transcript.text, transcript.language, transcript.duration) == ("Hello world. How are you?", "de", 1.0)
    assert fakes.calls[0][:2] == ("fr-de.tzf", "de")
    assert len(fakes.candidates[0]) > 70


def test_only_detects_expected_languages(fakes, tone):
    transcriber = Transcriber(["turkish", "en-US"])
    transcriber.transcribe(tone)
    transcriber.detect_language(tone, ["fr", "de"])
    assert fakes.candidates == [["tr", "en"], ["fr", "de"]]


def test_does_not_detect_a_known_language(fakes, tone):
    Transcriber(["tr"]).transcribe(tone)
    Transcriber().transcribe(tone, "nb")
    assert fakes.candidates == []
    assert [call[1] for call in fakes.calls] == ["tr", "no-Bokmål"]


def test_no_speech(fakes):
    transcript = Transcriber().transcribe(np.zeros(16000, np.float32))
    assert (transcript.text, transcript.language, transcript.segments) == ("", None, [])
    assert fakes.loaded == []


def test_detection_skips_silence_at_the_beginning(fakes, tone):
    audio = np.concatenate([np.zeros(61 * 16000, np.float32), tone])
    assert Transcriber().detect_language(audio) == ("en", 0.99)
    assert len(fakes.candidates) == 2


def test_options(fakes, tone):
    Transcriber().transcribe(tone, "en")
    Transcriber().transcribe(tone, "en", beam_size=4, keywords=["Honshu", "Izmir"], prompt="A trip")
    assert fakes.calls == [("en-ru-uk.tzf", "en", 1, "", None), ("en-ru-uk.tzf", "en", 4, "Honshu, Izmir", "A trip")]


def test_words_carry_their_separator(fakes, tone):
    fakes.pieces = [[
        {"text": "Hello", "start": 0, "end": 1}, {"text": "!", "start": 1, "end": 2, "join": True},
        {"text": "\n\n", "start": 2, "end": 2, "join": True}, {"text": "Next", "start": 2, "end": 3, "join": True},
    ], [{"text": "\n", "start": 3, "end": 3, "join": True}]]  # fmt: skip
    transcript = Transcriber().transcribe(tone, "en")
    assert [word.text for word in transcript.segments[0].words] == [" Hello", "!", "\n\nNext"]
    assert len(transcript.segments) == 1


def test_stream_yields_before_the_end(fakes, tone):
    segments = Transcriber().stream(tone, "en")
    assert next(segments).text == "Hello world."


def test_unsupported_languages(fakes, tone):
    with pytest.raises(UnsupportedLanguageError, match="klingon"):
        Transcriber(["klingon"])
    with pytest.raises(UnsupportedLanguageError):
        Transcriber().transcribe(tone, "xx")
    with pytest.raises(TypeError):
        Transcriber("en")


def test_keeps_the_most_recently_used_models(fakes, tone):
    transcriber = Transcriber(max_loaded_models=2)
    for language in ("en", "de", "en", "tr", "en", "de"):
        transcriber.transcribe(tone, language)
    assert fakes.loaded == ["en-ru-uk.tzf", "fr-de.tzf", "tr-az.tzf", "fr-de.tzf"]
    assert fakes.freed == ["fr-de.tzf", "tr-az.tzf"]


def test_does_not_free_a_model_in_use(fakes, tone):
    transcriber = Transcriber(max_loaded_models=1)
    segments = transcriber.stream(tone, "en")
    next(segments)
    transcriber.transcribe(tone, "de")
    assert fakes.freed == []
    list(segments)
    del segments
    assert fakes.freed == ["en-ru-uk.tzf"]
