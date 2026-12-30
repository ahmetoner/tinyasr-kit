import numpy as np
import pytest
from tinyasr_kit import Segment, Word
from tinyasr_speakers import SpeakerTranscriber, Turn
from tinyasr_speakers.transcriber import _find_speaker, _language_blocks

A, B, C = "Speaker 1", "Speaker 2", "Speaker 3"


class FakeDiarizer:
    def __init__(self, *turns):
        self.turns = [Turn(*turn) for turn in turns]

    def diarize(self, audio, num_speakers=None):
        self.num_speakers = num_speakers
        return self.turns


class FakeTranscriber:
    """The samples of the audio are the index of the language spoken. Recognizes a word every second."""

    codes = ["", "tr", "de"]

    def __init__(self):
        self.calls, self.detected = [], []

    def detect_language(self, audio):
        self.detected.append(len(audio) / 16000)
        code = self.codes[int(audio[0])]
        return type("Detected", (), {"code": code}) if code else None

    def stream(self, audio, language=None, **options):
        seconds = len(audio) // 16000
        self.calls.append((seconds, language, options))
        if seconds:
            yield Segment([Word(f" {language}{i}", i + 0.1, i + 0.9) for i in range(seconds)], language or "tr")


def recording(*parts) -> np.ndarray:
    return np.concatenate([np.full(seconds * 16000, language, np.float32) for language, seconds in parts])


def transcribe(audio, turns, *arguments, **options):
    transcriber = SpeakerTranscriber(FakeTranscriber(), FakeDiarizer(*turns))
    return transcriber, transcriber.transcribe(audio, *arguments, **options)


def summary(transcript):
    return [(s.speaker, s.language, round(s.start), round(s.end)) for s in transcript.segments]


def test_one_language_is_recognized_in_one_go():
    speakers, transcript = transcribe(recording((1, 10)), [(0, 5, A), (5, 10, B)])
    assert speakers.transcriber.calls == [(10, "tr", {})]
    assert summary(transcript) == [(A, "tr", 0, 5), (B, "tr", 5, 10)]


def test_every_speaker_has_a_language():
    speakers, transcript = transcribe(recording((1, 6), (2, 4), (1, 5)), [(0, 5.5, A), (6.5, 9.5, B), (10.5, 15, A)])
    assert speakers.transcriber.calls == [(6, "tr", {}), (4, "de", {}), (5, "tr", {})]
    assert summary(transcript) == [(A, "tr", 0, 6), (B, "de", 6, 10), (A, "tr", 10, 15)]
    assert (transcript.language, transcript.duration) == ("tr", 15.0)


def test_short_speakers_get_the_main_language():
    speakers, _ = transcribe(recording((2, 2), (1, 8)), [(0, 2, B), (2, 10, A)])
    assert speakers.transcriber.detected == [8]
    assert speakers.transcriber.calls == [(10, "tr", {})]


def test_detection_starts_with_the_longest_turn():
    speakers, _ = transcribe(recording((2, 1), (1, 7)), [(0, 1, A), (1, 8, A)])
    assert speakers.transcriber.calls == [(8, "tr", {})]


def test_given_language_and_options():
    speakers, _ = transcribe(recording((1, 6)), [(0, 3, A), (3, 6, B)], "de", num_speakers=2, beam_size=1)
    assert speakers.transcriber.detected == []
    assert speakers.transcriber.calls == [(6, "de", {"beam_size": 1})]
    assert speakers.diarizer.num_speakers == 2


def test_without_turns_the_speaker_is_unknown():
    speakers, transcript = transcribe(recording((1, 2)), [])
    assert speakers.transcriber.calls == [(2, None, {})]
    assert summary(transcript) == [(None, "tr", 0, 2)]


@pytest.mark.parametrize(
    ("turns", "blocks"),
    [
        ([(1, 4, A), (5, 9, B)], [(0, 4.5, "tr"), (4.5, 10, "de")]),
        ([(1, 5, A), (4, 9, B)], [(0, 4.5, "tr"), (4.5, 10, "de")]),  # talking at the same time
        ([(1, 9, A), (4, 5, B)], [(0, 10, "tr")]),  # an interjection
        ([(1, 9, A), (4, 5, B), (9.5, 10, C)], [(0, 10, "tr")]),
    ],
)
def test_language_blocks(turns, blocks):
    turns = [Turn(*turn) for turn in turns]
    assert list(_language_blocks(turns, {A: "tr", B: "de", C: "tr"}, 10)) == blocks


@pytest.mark.parametrize(
    ("start", "end", "previous", "speaker"),
    [
        (1, 2, None, A),
        (4.5, 5.2, A, A),
        (4.9, 5.8, A, B),
        (10.5, 11, A, B),  # after all turns
        (12, 13, A, C),  # closest
        (6, 7, A, B),
        (14, 15, B, C),
    ],
)
def test_find_speaker(start, end, previous, speaker):
    turns = [Turn(0, 5, A), Turn(5, 10, B), Turn(14, 20, C)]
    assert _find_speaker(Word("x", start, end), turns, previous) == speaker


def test_a_tie_goes_to_the_previous_speaker():
    turns = [Turn(0, 10, A), Turn(4, 6, B)]
    assert _find_speaker(Word("x", 4.5, 5), turns, A) == A
    assert _find_speaker(Word("x", 4.5, 5), turns, B) == B
