from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tinyasr_kit import Transcriber, load_audio
from tinyasr_speakers import Diarizer, SpeakerTranscriber, Turn, cli, diarizer

JFK = Path(__file__).parents[2] / "tinyasr-kit" / "tests" / "data" / "jfk.flac"
SILENCE = np.zeros(16000, np.float32)


@pytest.fixture
def configs(monkeypatch):
    configs = []

    class FakeDiarization:
        def __init__(self, config):
            configs.append(config)

        set_config = __init__

        def process(self, audio):
            segments = [SimpleNamespace(start=i, end=i + 1, speaker=speaker) for i, speaker in enumerate([2, 0, 2])]
            return SimpleNamespace(sort_by_start_time=lambda: segments)

    monkeypatch.setattr(diarizer.sherpa_onnx, "OfflineSpeakerDiarization", FakeDiarization)
    monkeypatch.setattr(diarizer, "fetch", lambda path, *model: path)
    return configs


def test_speakers_are_numbered_in_the_order_they_speak(configs):
    assert Diarizer().diarize(SILENCE) == [Turn(0, 1, "Speaker 1"), Turn(1, 2, "Speaker 2"), Turn(2, 3, "Speaker 1")]


def test_number_of_speakers(configs):
    speakers = Diarizer(threshold=0.8)
    speakers.diarize(SILENCE, 3)
    speakers.diarize(SILENCE)
    assert [config.clustering.num_clusters for config in configs] == [3, -1]
    assert configs[1].clustering.threshold == pytest.approx(0.8)
    with pytest.raises(ValueError):
        speakers.diarize(SILENCE, 0)


def test_cli(monkeypatch, capsys):
    calls = []

    class Fake:
        def __init__(self, transcriber, diarizer):
            calls.append((transcriber.languages, diarizer.threshold))

        def transcribe(self, *arguments, **options):
            calls.append((*arguments, options))
            return SimpleNamespace(to_txt=lambda: "unused")

    monkeypatch.setattr(cli, "SpeakerTranscriber", Fake)
    monkeypatch.setitem(cli.transcribe_files.__globals__["FORMATS"], "txt", lambda transcript: "text\n")
    cli.main(["a.wav", "-n", "2", "--languages", "tr,de", "--threshold", "0.6"])
    assert capsys.readouterr().out == "text\n"
    assert calls == [
        (["tr", "de"], 0.6),
        ("a.wav", None, {"num_speakers": 2, "beam_size": 1, "keywords": []}),
    ]


@pytest.mark.models
def test_two_voices():
    voice = load_audio(JFK)
    # Playing the recording faster makes the voice higher, like that of somebody else
    positions = np.arange(0, len(voice) - 1, 1.3)
    other = np.interp(positions, np.arange(len(voice)), voice).astype(np.float32)
    transcript = SpeakerTranscriber(Transcriber(["en"])).transcribe(np.concatenate([voice, other]))
    first = [s for s in transcript.segments if s.end <= 11]
    second = [s for s in transcript.segments if s.start >= 11]
    assert {s.speaker for s in first} == {"Speaker 1"}
    assert {s.speaker for s in second} == {"Speaker 2"}
    assert "your country" in first[-1].text


@pytest.mark.models
def test_silence():
    assert Diarizer().diarize(SILENCE) == []
