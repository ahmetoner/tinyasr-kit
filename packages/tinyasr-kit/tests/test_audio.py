import io
import wave

import numpy as np
import pytest
from tinyasr_kit import load_audio


def wav(samples: np.ndarray, rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((samples * 32767).astype(np.int16).tobytes())
    return buffer.getvalue()


def test_sources_give_the_same_samples(tone, tmp_path):
    data = wav(tone)
    path = tmp_path / "tone.wav"
    path.write_bytes(data)
    for source in (path, str(path), data, io.BytesIO(data)):
        audio = load_audio(source)
        assert audio.dtype == np.float32
        np.testing.assert_allclose(audio, tone, atol=1e-4)


def test_resamples_and_mixes_to_mono(tone):
    audio = load_audio(wav(np.repeat(tone, 2), rate=48000, channels=2))
    assert len(audio) == pytest.approx(len(tone) / 3, abs=20)


def test_flac(jfk):
    assert len(load_audio(jfk)) == 176000


def test_arrays(tone):
    assert load_audio(tone) is tone
    np.testing.assert_allclose(load_audio((tone * 32768).astype(np.int16)), tone, atol=1e-4)
    assert load_audio(tone.astype(np.float64)).dtype == np.float32


@pytest.mark.parametrize("audio", [np.zeros((2, 100), np.float32), np.zeros(100, np.int32)])
def test_rejects_other_arrays(audio):
    with pytest.raises(ValueError, match="audio must"):
        load_audio(audio)


@pytest.mark.parametrize("data", [b"", b"this is not audio", wav(np.zeros(0))])
def test_rejects_files_without_audio(data):
    with pytest.raises(ValueError, match="audio"):
        load_audio(data)


def test_does_not_open_files_named_in_playlists(tone, tmp_path, monkeypatch):
    (tmp_path / "secret.wav").write_bytes(wav(tone))
    monkeypatch.chdir(tmp_path)
    playlist = tmp_path / "playlist.ffconcat"
    playlist.write_text("ffconcat version 1.0\nfile secret.wav\n")
    with pytest.raises(ValueError):
        load_audio(playlist)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_audio("missing.wav")
