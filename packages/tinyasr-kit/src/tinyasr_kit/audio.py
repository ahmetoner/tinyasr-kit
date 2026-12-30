import io
import os
from typing import BinaryIO

import av
import numpy as np

# The sample rate TinyASR works with
SAMPLE_RATE = 16000

AudioSource = str | os.PathLike | bytes | BinaryIO | np.ndarray


def load_audio(source: AudioSource) -> np.ndarray:
    """
    Reads any audio or video file FFmpeg can decode, given as a path, bytes or file object, as a mono 16 kHz waveform
    of float32 samples between -1 and 1. An array must already be mono and 16 kHz, with float or 16-bit samples.
    Raises ValueError if the source has no decodable audio.
    """
    if isinstance(source, np.ndarray):
        return _check_array(source)
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    if isinstance(source, str | os.PathLike):
        with open(source, "rb") as file:
            return _decode(file)
    return _decode(source)


def _check_array(audio: np.ndarray) -> np.ndarray:
    if audio.ndim != 1:
        raise ValueError(f"The audio must be a one-dimensional mono array, not of shape {audio.shape}")
    if audio.dtype == np.int16:
        return audio.astype(np.float32) / 32768
    if not np.issubdtype(audio.dtype, np.floating):
        raise ValueError(f"The audio must have float or int16 samples, not {audio.dtype}")
    return audio.astype(np.float32, copy=False)


def _decode(file: BinaryIO) -> np.ndarray:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    samples = bytearray()
    try:
        # The whitelist keeps playlists and concat scripts from opening other files or URLs
        with av.open(file, mode="r", options={"protocol_whitelist": "none"}) as container:
            if not container.streams.audio:
                raise ValueError("The file contains no audio")
            for packet in container.demux(container.streams.audio[0]):
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:
                    continue
                for frame in frames:
                    for resampled in resampler.resample(frame):
                        samples += resampled.to_ndarray().tobytes()
            for resampled in resampler.resample(None):
                samples += resampled.to_ndarray().tobytes()
    except av.error.FFmpegError as e:
        raise ValueError(f"Could not decode the audio: {e.strerror or e}") from e
    if not samples:
        raise ValueError("The file contains no audio")
    return np.frombuffer(samples, np.int16).astype(np.float32) / 32768
