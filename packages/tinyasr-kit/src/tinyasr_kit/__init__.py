"""Offline speech recognition and language detection, based on TinyASR."""

from tinyasr_kit._native import NativeError
from tinyasr_kit.audio import SAMPLE_RATE, load_audio
from tinyasr_kit.downloads import DownloadError
from tinyasr_kit.results import Segment, Transcript, Word
from tinyasr_kit.transcriber import DetectedLanguage, Transcriber, UnsupportedLanguageError

__all__ = [
    "SAMPLE_RATE",
    "DetectedLanguage",
    "DownloadError",
    "NativeError",
    "Segment",
    "Transcriber",
    "Transcript",
    "UnsupportedLanguageError",
    "Word",
    "load_audio",
]
