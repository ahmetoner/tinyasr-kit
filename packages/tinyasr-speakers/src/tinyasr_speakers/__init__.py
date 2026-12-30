"""Offline transcripts that say who spoke, and in which language."""

from tinyasr_speakers.diarizer import Diarizer, Turn
from tinyasr_speakers.transcriber import SpeakerTranscriber

__all__ = ["Diarizer", "SpeakerTranscriber", "Turn"]
