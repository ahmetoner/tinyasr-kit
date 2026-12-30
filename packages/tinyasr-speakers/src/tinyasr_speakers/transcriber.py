from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import groupby

import numpy as np
from tinyasr_kit import SAMPLE_RATE, Segment, Transcriber, Transcript, Word, load_audio
from tinyasr_kit.audio import AudioSource

from tinyasr_speakers.diarizer import Diarizer, Turn

# With less speech than this, a speaker is assumed to speak the main language of the recording
MIN_DETECTION_SECONDS = 3.0


class SpeakerTranscriber:
    """
    Transcribes recordings of several speakers, who may each speak another language. Every segment of the transcript
    has the speaker and language set.
    """

    def __init__(self, transcriber: Transcriber | None = None, diarizer: Diarizer | None = None):
        self.transcriber = transcriber or Transcriber()
        self.diarizer = diarizer or Diarizer()

    def transcribe(
        self, audio: AudioSource, language: str | None = None, *, num_speakers: int | None = None, **options
    ) -> Transcript:
        """
        language: the language everybody speaks. By default it is detected for every speaker, among the languages of
            the transcriber.
        num_speakers: the number of speakers, if it is known.
        The other options are those of Transcriber.stream().
        """
        audio = load_audio(audio)
        turns = self.diarizer.diarize(audio, num_speakers)
        languages = dict.fromkeys((turn.speaker for turn in turns), language) if language else None
        if languages is None:
            languages = self._detect_languages(audio, turns)
        segments = []
        for start, end, block_language in _language_blocks(turns, languages, len(audio) / SAMPLE_RATE):
            samples = audio[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)]
            for segment in self.transcriber.stream(samples, block_language or language, **options):
                for word in segment.words:
                    word.start, word.end = word.start + start, word.end + start
                segments += _split_by_speaker(segment, turns)
        return Transcript(segments, _main_language(segments), len(audio) / SAMPLE_RATE)

    def _detect_languages(self, audio: np.ndarray, turns: list[Turn]) -> dict[str, str | None]:
        """Returns the language of every speaker."""
        turns_of = defaultdict(list)
        for turn in turns:
            turns_of[turn.speaker].append(turn)
        languages, speech = {}, defaultdict(float)
        for speaker, own_turns in turns_of.items():
            duration = sum(turn.end - turn.start for turn in own_turns)
            if duration >= MIN_DETECTION_SECONDS:
                # The longest turns first, because the detection only listens to the beginning
                own_turns.sort(key=lambda turn: turn.start - turn.end)
                samples = [audio[round(t.start * SAMPLE_RATE) : round(t.end * SAMPLE_RATE)] for t in own_turns]
                if detected := self.transcriber.detect_language(np.concatenate(samples)):
                    languages[speaker] = detected.code
                    speech[detected.code] += duration
        # None leaves the choice to the transcriber
        main_language = max(speech, key=speech.get, default=None)
        return {speaker: languages.get(speaker, main_language) for speaker in turns_of}


def _language_blocks(
    turns: list[Turn], languages: dict[str, str | None], duration: float
) -> Iterator[tuple[float, float, str | None]]:
    """
    Divides the recording into blocks of one language, cut in the middle of the pause between two turns. Recognition
    works best with long audio, so it is not cut where the speaker changes but the language does not.
    """
    start, end, language = 0.0, 0.0, None
    for turn in turns:
        # What is said during the turn of somebody else does not interrupt it
        if turn.end <= end:
            continue
        if language not in (None, languages[turn.speaker]):
            cut = (end + turn.start) / 2
            yield start, cut, language
            start = cut
        end, language = turn.end, languages[turn.speaker]
    yield start, duration, language


def _split_by_speaker(segment: Segment, turns: Iterable[Turn]) -> list[Segment]:
    speakers, previous = [], None
    for word in segment.words:
        previous = _find_speaker(word, turns, previous)
        speakers.append(previous)
    pairs = groupby(zip(speakers, segment.words, strict=True), key=lambda pair: pair[0])
    return [Segment([word for _, word in group], segment.language, speaker) for speaker, group in pairs]


def _find_speaker(word: Word, turns: Iterable[Turn], previous: str | None) -> str | None:
    """Returns who speaks during most of the word, or else closest to it. A tie goes to the previous speaker."""

    def closeness(turn: Turn):
        overlap = min(turn.end, word.end) - max(turn.start, word.start)  # negative: the distance
        return round(overlap, 2), turn.speaker == previous

    turn = max(turns, key=closeness, default=None)
    return turn.speaker if turn else None


def _main_language(segments: list[Segment]) -> str | None:
    speech = defaultdict(float)
    for segment in segments:
        speech[segment.language] += segment.end - segment.start
    return max(speech, key=speech.get, default=None)
