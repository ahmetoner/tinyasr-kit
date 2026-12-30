from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import groupby


@dataclass(slots=True)
class Word:
    # Starts with what separates it from the word before: a space, a line or paragraph break, or nothing. The
    # concatenated words are therefore the text, also in languages written without spaces.
    text: str
    start: float
    end: float


@dataclass(slots=True)
class Segment:
    """About a sentence. The speaker is only known to tinyasr-speakers."""

    words: list[Word]
    language: str
    speaker: str | None = None

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        """The text in one line, without line and paragraph breaks."""
        return " ".join("".join(word.text for word in self.words).split())


@dataclass(slots=True)
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    # The language with the most speech, or None if there is no speech
    language: str | None = None
    duration: float = 0.0

    @property
    def text(self) -> str:
        """The whole text with its line and paragraph breaks, without speakers."""
        return _join(self.segments)

    def to_txt(self) -> str:
        """The text, with a paragraph for every turn if the speakers are known."""
        turns = groupby(self.segments, key=lambda segment: segment.speaker)
        return "\n\n".join(f"{speaker}: {_join(turn)}" if speaker else _join(turn) for speaker, turn in turns) + "\n"

    def to_dict(self) -> dict:
        """The transcript as plain dictionaries and lists, e.g. for JSON."""
        segments = [
            {"start": s.start, "end": s.end, "text": s.text, "language": s.language, "speaker": s.speaker}
            | {"words": [asdict(word) for word in s.words]}
            for s in self.segments
        ]
        return {"language": self.language, "duration": self.duration, "text": self.text, "segments": segments}

    def to_srt(self) -> str:
        return "".join(f"{i}\n{cue}" for i, cue in enumerate(self._cues(",", "{speaker}: {text}"), start=1))

    def to_vtt(self) -> str:
        def escape(text):
            return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        return "WEBVTT\n\n" + "".join(self._cues(".", "<v {speaker}>{text}", escape))

    def _cues(self, decimal_marker: str, speaker_format: str, escape: Callable[[str], str] = str):
        for segment in self.segments:
            # "-->" would be read as the times of another cue
            text = escape(segment.text.replace("-->", "->"))
            if segment.speaker:
                text = speaker_format.format(speaker=escape(segment.speaker), text=text)
            start, end = (_timestamp(seconds, decimal_marker) for seconds in (segment.start, segment.end))
            yield f"{start} --> {end}\n{text}\n\n"


def _join(segments) -> str:
    return "".join(word.text for segment in segments for word in segment.words).strip()


def _timestamp(seconds: float, decimal_marker: str) -> str:
    minutes, milliseconds = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{decimal_marker}{milliseconds:03d}"
