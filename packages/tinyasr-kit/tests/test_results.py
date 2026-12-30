from tinyasr_kit import Segment, Transcript, Word


def segment(text: str, start: float, speaker: str | None = None, prefix: str = " ") -> Segment:
    words = [Word(" " + word, start + i, start + i + 0.5) for i, word in enumerate(text.split())]
    words[0].text = prefix + words[0].text.strip()
    return Segment(words, "en", speaker)


PLAIN = Transcript([segment("Hello world.", 0.25), segment("New topic.", 3661.5, prefix="\n\n")], "en", 3700.0)
SPEAKERS = Transcript([segment("Hi Bob.", 0, "Speaker 1"), segment("Fine?", 2, "Speaker 1"), segment("A<B", 4, "Bob")])


def test_text_keeps_paragraphs():
    assert PLAIN.text == "Hello world.\n\nNew topic."
    assert PLAIN.segments[1].text == "New topic."
    assert PLAIN.to_txt() == "Hello world.\n\nNew topic.\n"


def test_txt_has_a_paragraph_for_every_turn():
    assert SPEAKERS.to_txt() == "Speaker 1: Hi Bob. Fine?\n\nBob: A<B\n"
    assert SPEAKERS.text == "Hi Bob. Fine? A<B"


def test_srt():
    assert PLAIN.to_srt() == (
        "1\n00:00:00,250 --> 00:00:01,750\nHello world.\n\n2\n01:01:01,500 --> 01:01:03,000\nNew topic.\n\n"
    )
    assert "\nSpeaker 1: Hi Bob.\n" in SPEAKERS.to_srt()


def test_vtt():
    assert PLAIN.to_vtt().startswith("WEBVTT\n\n00:00:00.250 --> 00:00:01.750\nHello world.\n\n")
    assert "\n<v Speaker 1>Hi Bob.\n" in SPEAKERS.to_vtt()
    assert "\n<v Bob>A&lt;B\n" in SPEAKERS.to_vtt()


def test_text_cannot_look_like_cue_times():
    transcript = Transcript([segment("a --> b", 0)])
    assert "\na -> b\n" in transcript.to_srt()
    assert "\na -&gt; b\n" in transcript.to_vtt()


def test_dict():
    result = PLAIN.to_dict()
    assert result["text"] == PLAIN.text and result["duration"] == 3700.0
    assert result["segments"][0] == {
        "start": 0.25, "end": 1.75, "text": "Hello world.", "language": "en", "speaker": None,
        "words": [{"text": " Hello", "start": 0.25, "end": 0.75}, {"text": " world.", "start": 1.25, "end": 1.75}],
    }  # fmt: skip


def test_no_speech():
    empty = Transcript(duration=2.0)
    assert (empty.text, empty.to_txt(), empty.to_srt(), empty.to_vtt()) == ("", "\n", "", "WEBVTT\n\n")
