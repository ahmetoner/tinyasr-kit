# tinyasr-kit

Offline speech recognition and language detection for Python, in 73 languages and on any CPU. Based on
[TinyASR](https://github.com/dkaraush/tinyasr).

- Small: models of 30–40 MB, downloaded when a language is first used
- Detects the language spoken and picks the right model for it
- Punctuation, paragraphs and word timestamps
- Text, SRT, WebVTT and JSON output
- Reads any audio or video file FFmpeg can decode, without installing FFmpeg
- Permissive license

To know who said what, or for recordings in several languages, use
[tinyasr-speakers](https://pypi.org/project/tinyasr-speakers/).

## Installation

```shell
pip install tinyasr-kit
```

There are wheels for Linux and macOS on x86-64 and ARM64, and for Windows on x86-64. Elsewhere, pip builds the library
from source, which requires [Rust](https://rustup.rs).

## Python

```python
from tinyasr_kit import Transcriber

transcriber = Transcriber()
transcript = transcriber.transcribe("interview.mp3")

print(transcript.language)  # "en"
print(transcript.text)
for segment in transcript.segments:
    print(segment.start, segment.end, segment.text, segment.words)

with open("interview.srt", "w", encoding="utf-8") as file:
    file.write(transcript.to_srt())  # or to_vtt(), to_txt(), to_dict()
```

Instead of a path, audio can also be bytes, a file object, or a mono 16 kHz NumPy array.

Segments can be used as soon as they are recognized:

```python
for segment in transcriber.stream("lecture.mp4"):
    print(segment.text)
```

If you know what to expect, say so. It makes the result more accurate:

```python
transcriber = Transcriber(languages=["tr", "de"])  # only choose between these
transcriber.transcribe("call.wav", language="tr", keywords=["Honshu", "Kızılırmak"])
```

To only detect the language:

```python
transcriber.detect_language("call.wav")  # DetectedLanguage(code='tr', probability=0.99)
```

Detection needs about 3 seconds of speech to be reliable. For less, limit the `languages`.

## Command line

```shell
tinyasr-kit transcribe interview.mp3
tinyasr-kit transcribe *.mp4 --format srt --output-dir subtitles
tinyasr-kit detect call.wav --languages tr,de
tinyasr-kit languages
```

## Models

Models are stored in `~/.cache/tinyasr`, or in `$XDG_CACHE_HOME/tinyasr`. Pass `model_dir` to `Transcriber` to use
another directory, and set `HF_ENDPOINT` to download them from a mirror of Hugging Face. Once a model is there, no
network is needed.

At most 4 models of about 50 MB each are kept in memory; change it with `max_loaded_models`.

## Limits

- Every transcription is in one language. Another language in the same recording gives nonsense.
- There is no translation, and there are no confidence values.
- TinyASR can lose whole sentences of fast speech [when it uses beam search](https://github.com/dkaraush/tinyasr/issues/91).
  Therefore this package does not use it by default. For clear speech, `beam_size=4` is slightly more accurate.

## License

MIT. The wheels contain TinyASR, which is licensed under the Apache License 2.0, as are its models.
