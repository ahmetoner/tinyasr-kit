# tinyasr-speakers

Offline transcripts that say who spoke, and in which language. Runs on any CPU and adds speaker diarization to
[tinyasr-kit](https://pypi.org/project/tinyasr-kit/), which transcribes 73 languages with
[TinyASR](https://github.com/dkaraush/tinyasr).

```
$ tinyasr-speakers meeting.mp3
Speaker 1: Teknoloji çözümü sanal bir tur sunarak getirir.

Speaker 2: Ihr erstes war der Slalom, bei dem sie in ihrem ersten Lauf ein Did not Finish erhielt.
```

Every speaker can have another language: it is detected for each of them, and every part of the recording is transcribed
with the right model.

## Installation

```shell
pip install tinyasr-speakers
```

## Python

```python
from tinyasr_speakers import SpeakerTranscriber

transcript = SpeakerTranscriber().transcribe("meeting.mp3")

print(transcript.to_txt())
for segment in transcript.segments:
    print(segment.speaker, segment.language, segment.start, segment.end, segment.text)
```

The result is the same as that of `tinyasr-kit`, with the speakers also in `to_srt()`, `to_vtt()` and `to_dict()`.

If you know the languages or the number of speakers, say so. It makes the result more accurate:

```python
from tinyasr_kit import Transcriber

transcriber = SpeakerTranscriber(Transcriber(languages=["tr", "de"]))
transcriber.transcribe("meeting.mp3", num_speakers=2)
```

To only find out who speaks when:

```python
from tinyasr_speakers import Diarizer

for turn in Diarizer().diarize("meeting.mp3"):
    print(turn.start, turn.end, turn.speaker)
```

## Command line

```shell
tinyasr-speakers meeting.mp3 --speakers 2 --languages tr,de
tinyasr-speakers *.mp4 --format srt --output-dir subtitles
```

## Accuracy

On 8 recordings of [VoxConverse](https://www.robots.ox.ac.uk/~vgg/data/voxconverse/) with 1 to 11 speakers, debates and
news of up to 3 minutes, 13% of the speech was missed or given to the wrong speaker. The number of speakers was exactly
right in 2 of them and otherwise mostly off by one, usually because of somebody who only speaks briefly.

So give the number of speakers if you know it. If you do not, you can adjust the threshold, which is 0.6 by default. Raise
it if one person is split into several speakers, and lower it if several people are merged into one:

```python
SpeakerTranscriber(diarizer=Diarizer(threshold=0.7))
```

## Limits

- Everyone has one language. Somebody who switches between languages is transcribed in the one they mostly speak.
- When people talk at the same time, only one of them is transcribed.
- Speakers with less than 3 seconds of speech are assumed to speak the main language of the recording.

## Models

The turns are found with [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) (MIT) and the
voices told apart with [WeSpeaker](https://github.com/wenet-e2e/wespeaker) CAM++ (Apache 2.0), both run by
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). These 31 MB are downloaded on first use to the
directory of the TinyASR models.

## License

MIT
