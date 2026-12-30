import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import sherpa_onnx
from tinyasr_kit.audio import AudioSource, load_audio
from tinyasr_kit.downloads import default_model_dir, fetch
from tinyasr_kit.transcriber import default_threads

# pyannote segmentation 3.0 (MIT) finds the turns, WeSpeaker CAM++ (Apache 2.0) tells the voices apart
_SEGMENTATION_MODEL = (
    "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
    "model.int8.onnx", "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
)  # fmt: skip
_EMBEDDING_MODEL = (
    "csukuangfj/speaker-embedding-models", "7829dca2f727a909e19d85983779c16db91a8f98",
    "wespeaker_en_voxceleb_CAM++.onnx", "00eddc01af58afef93d870df1138e41711619b4b7c1c505b48106ee003daa833",
)  # fmt: skip

# How different two voices must be to count as two speakers
DEFAULT_THRESHOLD = 0.6


@dataclass(frozen=True, slots=True)
class Turn:
    """A time in which one speaker speaks. Turns overlap when people talk at the same time."""

    start: float
    end: float
    speaker: str


class Diarizer:
    """
    Finds out who speaks when. The models, of 31 MB, are downloaded and loaded when they are first needed.

    threshold: how different two voices must be to count as two speakers, between 0 and 1. Raise it if one person is
        split into several speakers, lower it if several people are merged. Unused when the number of speakers is given.
    model_dir: where the models are stored, by default ~/.cache/tinyasr.
    """

    def __init__(
        self,
        *,
        threads: int | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        model_dir: str | os.PathLike | None = None,
    ):
        self.threads = threads or default_threads()
        self.threshold = threshold
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self._diarization: sherpa_onnx.OfflineSpeakerDiarization | None = None
        self._lock = Lock()

    def diarize(self, audio: AudioSource, num_speakers: int | None = None) -> list[Turn]:
        """
        Returns the turns in the order they start. The speakers are called "Speaker 1", "Speaker 2" and so on, in the
        order they first speak. Giving the number of speakers, if it is known, makes the result more reliable.
        """
        if num_speakers is not None and num_speakers < 1:
            raise ValueError("The number of speakers must be at least 1")
        audio = load_audio(audio)
        with self._lock:
            config = self._config(num_speakers)
            if self._diarization is None:
                self._diarization = sherpa_onnx.OfflineSpeakerDiarization(config)
            else:
                self._diarization.set_config(config)  # only changes the clustering
            segments = self._diarization.process(audio).sort_by_start_time()
        names = {}
        return [
            Turn(segment.start, segment.end, names.setdefault(segment.speaker, f"Speaker {len(names) + 1}"))
            for segment in segments
        ]

    def _config(self, num_speakers: int | None) -> sherpa_onnx.OfflineSpeakerDiarizationConfig:
        segmentation, embedding = (
            str(fetch(self.model_dir / "speakers" / model[1][:12] / model[2], *model))
            for model in (_SEGMENTATION_MODEL, _EMBEDDING_MODEL)
        )
        return sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation),
                num_threads=self.threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=self.threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=self.threshold),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
