import json
from pathlib import Path

from tinyasr_kit.downloads import fetch

# The files and their checksums belong to the TinyASR version that hatch_build.py builds
_MANIFEST = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))

VAD_FILE = "silero_vad.onnx"
LANGUAGE_ID_FILE = "tinylid.bin"
PARAGRAPH_FILE = "tinypar.tpar"
# The speech model file of every language code, e.g. {"en": "en-ru-uk.tzf", ...}
MODEL_FILES = {code: name for name, file in _MANIFEST["files"].items() for code in file.get("languages", [])}


def fetch_model(name: str, model_dir: Path) -> Path:
    """Returns the path of a model file, downloading it first if it is not cached."""
    revision = _MANIFEST["revision"]
    return fetch(
        model_dir / revision[:12] / name,
        _MANIFEST["repository"], revision, f"models/{name}.gz", _MANIFEST["files"][name]["sha256"],
    )  # fmt: skip
