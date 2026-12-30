"""
Points models.json at the latest (or a given) revision of the models on Hugging Face.

    uv run scripts/update_models.py [revision]

New models are only reported: add their entry with the languages to use them for, then run the script again.
"""

import json
import sys
from pathlib import Path
from urllib.request import urlopen

MANIFEST = Path(__file__).resolve().parents[1] / "src" / "tinyasr_kit" / "models.json"


def main():
    manifest = json.loads(MANIFEST.read_text())
    revision = sys.argv[1] if len(sys.argv) > 1 else "main"
    with urlopen(
        f"https://huggingface.co/api/models/{manifest['repository']}/revision/{revision}?blobs=true"
    ) as response:
        info = json.load(response)
    remote = {
        file["rfilename"].removeprefix("models/").removesuffix(".gz"): file["lfs"]
        for file in info["siblings"]
        if file["rfilename"].startswith("models/")
    }
    manifest["revision"] = info["sha"]
    for name, entry in manifest["files"].items():
        entry["size"], entry["sha256"] = remote[name]["size"], remote[name]["sha256"]
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Updated {len(manifest['files'])} files to revision {info['sha']}")
    for name in sorted(remote.keys() - manifest["files"].keys() - set(manifest["unused"])):
        print(f"New file: {name}")


if __name__ == "__main__":
    main()
