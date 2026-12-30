# TinyASR Kit

Offline speech recognition for Python, in 73 languages and on any CPU. Based on
[TinyASR](https://github.com/dkaraush/tinyasr), whose models are only 30–40 MB each.

| Package | What it does |
|---------|--------------|
| [`tinyasr-kit`](packages/tinyasr-kit) | Transcribes audio and detects the language spoken |
| [`tinyasr-speakers`](packages/tinyasr-speakers) | Also tells who spoke, and handles recordings in which every speaker has another language |

```shell
pip install tinyasr-kit        # transcription and language detection
pip install tinyasr-speakers   # the same, and speakers
```

```python
from tinyasr_kit import Transcriber

print(Transcriber().transcribe("interview.mp3").text)
```

```python
from tinyasr_speakers import SpeakerTranscriber

print(SpeakerTranscriber().transcribe("meeting.mp3").to_txt())
```

To run TinyASR as a server instead, see [TinyASR Service](https://github.com/ahmetoner/tinyasr-service).

## Development

Requires Python 3.11 or later, [uv](https://docs.astral.sh/uv/), git and [Rust](https://rustup.rs).

```shell
uv sync                          # builds the TinyASR library and installs both packages
uv run pytest -m "not models"    # fast, without the library and models
uv run pytest                    # everything; downloads about 75 MB of models
uv run ruff check
```

Set `TINYASR_LIBRARY` to the path of a built library to install without Rust. The TinyASR version is pinned in
[hatch_build.py](packages/tinyasr-kit/hatch_build.py), and its models in
[models.json](packages/tinyasr-kit/src/tinyasr_kit/models.json).

### Releasing

Both packages have the same version. Set it in both `pyproject.toml` files, then push a tag such as `v0.1.0`: the
[Release workflow](.github/workflows/release.yml) builds and tests the wheels and publishes them to PyPI.

Before the first release, add a
[pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) on PyPI for each
package:

| PyPI project name  | Owner       | Repository    | Workflow      | Environment             |
|--------------------|-------------|---------------|---------------|-------------------------|
| `tinyasr-kit`      | `ahmetoner` | `tinyasr-kit` | `release.yml` | `pypi-tinyasr-kit`      |
| `tinyasr-speakers` | `ahmetoner` | `tinyasr-kit` | `release.yml` | `pypi-tinyasr-speakers` |

## License

Released under the [MIT License](LICENCE). The `tinyasr-kit` wheels contain TinyASR, which is licensed under the
[Apache License 2.0](packages/tinyasr-kit/LICENSE-tinyasr).
