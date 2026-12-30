import hashlib
import http.client
import logging
import os
import tempfile
import time
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """A model file is not cached and could not be downloaded."""


def default_model_dir() -> Path:
    """$XDG_CACHE_HOME/tinyasr, by default ~/.cache/tinyasr."""
    return Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "tinyasr"


def fetch(path: Path, repository: str, revision: str, file: str, sha256: str) -> Path:
    """
    Returns the path after downloading the file from Hugging Face to it, unless it already exists. Files ending in .gz
    are decompressed; the checksum is that of the file as it is downloaded.
    """
    if path.exists():
        return path
    endpoint = (os.getenv("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    logger.info("Downloading %s...", path.name)
    start = time.time()
    try:
        _download(f"{endpoint}/{repository}/resolve/{revision}/{file}", path, sha256)
    except (OSError, http.client.HTTPException, zlib.error) as e:
        raise DownloadError(f"Could not download the model {path.name}: {e}") from e
    logger.info("Downloaded %s in %.1fs", path.name, time.time() - start)
    return path


def _download(url: str, path: Path, sha256: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    decompressor = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16) if url.endswith(".gz") else None
    # A temporary file that is renamed at the end, so an interrupted download never looks like a model
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with (
            os.fdopen(descriptor, "wb") as output,
            urlopen(Request(url, headers={"User-Agent": "tinyasr-kit"}), timeout=30) as response,
        ):
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                output.write(decompressor.decompress(chunk) if decompressor else chunk)
            if decompressor:
                output.write(decompressor.flush())
        if digest.hexdigest() != sha256:
            raise OSError("the checksum of the downloaded file does not match")
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
