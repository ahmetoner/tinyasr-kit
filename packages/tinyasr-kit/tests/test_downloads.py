import gzip
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from tinyasr_kit import DownloadError
from tinyasr_kit.downloads import default_model_dir, fetch

CONTENT = b"weights" * 1000
FILES = {"/me/repo/resolve/abc/model.bin": CONTENT, "/me/repo/resolve/abc/model.bin.gz": gzip.compress(CONTENT)}


@pytest.fixture
def requests(monkeypatch):
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(200 if self.path in FILES else 404)
            self.end_headers()
            self.wfile.write(FILES.get(self.path, b""))

        def log_message(self, *arguments):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}/")
    yield paths
    server.shutdown()


@pytest.mark.parametrize("file", ["model.bin", "model.bin.gz"])
def test_downloads_once(requests, tmp_path, file):
    path = tmp_path / "new" / "model.bin"
    sha256 = hashlib.sha256(FILES[f"/me/repo/resolve/abc/{file}"]).hexdigest()
    for _ in range(2):
        assert fetch(path, "me/repo", "abc", file, sha256).read_bytes() == CONTENT
    assert len(requests) == 1


@pytest.mark.parametrize(("file", "message"), [("model.bin", "checksum"), ("missing.bin", "404")])
def test_failure_leaves_nothing_behind(requests, tmp_path, file, message):
    with pytest.raises(DownloadError, match=message):
        fetch(tmp_path / "model.bin", "me/repo", "abc", file, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_model_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_model_dir() == tmp_path / "tinyasr"
