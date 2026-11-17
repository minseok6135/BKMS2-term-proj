"""HTTP integration tests for complete, unchanged ranged source downloads."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.body = bytes(range(256)) * 257 + b"final-range-tail"
        self.mode = "ranges"
        self.requests = []
        self.failed_once = False
        self.guard = threading.Lock()
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send_fixture_headers(self, status, size, extra=None):
                self.send_response(status)
                self.send_header("Content-Length", str(size))
                self.send_header("Accept-Ranges", "bytes")
                etag = '"original"' if fixture.mode != "changed" or self.command == "HEAD" else '"changed"'
                self.send_header("ETag", etag)
                self.send_header("Last-Modified", "Mon, 16 Nov 2026 00:00:00 GMT")
                for key, value in (extra or {}).items():
                    self.send_header(key, value)
                self.end_headers()

            def do_HEAD(self):
                self.send_fixture_headers(200, len(fixture.body))

            def do_GET(self):
                request_range = self.headers.get("Range")
                with fixture.guard:
                    fixture.requests.append(request_range)
                if not request_range or fixture.mode == "ignore":
                    self.send_fixture_headers(200, len(fixture.body))
                    with fixture.guard:
                        truncate = fixture.mode == "sequential_truncate_once" and not fixture.failed_once
                        if truncate:
                            fixture.failed_once = True
                    try:
                        self.wfile.write(fixture.body[:-17] if truncate else fixture.body)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                start, end = map(int, request_range.removeprefix("bytes=").split("-"))
                content_range = f"bytes {start}-{end}/{len(fixture.body)}"
                if fixture.mode == "bad_range":
                    content_range = f"bytes {start + 1}-{end}/{len(fixture.body)}"
                piece = fixture.body[start:end + 1]
                with fixture.guard:
                    truncate = fixture.mode == "truncate_once" and not fixture.failed_once
                    if truncate:
                        fixture.failed_once = True
                self.send_fixture_headers(206, len(piece), {"Content-Range": content_range})
                if truncate:
                    piece = piece[:-17]
                try:
                    self.wfile.write(piece)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/source.csv.gz"
        self.temp = tempfile.TemporaryDirectory()
        self.target = Path(self.temp.name) / "source.csv.gz"
        self.block_patch = patch.object(download, "BLOCK_SIZE", 1024)
        self.block_patch.start()

    def tearDown(self):
        self.block_patch.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def verify(self, metadata):
        self.assertEqual(self.target.read_bytes(), self.body)
        self.assertEqual(metadata["size_bytes"], len(self.body))
        self.assertEqual(metadata["sha256"], hashlib.sha256(self.body).hexdigest())
        sidecar = self.target.with_suffix(self.target.suffix + ".source.json")
        self.assertEqual(json.loads(sidecar.read_text()), metadata)
        self.assertFalse(self.target.with_suffix(self.target.suffix + ".parts").exists())

    def test_exact_ranges_hash_and_verified_existing_file(self):
        metadata = download.download_file(self.url, self.target, connections=7, attempts=2)
        self.verify(metadata)
        self.assertEqual(metadata["download_method"], "parallel_ranges")
        self.assertEqual(metadata["range_count"], 7)
        before = len(self.requests)
        self.assertEqual(download.download_file(self.url, self.target), metadata)
        self.assertEqual(len(self.requests), before)

    def test_ignored_ranges_fall_back_to_one_complete_get(self):
        self.mode = "ignore"
        metadata = download.download_file(self.url, self.target, connections=4)
        self.verify(metadata)
        self.assertEqual(metadata["download_method"], "sequential")
        self.assertEqual(self.requests.count(None), 1)

    def test_inconsistent_source_is_never_published(self):
        self.mode = "changed"
        with self.assertRaises(download.SourceChanged):
            download.download_file(self.url, self.target, connections=3)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.target.with_suffix(self.target.suffix + ".source.json").exists())

    def test_incorrect_content_range_is_never_published(self):
        self.mode = "bad_range"
        with self.assertRaises(download.SourceChanged):
            download.download_file(self.url, self.target, connections=3)
        self.assertFalse(self.target.exists())

    def test_truncated_range_is_retried_without_duplicating_bytes(self):
        self.mode = "truncate_once"
        metadata = download.download_file(self.url, self.target, connections=4, attempts=2)
        self.verify(metadata)
        self.assertEqual(metadata["attempt"], 2)
        self.assertEqual(len(self.requests), 5)

    def test_truncated_sequential_body_retries_with_unchanged_source(self):
        self.mode = "sequential_truncate_once"
        metadata = download.download_file(self.url, self.target, connections=1, attempts=2)
        self.verify(metadata)
        self.assertEqual(metadata["download_method"], "sequential")
        self.assertEqual(metadata["attempt"], 2)
        self.assertEqual(self.requests, [None, None])


if __name__ == "__main__":
    unittest.main()
