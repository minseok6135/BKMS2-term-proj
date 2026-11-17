"""Orchestrator checks: transfer integrity, atomic downloads, and safe resume."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import download as downloader

spec = importlib.util.spec_from_file_location("census_runner", PROJECT / "src" / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class FakeResponse(io.BytesIO):
    def __init__(self, body, content_length=None):
        super().__init__(body)
        self.status = 200
        self.headers = {"Content-Length": str(len(body) if content_length is None else content_length)}

    def geturl(self):
        return "https://example.invalid/resolved.csv.gz"


def configuration():
    return {
        "categories": ["Synthetic"],
        "preprocessing": {"duplicate_user_item": "minimum timestamp"},
        "source": {"gzip_url_template": "https://example.invalid/{category}.csv.gz"},
        "resources": {"download_attempts": 2, "duckdb_memory_limit": "512MB", "threads": 2},
    }


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="amazon-census-runner-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "raw").mkdir()
        self.body = gzip.compress(b"user_id,parent_asin,rating,timestamp\nu,a,1,1\nu,b,1,2\nu,c,1,3\n")

    def test_streamed_download_records_exact_source_and_hash(self):
        responses = [FakeResponse(b"", len(self.body)), FakeResponse(self.body)]
        with mock.patch.object(downloader.urllib.request, "urlopen", side_effect=responses) as fetch:
            record = runner.download(self.root, "Synthetic", configuration(), None)
        target = self.root / "raw" / "Synthetic.csv.gz"
        self.assertEqual(target.read_bytes(), self.body)
        self.assertEqual(record["sha256"], hashlib.sha256(self.body).hexdigest())
        self.assertEqual(record["size_bytes"], len(self.body))
        self.assertEqual(record["local_path"], str(target))
        self.assertEqual(record["url"], "https://example.invalid/Synthetic.csv.gz")
        self.assertEqual(record["resolved_url"], "https://example.invalid/resolved.csv.gz")
        self.assertFalse(target.with_suffix(".gz.part").exists())
        self.assertEqual([call.args[0].get_method() for call in fetch.call_args_list], ["HEAD", "GET"])
        self.assertEqual(json.loads(target.with_suffix(".gz.source.json").read_text())["sha256"], record["sha256"])

    def test_length_mismatch_retries_from_start_without_concatenation(self):
        responses = [FakeResponse(b"", len(self.body)),
                     FakeResponse(self.body[:25], len(self.body)), FakeResponse(self.body)]
        with mock.patch.object(downloader.urllib.request, "urlopen", side_effect=responses) as fetch, \
                mock.patch.object(downloader.time, "sleep"):
            record = runner.download(self.root, "Synthetic", configuration(), None)
        self.assertEqual([call.args[0].get_method() for call in fetch.call_args_list], ["HEAD", "GET", "GET"])
        self.assertEqual(record["attempt"], 2)
        self.assertEqual((self.root / "raw" / "Synthetic.csv.gz").read_bytes(), self.body)

    def test_download_failure_never_promotes_partial_to_source(self):
        cfg = configuration()
        cfg["resources"]["download_attempts"] = 1
        responses = [FakeResponse(b"", len(self.body)+1), FakeResponse(self.body, len(self.body)+1)]
        with mock.patch.object(downloader.urllib.request, "urlopen", side_effect=responses):
            with self.assertRaisesRegex(RuntimeError, "length mismatch"):
                runner.download(self.root, "Synthetic", cfg, None)
        self.assertFalse((self.root / "raw" / "Synthetic.csv.gz").exists())
        self.assertFalse((self.root / "raw" / "Synthetic.csv.gz.source.json").exists())

    def test_corrupted_existing_source_is_preserved_and_refused(self):
        target = self.root / "raw" / "Synthetic.csv.gz"
        target.write_bytes(self.body)
        previous = {"sha256": "0"*64, "size_bytes": len(self.body)}
        with mock.patch.object(downloader, "download_file") as fetch:
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                runner.download(self.root, "Synthetic", configuration(), previous)
        fetch.assert_not_called()
        self.assertEqual(target.read_bytes(), self.body)

    def test_verified_source_reuse_uses_current_root_after_relocation(self):
        target = self.root / "raw" / "Synthetic.csv.gz"
        target.write_bytes(self.body)
        previous = {"sha256": hashlib.sha256(self.body).hexdigest(), "size_bytes": len(self.body),
                    "local_path": "/old/server/location/raw/Synthetic.csv.gz", "url": "https://example.invalid/source"}
        with mock.patch.object(downloader, "download_file") as fetch:
            record = runner.download(self.root, "Synthetic", configuration(), previous)
        fetch.assert_not_called()
        self.assertEqual(record["local_path"], str(target))

    def test_changed_preprocessing_configuration_refuses_resume(self):
        cfg = configuration()
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "src").mkdir()
        (self.root / "src" / "worker.py").write_text("# source version\n")
        (self.root / "manifest.json").write_text(json.dumps({"config_sha256": "wrong", "worker_sha256": "wrong"}))
        with mock.patch.object(sys, "argv", ["run.py", "--root", str(self.root)]):
            with self.assertRaisesRegex(RuntimeError, "configuration or preprocessing worker changed"):
                runner.main()

    def test_completed_category_output_corruption_refuses_resume(self):
        cfg = configuration()
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "src").mkdir()
        worker = self.root / "src" / "worker.py"
        worker.write_text("# source version\n")
        target = self.root / "raw" / "Synthetic.csv.gz"
        target.write_bytes(self.body)
        out = self.root / "categories" / "Synthetic"
        out.mkdir(parents=True)
        (out / "summary.json").write_text("tampered")
        manifest = {"config_sha256": runner.sha256(self.root / "config.json"), "worker_sha256": runner.sha256(worker),
                    "runs": [], "categories": {"Synthetic": {"status": "completed", "source": {
                        "sha256": runner.sha256(target), "size_bytes": len(self.body)},
                        "output_sha256": {"summary.json": "0"*64}}}}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with mock.patch.object(sys, "argv", ["run.py", "--root", str(self.root)]), \
                mock.patch.object(runner, "environment", return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "result hash changed"):
                runner.main()

    def test_interrupted_resume_preserves_previously_recorded_elapsed_time(self):
        cfg = configuration()
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "src").mkdir()
        worker = self.root / "src" / "worker.py"
        worker.write_text("# Preprocessing worker identity\n")
        manifest = {"config_sha256": runner.sha256(self.root / "config.json"), "worker_sha256": runner.sha256(worker),
                    "elapsed_seconds": 100.0,
                    "runs": [{"status": "finished", "elapsed_seconds": 25.0},
                             {"status": "running", "started_at": "2026-01-01T00:00:00+00:00"}],
                    "categories": {"Synthetic": {"status": "failed", "error": "synthetic interruption"}}}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        report_stub = types.SimpleNamespace(regenerate=lambda root: None)
        with mock.patch.object(sys, "argv", ["run.py", "--root", str(self.root)]), \
                mock.patch.object(runner, "environment", return_value={}), \
                mock.patch.dict(sys.modules, {"report": report_stub}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 1)  # Existing failed category remains visible.
        resumed = json.loads((self.root / "manifest.json").read_text())
        self.assertGreaterEqual(resumed["elapsed_seconds"], 100.0)
        self.assertAlmostEqual(resumed["runs"][1]["elapsed_seconds"], 75.0, places=6)

    def test_full_small_run_records_resources_and_resume_verifies_without_reprocessing(self):
        cfg = configuration()
        (self.root / "config.json").write_text(json.dumps(cfg))
        (self.root / "src").mkdir()
        shutil.copyfile(PROJECT / "src" / "worker.py", self.root / "src" / "worker.py")
        report_stub = types.SimpleNamespace(regenerate=lambda root: None)
        with mock.patch.object(sys, "argv", ["run.py", "--root", str(self.root)]), \
                mock.patch.object(runner, "environment", return_value={}), \
                mock.patch.object(downloader.urllib.request, "urlopen", side_effect=[FakeResponse(b"", len(self.body)), FakeResponse(self.body)]), \
                mock.patch.dict(sys.modules, {"report": report_stub}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 0)
        manifest = json.loads((self.root / "manifest.json").read_text())
        entry = manifest["categories"]["Synthetic"]
        self.assertEqual(entry["status"], "completed")
        self.assertGreater(entry["max_rss_kib"], 0)
        self.assertGreater(entry["processing_seconds"], 0)
        self.assertGreater(entry["total_seconds"], entry["processing_seconds"])
        self.assertEqual(entry["worker_returncode"], 0)
        self.assertEqual(len(entry["output_sha256"]), 6)
        with mock.patch.object(sys, "argv", ["run.py", "--root", str(self.root)]), \
                mock.patch.object(runner, "environment", return_value={}), \
                mock.patch.object(downloader, "download_file") as fetch, \
                mock.patch.object(runner.subprocess, "Popen") as process, \
                mock.patch.dict(sys.modules, {"report": report_stub}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 0)
        fetch.assert_not_called()
        process.assert_not_called()
        resumed = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual(resumed["categories"]["Synthetic"]["output_sha256"], entry["output_sha256"])


if __name__ == "__main__":
    unittest.main()
