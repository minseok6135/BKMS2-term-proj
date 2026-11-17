#!/usr/bin/env python3
"""Sequential, resumable full-category Amazon Reviews 2023 census."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.request


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def environment(root):
    def command(args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as e:
            return str(e)
    mem = {}
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.split(":")[0] in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                key, value = line.split(":", 1)
                mem[key + "_kib"] = int(value.split()[0])
    disk = shutil.disk_usage(root)
    import duckdb
    return dict(hostname=socket.gethostname(), platform=platform.platform(),
                os_release=Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else "",
                python=sys.version, python_executable=sys.executable, duckdb=duckdb.__version__,
                cpu=command(["lscpu"]), logical_cpus=os.cpu_count(),
                available_affinity_cpus=len(os.sched_getaffinity(0)), memory=mem,
                disk_total_bytes=disk.total, disk_free_bytes=disk.free,
                slurm={k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
                captured_at=now(), packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
                pip_freeze=command([sys.executable, str(root / 'evidence' / 'pip.pyz'), 'freeze']) if (root / 'evidence' / 'pip.pyz').exists() else command([sys.executable, "-m", "pip", "freeze"]))


def storage(root):
    sizes = {}
    for folder in ("raw", "categories", "figures", "logs", "evidence", "src", "tests"):
        sizes[folder + "_bytes"] = sum(p.stat().st_size for p in (root / folder).rglob("*") if p.is_file()) if (root / folder).exists() else 0
    sizes["total_bytes_excluding_venv"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and ".venv" not in p.parts and "__pycache__" not in p.parts)
    sizes["disk_free_bytes"] = shutil.disk_usage(root).free
    sizes["captured_at"] = now()
    return sizes


def download(root, category, config, previous):
    from download import download_file
    target = root / "raw" / (category + ".csv.gz")
    if target.exists() and previous:
        actual = sha256(target)
        if previous.get("sha256") != actual or previous.get("size_bytes") != target.stat().st_size:
            raise RuntimeError(f"Source hash/size mismatch: {target}")
        return {**previous, "local_path": str(target)}
    url = config["source"]["gzip_url_template"].format(category=category)
    metadata = download_file(url, target, connections=config["resources"].get("download_connections", 12),
                             attempts=config["resources"]["download_attempts"])
    return {**metadata, "local_path": str(target)}


def write_resources(root, manifest):
    fields = ["category", "status", "download_seconds", "processing_seconds", "total_seconds", "max_rss_kib", "source_bytes", "error",
              "attempt_count", "cumulative_download_seconds", "cumulative_processing_seconds", "cumulative_total_seconds", "cumulative_max_rss_kib"]
    with open(root / "resource_usage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for category, entry in manifest["categories"].items():
            attempts = []
            prior = entry
            while prior:
                if prior.get('status') != 'pending':
                    attempts.append(prior)
                prior = prior.get('previous_attempt')
            w.writerow(dict(category=category, status=entry["status"],
                            download_seconds=entry.get("download_seconds", ""),
                            processing_seconds=entry.get("processing_seconds", ""),
                            total_seconds=entry.get("total_seconds", ""),
                            max_rss_kib=entry.get("max_rss_kib", ""),
                            source_bytes=entry.get("source", {}).get("size_bytes", ""), error=entry.get("error", ""),
                            attempt_count=len(attempts),
                            cumulative_download_seconds=sum(a.get('download_seconds', 0) for a in attempts),
                            cumulative_processing_seconds=sum(a.get('processing_seconds', 0) for a in attempts),
                            cumulative_total_seconds=sum(a.get('total_seconds', 0) for a in attempts),
                            cumulative_max_rss_kib=max((a.get('max_rss_kib', 0) for a in attempts), default=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--only", nargs="+", help="Explicit subset for debugging; manifest still lists all categories")
    args = ap.parse_args()
    root = args.root.resolve()
    for d in ("raw", "categories", "figures", "logs", "evidence", "tmp"):
        (root / d).mkdir(parents=True, exist_ok=True)
    lock = open(root / ".run.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((root / "config.json").read_text())
    cfg_sha, worker_sha = sha256(root / "config.json"), sha256(root / "src" / "worker.py")
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config_sha256"] != cfg_sha or manifest["worker_sha256"] != worker_sha:
            raise RuntimeError("Resume refused: configuration or preprocessing worker changed")
        if manifest.get("runs") and manifest["runs"][-1].get("status") == "running":
            interrupted = manifest["runs"][-1]
            known = sum(r.get("elapsed_seconds", 0) for r in manifest["runs"][:-1])
            interrupted["elapsed_seconds"] = max(0, manifest.get("elapsed_seconds", known) - known)
            interrupted["status"] = "interrupted"
            interrupted["last_checkpoint_at"] = manifest.get("updated_at")
    else:
        manifest = dict(schema_version=1, started_at=now(), config_sha256=cfg_sha,
                        worker_sha256=worker_sha, preprocessing=cfg["preprocessing"],
                        source=cfg["source"], categories={c: {"status": "pending"} for c in cfg["categories"]}, runs=[])
    run_start = time.perf_counter()
    run = dict(started_at=now(), environment=environment(root), status="running", runner_sha256=sha256(__file__))
    manifest["runs"].append(run)
    manifest["environment"] = run["environment"]
    def checkpoint():
        manifest["updated_at"] = now()
        run["elapsed_seconds"] = time.perf_counter() - run_start
        manifest["elapsed_seconds"] = sum(r.get("elapsed_seconds", 0) for r in manifest["runs"])
        save_json(manifest_path, manifest)
        write_resources(root, manifest)
    checkpoint()
    if args.only and any(c not in cfg["categories"] for c in args.only):
        raise ValueError("Unknown --only category")
    selected = args.only or cfg["categories"]
    for category in selected:
        entry = manifest["categories"][category]
        out = root / "categories" / category
        if entry["status"] == "completed":
            if sha256(root / "raw" / (category + ".csv.gz")) != entry["source"]["sha256"]:
                raise RuntimeError(f"Resume refused: source hash changed for {category}")
            for name, digest in entry["output_sha256"].items():
                if sha256(out / name) != digest:
                    raise RuntimeError(f"Resume refused: result hash changed for {category}/{name}")
            print(f"{now()} verified completed {category}", flush=True)
            continue
        if entry["status"] == "failed" and not args.retry_failed:
            print(f"{now()} leaving failed {category}; use --retry-failed", flush=True)
            continue
        # A prior interrupted category is rerun from its verified original source.
        previous = dict(entry)
        entry.clear()
        entry.update(status="downloading", started_at=now())
        if previous.get("source"):
            entry["source"] = previous["source"]
        if previous.get("status") not in ("pending", None):
            entry["previous_attempt"] = previous
        start = time.perf_counter()
        checkpoint()
        print(f"{now()} downloading {category}", flush=True)
        try:
            entry["source"] = download(root, category, cfg, entry.get("source"))
            entry["download_seconds"] = time.perf_counter() - start
            entry["status"] = "running"
            checkpoint()
            out.mkdir(parents=True, exist_ok=True)
            proc_start = time.perf_counter()
            print(f"{now()} processing {category} ({entry['source']['size_bytes']:,} gzip bytes)", flush=True)
            command = [sys.executable, str(root / "src" / "worker.py"),
                       "--source", entry["source"]["local_path"], "--output-dir", str(out),
                       "--category", category, "--memory-limit", cfg["resources"]["duckdb_memory_limit"],
                       "--threads", str(cfg["resources"]["threads"]), "--temp-dir", str(root / "tmp" / category)]
            with open(root / "logs" / (category + ".log"), "a") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                pid, wait_status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(wait_status)
            entry["processing_seconds"] = time.perf_counter() - proc_start
            entry["max_rss_kib"] = usage.ru_maxrss
            entry["user_cpu_seconds"] = usage.ru_utime
            entry["system_cpu_seconds"] = usage.ru_stime
            entry["worker_returncode"] = child.returncode
            if child.returncode:
                raise RuntimeError(f"Worker failed with exit {child.returncode}; see logs/{category}.log and categories/{category}/invalid_rows.json")
            validation = json.loads((out / "validation.json").read_text())
            # Worker raises on failed invariant; existence is also checked here.
            if validation.get("all_checks_passed") is not True:
                raise RuntimeError("Worker validation reported failure")
            names = ["summary.json", "evaluation_capacity.csv", "user_history_histogram.csv", "item_degree_histogram.csv", "validation.json", "invalid_rows.json"]
            entry["output_sha256"] = {name: sha256(out / name) for name in names}
            entry["status"] = "completed"
            entry["finished_at"] = now()
            shutil.rmtree(root / "tmp" / category, ignore_errors=True)
            print(f"{now()} completed {category}; processing={entry['processing_seconds']:.1f}s peak_RSS={entry['max_rss_kib']/1024**2:.2f}GiB", flush=True)
        except Exception as e:
            entry["status"] = "failed"
            entry["error"] = str(e)
            entry["traceback"] = traceback.format_exc()
            entry["finished_at"] = now()
            print(f"{now()} FAILED {category}: {e}", flush=True)
        finally:
            entry["total_seconds"] = time.perf_counter() - start
            checkpoint()
    run["status"] = "finished"
    run["finished_at"] = now()
    run["elapsed_seconds"] = time.perf_counter() - run_start
    manifest["finished_at"] = now()
    manifest["all_completed"] = all(e["status"] == "completed" for e in manifest["categories"].values())
    manifest["storage"] = storage(root)
    checkpoint()
    from report import regenerate
    regenerate(root)
    manifest["storage"] = storage(root)
    checkpoint()
    print(f"{now()} finished: {sum(e['status']=='completed' for e in manifest['categories'].values())}/{len(cfg['categories'])} completed", flush=True)
    return 0 if manifest["all_completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
