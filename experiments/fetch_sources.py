"""Download or verify the Amazon Reviews 2023 inputs listed in historical_sources.json."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MANIFEST = Path(__file__).with_name("historical_sources.json")
BLOCK = 1024 * 1024


def check_stream(reader, source, label, destination=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := reader.read(BLOCK):
        size += len(chunk)
        if size > source["size_bytes"]:
            raise ValueError(f"{label}: file exceeds the expected {source['size_bytes']:,} bytes")
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if size != source["size_bytes"] or digest.hexdigest() != source["sha256"]:
        raise ValueError(f"{label}: size or SHA-256 differs from {MANIFEST.name}")


def acquire(raw_dir, category, source, verify_only=False):
    target = raw_dir / f"{category}.csv.gz"
    if target.exists() or verify_only:
        with target.open("rb") as reader:
            check_stream(reader, source, target)
        return "verified"

    raw_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=raw_dir, prefix=f".{category}-", suffix=".part") as pending:
        with urlopen(source["url"], timeout=120) as response:
            check_stream(response, source, source["url"], pending)
        pending.flush()
        try:
            # Publish the verified file atomically without replacing a concurrent download.
            os.link(pending.name, target)
        except FileExistsError:
            with target.open("rb") as reader:
                check_stream(reader, source, target)
            return "verified"
    return "downloaded"


def main():
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory for <category>.csv.gz files")
    parser.add_argument("--verify-only", action="store_true", help="Verify local files without downloading")
    parser.add_argument("--category", choices=sorted(sources), help="Process one category; default is all categories")
    args = parser.parse_args()
    for category in ([args.category] if args.category else sources):
        try:
            status = acquire(args.raw_dir, category, sources[category], args.verify_only)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{category}: {exc}\n")
        print(f"{category}: {status}", flush=True)


if __name__ == "__main__":
    main()
