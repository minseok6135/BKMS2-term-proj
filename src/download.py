#!/usr/bin/env python3
"""Verified parallel byte-range downloads of official, unchanged source files.

The concurrency applies to disjoint byte ranges of one category, never to
multiple category preprocessing workers. Unsupported ranges fall back to one
ordinary streaming GET. A completed-file sidecar precedes atomic publication.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request


BLOCK_SIZE = 8 * 1024 * 1024
TIMEOUT_SECONDS = 180
USER_AGENT = "Amazon2023-reproducible-census/1.0"


class RangeUnsupported(RuntimeError):
    """A server ignored a byte-range request; the body has not been consumed."""


class SourceChanged(RuntimeError):
    """Range responses do not describe one consistent source representation."""


def _headers(extra=None):
    result = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    result.update(extra or {})
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        import os
        os.fsync(handle.fileno())
    temporary.replace(path)


def _representation_matches(headers, identity):
    if headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
        raise SourceChanged("Server returned an encoded representation despite Accept-Encoding: identity")
    for key in ("ETag", "Last-Modified"):
        expected = identity.get(key)
        actual = headers.get(key)
        if expected and actual and expected != actual:
            raise SourceChanged(f"Source {key} changed between HEAD and download: {expected!r} != {actual!r}")


def _metadata(url, resolved_url, target, size, digest, headers, attempt, method, **extra):
    return {
        "url": url,
        "resolved_url": resolved_url,
        "size_bytes": size,
        "sha256": digest,
        "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "headers": dict(headers),
        "local_path": str(target),
        "compression": "gzip" if target.name.endswith(".gz") else "none",
        "attempt": attempt,
        "download_method": method,
        **extra,
    }


def _publish(temporary, target, metadata):
    # An interruption after rename cannot strand a completed file without its
    # provenance. A sidecar with no final file is safe and is replaced on retry.
    sidecar = target.with_suffix(target.suffix + ".source.json")
    _atomic_json(sidecar, metadata)
    temporary.replace(target)


def _sequential(url, target, attempts, identity=None, expected_size=None):
    identity = identity or {}
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            digest = hashlib.sha256()
            size = 0
            request = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                if response.status != 200:
                    raise RuntimeError(f"Ordinary GET returned HTTP {response.status}, expected 200")
                _representation_matches(response.headers, identity)
                response_length = response.headers.get("Content-Length")
                resolved_url, response_headers = response.geturl(), dict(response.headers)
                with temporary.open("wb") as handle:
                    while True:
                        block = response.read(BLOCK_SIZE)
                        if not block:
                            break
                        handle.write(block)
                        digest.update(block)
                        size += len(block)
            for expected in (response_length, expected_size):
                if expected is not None and size != int(expected):
                    # A short body with unchanged validators is a transfer
                    # failure. Restart this GET; only validator/representation
                    # changes above establish that the source itself changed.
                    raise RuntimeError(f"Source transfer length mismatch: received {size}, expected {expected}")
            if size < 20:
                raise RuntimeError("Source is too small to be a valid gzip CSV")
            metadata = _metadata(url, resolved_url, target, size, digest.hexdigest(), response_headers,
                                 attempt, "sequential")
            _publish(temporary, target, metadata)
            return metadata
        except SourceChanged:
            raise
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(min(attempt, 3))
    raise AssertionError("unreachable")


def download_file(url, target: Path, connections=12, attempts=3):
    """Download one complete source and return its verified provenance metadata.

    Each range must return exact HTTP 206 Content-Range and length. HEAD
    validators are carried in If-Range and checked again on each response.
    Completed bytes are concatenated once while SHA-256 is computed over the
    exact original compressed file. No gzip decompression/recompression occurs.
    """
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    connections, attempts = int(connections), int(attempts)
    if connections < 1 or attempts < 1:
        raise ValueError("connections and attempts must be positive")
    sidecar = target.with_suffix(target.suffix + ".source.json")
    if target.exists():
        if not sidecar.exists():
            raise RuntimeError(f"Existing source has no verified provenance sidecar: {target}")
        existing = json.loads(sidecar.read_text(encoding="utf-8"))
        if existing.get("url") != url or existing.get("size_bytes") != target.stat().st_size:
            raise RuntimeError(f"Existing source metadata does not match requested source: {target}")
        if existing.get("sha256") != _sha256(target):
            raise RuntimeError(f"Existing source SHA-256 does not match provenance: {target}")
        return existing

    identity = {}
    resolved_url = url
    try:
        request = urllib.request.Request(url, method="HEAD", headers=_headers())
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            identity = dict(response.headers)
            # HTTP header dictionaries are case insensitive; saved dictionaries
            # may preserve lowercase, so normalize the fields used below.
            for key in ("ETag", "Last-Modified", "Content-Length", "Accept-Ranges", "Content-Encoding"):
                if response.headers.get(key) is not None:
                    identity[key] = response.headers.get(key)
            resolved_url = response.geturl()
            _representation_matches(response.headers, {})
    except SourceChanged:
        raise
    except (urllib.error.URLError, OSError):
        # A failed/unsupported HEAD does not prevent a verified ordinary GET.
        return _sequential(url, target, attempts)
    try:
        total_size = int(identity.get("Content-Length", ""))
    except ValueError:
        total_size = None
    if (connections == 1 or not total_size or total_size <= BLOCK_SIZE or
            identity.get("Accept-Ranges", "").lower() != "bytes"):
        return _sequential(url, target, attempts, identity, total_size)

    validator = identity.get("ETag")
    if not validator or validator.startswith("W/"):
        validator = identity.get("Last-Modified")
    if not validator:
        # A byte count alone cannot establish that independent ranges refer to
        # one unchanged representation; use a single response in this case.
        return _sequential(url, target, attempts, identity, total_size)

    chunk_size = max(BLOCK_SIZE, math.ceil(total_size / connections))
    ranges = [(start, min(start + chunk_size, total_size) - 1)
              for start in range(0, total_size, chunk_size)]
    parts = target.with_suffix(target.suffix + ".parts")
    if parts.exists():
        shutil.rmtree(parts)
    parts.mkdir()
    def fetch_range(index, start, end):
        final = parts / f"{index:04d}_{start}_{end}.bin"
        partial = final.with_suffix(".part")
        for attempt in range(1, attempts + 1):
            try:
                extra_headers = {"Range": f"bytes={start}-{end}"}
                if validator:
                    extra_headers["If-Range"] = validator
                request = urllib.request.Request(url, headers=_headers(extra_headers))
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                    if response.status == 200:
                        # Exit immediately, before reading any ignored full body.
                        raise RangeUnsupported("Server ignored byte Range; falling back to one ordinary GET")
                    if response.status != 206:
                        raise RuntimeError(f"Byte-range request returned HTTP {response.status}, expected 206")
                    _representation_matches(response.headers, identity)
                    content_range = response.headers.get("Content-Range", "")
                    parsed = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not parsed or tuple(map(int, parsed.groups())) != (start, end, total_size):
                        raise SourceChanged(f"Incorrect Content-Range: {content_range!r}, expected bytes {start}-{end}/{total_size}")
                    expected = end - start + 1
                    response_length = response.headers.get("Content-Length")
                    if response_length is not None and int(response_length) != expected:
                        raise SourceChanged(f"Incorrect range Content-Length {response_length}, expected {expected}")
                    received = 0
                    with partial.open("wb") as handle:
                        while True:
                            block = response.read(min(BLOCK_SIZE, expected - received + 1))
                            if not block:
                                break
                            handle.write(block)
                            received += len(block)
                            if received > expected:
                                raise SourceChanged(f"Range body exceeded expected length {expected}")
                    if received != expected:
                        raise RuntimeError(f"Truncated range: received {received}, expected {expected}")
                partial.replace(final)
                return index, final, attempt
            except (RangeUnsupported, SourceChanged):
                raise
            except Exception:
                if attempt == attempts:
                    raise
                time.sleep(min(attempt, 3))
        raise AssertionError("unreachable")

    completed = {}
    try:
        with ThreadPoolExecutor(max_workers=min(connections, len(ranges))) as pool:
            futures = [pool.submit(fetch_range, index, start, end)
                       for index, (start, end) in enumerate(ranges)]
            try:
                for future in as_completed(futures):
                    index, part, attempt = future.result()
                    completed[index] = (part, attempt)
            except Exception:
                for future in futures:
                    future.cancel()
                raise
    except RangeUnsupported:
        shutil.rmtree(parts, ignore_errors=True)
        return _sequential(url, target, attempts, identity, total_size)

    temporary = target.with_suffix(target.suffix + ".part")
    digest, size = hashlib.sha256(), 0
    with temporary.open("wb") as output:
        for index in range(len(ranges)):
            part, _ = completed[index]
            with part.open("rb") as handle:
                for block in iter(lambda: handle.read(BLOCK_SIZE), b""):
                    output.write(block)
                    digest.update(block)
                    size += len(block)
    if size != total_size:
        raise SourceChanged(f"Assembled file length {size}, expected {total_size}")
    metadata = _metadata(url, resolved_url, target, size, digest.hexdigest(), identity,
                         max(attempt for _, attempt in completed.values()), "parallel_ranges",
                         connections=min(connections, len(ranges)), range_count=len(ranges),
                         range_validator=validator)
    _publish(temporary, target, metadata)
    shutil.rmtree(parts)
    return metadata
