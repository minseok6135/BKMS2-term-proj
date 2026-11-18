"""Rebuild category splits, verify them against the census, and freeze query cohorts."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.download import download_file

CATEGORIES = (
    "Health_and_Household",
    "Toys_and_Games",
    "Patio_Lawn_and_Garden",
    "Arts_Crafts_and_Sewing",
)
SEEDS = (42, 43, 44)
WORK = Path(os.environ.get("RQ1_WORK", ROOT / "work" / "rq1")).resolve()
RESULTS = Path(os.environ.get("RQ1_RESULTS", ROOT / "rq1" / "results")).resolve()
HISTORY = 5
N_VALID, N_TEST = 2000, 8000
SAMPLE_SEED = 20261118


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def prepare(category):
    source = json.loads((ROOT / "manifest.json").read_text())["categories"][category]["source"]
    raw = ROOT / "raw" / (category + ".csv.gz")
    raw.parent.mkdir(exist_ok=True)
    if not raw.is_file():
        download_file(source["url"], raw)
    with raw.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"Source hash mismatch for {category}")
    d = WORK / category
    d.mkdir(parents=True, exist_ok=True)
    census = ROOT / "categories" / category
    summary = json.loads((census / "summary.json").read_text())
    with duckdb.connect() as db:
        db.execute("SET threads=8")
        db.execute("SET memory_limit='20GB'")
        db.execute(
            """
            CREATE TABLE ordered AS
            WITH pairs AS (
                SELECT user_id, parent_asin, min(timestamp::BIGINT) AS ts
                FROM read_csv(?, header=true, all_varchar=true)
                GROUP BY user_id, parent_asin
            )
            SELECT user_id, parent_asin, count(*) OVER (PARTITION BY user_id) AS n,
                row_number() OVER (PARTITION BY user_id ORDER BY ts, parent_asin) AS seq
            FROM pairs QUALIFY n >= 3
        """,
            [str(raw)],
        )
        db.execute("""
            CREATE TABLE users AS SELECT user_id,
              (row_number() OVER (ORDER BY user_id)-1)::INTEGER AS u
            FROM (SELECT DISTINCT user_id FROM ordered)
        """)
        db.execute("""
            CREATE TABLE items AS SELECT parent_asin,
              (row_number() OVER (ORDER BY parent_asin)-1)::INTEGER AS i
            FROM (SELECT DISTINCT parent_asin FROM ordered WHERE seq <= n-2)
        """)
        train = db.execute("""
            SELECT u, i FROM ordered JOIN users USING(user_id) JOIN items USING(parent_asin)
            WHERE seq<=n-2 ORDER BY u, i
        """).fetchnumpy()
        held = db.execute("""
            SELECT u, coalesce(max(i) FILTER (WHERE seq=n-1), -1)::INTEGER AS val,
                coalesce(max(i) FILTER (WHERE seq=n), -1)::INTEGER AS test
            FROM ordered JOIN users USING(user_id) LEFT JOIN items USING(parent_asin)
            WHERE seq>=n-1 GROUP BY u ORDER BY u
        """).fetchnumpy()
    u, i = train["u"], train["i"]
    val, test = held["val"], held["test"]
    hist = np.bincount(u)
    degree = np.bincount(i)
    audit = {
        "retained_users": len(hist),
        "train_interactions": len(u),
        "train_items": len(degree),
        "validation_cold_targets": int((val < 0).sum()),
        "test_cold_targets": int((test < 0).sum()),
    }
    if any(value != summary[k] for k, value in audit.items()):
        raise ValueError(f"Census mismatch: {audit}")
    if not np.array_equal(held["u"], np.arange(len(hist))) or not np.all(degree > 0):
        raise ValueError("Invalid ID map")
    for vector, filename, size_key, count_key in [
        (hist, "user_history_histogram.csv", "train_history_length", "user_count"),
        (degree, "item_degree_histogram.csv", "degree", "item_count"),
    ]:
        expected = {int(r[size_key]): int(r[count_key]) for r in read_csv(census / filename)}
        values, counts = np.unique(vector, return_counts=True)
        if dict(zip(values, counts)) != expected:
            raise ValueError(f"Census histogram mismatch: {filename}")
    pool = np.flatnonzero(hist == HISTORY)
    sample = (
        np.random.default_rng(SAMPLE_SEED).choice(pool, N_VALID + N_TEST, replace=False).astype("int32")
    )
    offsets = np.concatenate(([0], np.cumsum(hist))).astype("int32")
    seen = i[offsets[sample, None] + np.arange(HISTORY)]
    np.savez(d / "queries.npz", users=sample, train_seen=seen, val=val[sample], test=test[sample])
    offsets.tofile(d / "offsets.i32")
    i.tofile(d / "items.i32")
    # Positive pairs are shuffled globally by the trainer. Both columns use stable lexical integer IDs.
    u.tofile(d / "users.i32")
    audit.update(
        category=category,
        source_sha256=source["sha256"],
        history=HISTORY,
        item_degree_le5_ratio=float(np.mean(degree <= 5)),
        history_eligible=len(pool),
        validation_users=N_VALID,
        test_users=N_TEST,
        sample_seed=SAMPLE_SEED,
        query_id_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
    )
    save_json(d / "split.json", audit)
    print(category, audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=CATEGORIES)
    prepare(parser.parse_args().category)
