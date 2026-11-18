"""Evaluate top ten recommendations against all subsequent distinct reviewed products."""

import argparse
import os
from pathlib import Path

import duckdb
import faiss
import numpy as np
from evaluate import K, fingerprint
from prepare import (
    CATEGORIES,
    HISTORY,
    N_TEST,
    N_VALID,
    ROOT,
    SAMPLE_SEED,
    SEEDS,
    save_json,
)
from tutorial import read_json, save_lists, search

from src.download import download_file

WORK = Path(os.environ.get("RQ1_FUTURE_WORK", ROOT / "work/rq1-future")).resolve()
RESULTS = Path(
    os.environ.get("RQ1_FUTURE_RESULTS", ROOT / "rq1/future_results")
).resolve()


ANN_EF = 160


def prepare(category):
    folder = WORK / category
    folder.mkdir(exist_ok=True, parents=True)
    source = read_json(ROOT / "manifest.json")["categories"][category]["source"]
    raw = ROOT / "raw" / (category + ".csv.gz")
    raw.parent.mkdir(exist_ok=True)
    if not raw.exists():
        download_file(source["url"], raw)
    if fingerprint(raw) != source["sha256"]:
        raise ValueError("Source review file changed")
    census = read_json(ROOT / "categories" / category / "summary.json")
    with duckdb.connect() as db:
        db.execute("SET threads=6")
        db.execute("SET memory_limit='20GB'")
        db.execute(
            """
            CREATE TEMP TABLE pairs AS
            SELECT user_id, parent_asin, min(timestamp::BIGINT) AS ts
            FROM read_csv(?,header=true,all_varchar=true) GROUP BY user_id,parent_asin
        """,
            [str(raw)],
        )
        db.execute("""
            CREATE TEMP TABLE users AS
            SELECT user_id,n,(row_number() OVER(ORDER BY user_id)-1)::INTEGER AS u
            FROM (SELECT user_id, count(*) AS n FROM pairs GROUP BY user_id HAVING count(*)>=3)
        """)
        pool = db.execute(
            "SELECT u FROM users WHERE n>=? ORDER BY u", [HISTORY + 2]
        ).fetchnumpy()["u"]
        sample = np.random.default_rng(SAMPLE_SEED).choice(
            pool, N_VALID + N_TEST, replace=False
        )
        db.execute(
            "CREATE TEMP TABLE cohort AS SELECT unnest(?::INTEGER[]) AS u, unnest(range(?)) AS pos",
            [sample.tolist(), len(sample)],
        )
        db.execute(
            """
            CREATE TEMP TABLE ranked AS
            SELECT u, parent_asin, pos, row_number() OVER(PARTITION BY u ORDER BY ts,parent_asin) AS seq,
                   CASE WHEN pos IS NULL THEN n-2 ELSE ? END AS cutoff
            FROM pairs JOIN users USING(user_id) LEFT JOIN cohort USING(u)
        """,
            [HISTORY],
        )
        db.execute("""
            CREATE TEMP TABLE items AS SELECT parent_asin, (row_number() OVER(ORDER BY parent_asin)-1)::INTEGER AS i
            FROM (SELECT DISTINCT parent_asin FROM ranked WHERE seq<=cutoff)
        """)
        tr = db.execute("""
            SELECT u,i FROM ranked JOIN items USING(parent_asin) WHERE seq<=cutoff ORDER BY u,i
        """).fetchnumpy()
        # Negative IDs identify distinct future products outside the train-only search catalog.
        future = db.execute("""
            WITH held AS (
                SELECT pos,seq,parent_asin,i FROM ranked LEFT JOIN items USING(parent_asin)
                WHERE pos IS NOT NULL AND seq>cutoff
            ), cold AS (
                SELECT parent_asin, -(row_number() OVER (ORDER BY parent_asin))::INTEGER AS unknown_id
                FROM (SELECT DISTINCT parent_asin FROM held WHERE i IS NULL)
            )
            SELECT pos, coalesce(i,unknown_id)::INTEGER AS i FROM held LEFT JOIN cold USING(parent_asin)
            ORDER BY pos,seq
        """).fetchnumpy()
        user_count = db.execute("SELECT count(*) FROM users").fetchone()[0]
    users, items = tr["u"], tr["i"]
    history = np.bincount(users)
    offsets = np.r_[0, history.cumsum()].astype("int32")
    degree = np.bincount(items)
    counts = np.bincount(future["pos"])
    future_offsets = np.r_[0, counts.cumsum()].astype("int32")
    targets = future["i"]
    seen = items[offsets[sample, None] + np.arange(HISTORY)]
    if (
        len(history) != user_count
        or user_count != census["retained_users"]
        or len(counts) != len(sample)
        or counts.min() < 2
        or not (history[sample] == HISTORY).all()
        or not (degree > 0).all()
        or len(users) != census["train_interactions"] - int((counts - 2).sum())
    ):
        raise ValueError(
            "Future split disagrees with the source census or five-history design"
        )
    for prior, held in zip(seen, np.split(targets, future_offsets[1:-1]), strict=True):
        if np.unique(held).size != len(held) or np.intersect1d(prior, held).size:
            raise ValueError("Repeat or leaked target product")
    for name, data in (("users", users), ("items", items), ("offsets", offsets)):
        dst = folder / f"{name}.i32"
        tmp = dst.with_suffix(".tmp")
        data.tofile(tmp)
        tmp.replace(dst)
    save_lists(
        folder / "cohort.npz",
        users=sample,
        seen=seen,
        future_offsets=future_offsets,
        targets=targets,
    )
    audit = {
        "category": category,
        "sample_seed": SAMPLE_SEED,
        "source_sha256": source["sha256"],
        "train_users": len(history),
        "train_items": len(degree),
        "train_interactions": len(items),
        "eligible_users": len(pool),
        "max_train_history": int(history.max()),
        "history": HISTORY,
        "train_item_degree_le5_ratio": float(np.mean(degree <= 5)),
        "split_sha256": {
            name: fingerprint(folder / name)
            for name in ("users.i32", "items.i32", "offsets.i32", "cohort.npz")
        },
    }
    for stage, sl in (
        ("validation", slice(0, N_VALID)),
        ("test", slice(N_VALID, None)),
    ):
        ns = counts[sl]
        cold = (
            targets[: future_offsets[N_VALID]]
            if stage == "validation"
            else targets[future_offsets[N_VALID] :]
        )
        audit[stage] = {
            "users": len(ns),
            "targets": int(ns.sum()),
            "cold_targets": int((cold < 0).sum()),
            "mean_targets": float(ns.mean()),
            "min_targets": int(ns.min()),
            "max_targets": int(ns.max()),
            "users_above_ten": int((ns > 10).sum()),
        }
    save_json(folder / "split.json", audit)
    print(category, audit["test"], flush=True)


def load_split(category):
    folder = WORK / category
    audit = read_json(folder / "split.json")
    if audit["category"] != category or audit["split_sha256"][
        "cohort.npz"
    ] != fingerprint(folder / "cohort.npz"):
        raise ValueError("Cohort fingerprint or category mismatch")
    with np.load(folder / "cohort.npz") as data:
        users, seen, offsets, targets = (
            data[k] for k in ("users", "seen", "future_offsets", "targets")
        )
    if (
        len(users) != N_VALID + N_TEST
        or len(np.unique(users)) != len(users)
        or seen.shape != (len(users), HISTORY)
        or len(offsets) != len(users) + 1
        or offsets[0] != 0
        or offsets[-1] != len(targets)
        or np.any(np.diff(offsets) < 2)
    ):
        raise ValueError("Invalid held-out histories")
    return audit, users, seen, offsets, targets


def exact_lists(items, queries, seen, count):
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    quality = np.empty((len(queries), K), dtype=np.int32)
    # Five excluded items imply that the first 15 exhaustive candidates suffice.
    for start in range(0, len(queries), 2000):
        sl = slice(start, start + 2000)
        _, ids = flat.search(queries[sl], K + HISTORY)
        keep = ~(ids[:, :, None] == seen[sl, None, :]).any(axis=2)
        quality[sl] = ids[keep & (keep.cumsum(axis=1) <= K)].reshape(-1, K)
    sample = np.linspace(0, len(queries) - 1, 32, dtype=int)
    reference = search(flat, queries[sample], count, seen[sample])
    scores = np.einsum("qkd,qd->qk", items[quality[sample]], queries[sample])
    ref_scores = np.einsum("qkd,qd->qk", items[reference], queries[sample])
    np.testing.assert_allclose(scores, ref_scores, rtol=2e-5, atol=2e-5)
    return quality


def evaluate(category, seed):
    faiss.omp_set_num_threads(1)
    folder = WORK / category
    case = folder / str(seed)
    model = case / "adam"
    audit, users, seen, _, _ = load_split(category)
    if (
        not (model / "training.csv").is_file()
        or len((model / "training.csv").read_text().splitlines()) != 51
    ):
        raise ValueError("Expected a completed 50-epoch Adam model")
    v = np.memmap(model / "items.f32", mode="r", dtype="float32").reshape(-1, 65)
    u = np.memmap(model / "users.f32", mode="r", dtype="float32").reshape(-1, 64)
    if (len(v), len(u)) != (audit["train_items"], audit["train_users"]):
        raise ValueError("Model does not match training split")
    queries = np.column_stack((u[users], np.ones(len(users), dtype="float32")))
    count = K + audit["max_train_history"]
    quality = exact_lists(v, queries, seen, count)
    print(category, seed, "exact ready", flush=True)
    graph = faiss.IndexHNSWFlat(v.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.add(v)
    index_file = case / "hnsw.faiss"
    tmp = index_file.with_suffix(".tmp")
    faiss.write_index(graph, str(tmp))
    tmp.replace(index_file)
    graph.hnsw.efSearch = ANN_EF
    recommendations = search(graph, queries, count, seen)
    save_lists(
        case / "rankings.npz", exact=quality, **{f"ef_{ANN_EF}": recommendations}
    )
    save_json(
        case / "evaluation.json",
        {
            "category": category,
            "seed": seed,
            "faiss": faiss.__version__,
            "cohort_sha256": audit["split_sha256"]["cohort.npz"],
            "split_sha256": fingerprint(folder / "split.json"),
            "model_sha256": {
                n: fingerprint(model / n) for n in ("items.f32", "users.f32")
            },
            "index_sha256": fingerprint(index_file),
            "rankings_sha256": fingerprint(case / "rankings.npz"),
            "max_seen": count - K,
            "m": 32,
            "efConstruction": int(graph.hnsw.efConstruction),
            "efSearch": ANN_EF,
        },
    )
    print(category, seed, "all rankings ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "evaluate"):
        task = args.add_parser(action)
        task.add_argument("category", choices=CATEGORIES)
        if action == "evaluate":
            task.add_argument("seed", type=int, choices=SEEDS)
    arg = parser.parse_args()
    if arg.action == "evaluate":
        evaluate(arg.category, arg.seed)
    else:
        prepare(arg.category)
