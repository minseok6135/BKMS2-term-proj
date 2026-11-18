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
from tutorial import SEARCH_EF, read_json, save_lists, search

from src.download import download_file

HISTORY_POLICY = os.environ.get("RQ1_HISTORY_POLICY", "all")
if HISTORY_POLICY not in ("all", "five"):
    raise ValueError("RQ1_HISTORY_POLICY must be all or five")
RUN_NAME = "rq1-all-history" if HISTORY_POLICY == "all" else "rq1-future"
RESULT_NAME = "all_history_results" if HISTORY_POLICY == "all" else "future_results"
WORK = Path(os.environ.get("RQ1_FUTURE_WORK", ROOT / "work" / RUN_NAME)).resolve()
RESULTS = Path(
    os.environ.get("RQ1_FUTURE_RESULTS", ROOT / "rq1" / RESULT_NAME)
).resolve()

ANN_EF = 160


def prepare(category):
    folder = WORK / category
    folder.mkdir(exist_ok=True, parents=True)
    previous = folder / "split.json"
    if (
        previous.is_file()
        and read_json(previous).get("history_policy", "five") != HISTORY_POLICY
    ):
        raise ValueError("This directory contains a different history split")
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
        sizes = db.execute("SELECT n FROM users ORDER BY u").fetchnumpy()["n"]
        pool = np.arange(len(sizes), dtype=np.int32)
        if HISTORY_POLICY == "five":
            pool = pool[sizes >= HISTORY + 2]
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
                   CASE WHEN ? = 'all' THEN least((4*n)//5, n-2)
                        WHEN pos IS NULL THEN n-2 ELSE ? END AS cutoff
            FROM pairs JOIN users USING(user_id) LEFT JOIN cohort USING(u)
        """,
            [HISTORY_POLICY, HISTORY],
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
    seen = [items[offsets[u] : offsets[u + 1]] for u in sample]
    if HISTORY_POLICY == "all":
        expected = np.minimum(4 * sizes // 5, sizes - 2)
    else:
        expected = sizes - 2
        expected[sample] = HISTORY
    np.testing.assert_array_equal(history, expected)
    np.testing.assert_array_equal(counts, sizes[sample] - history[sample])
    if (
        len(history) != user_count
        or user_count != census["retained_users"]
        or len(counts) != len(sample)
        or counts.min() < 2
        or not (degree > 0).all()
        or sizes.sum() - 2 * len(sizes) != census["train_interactions"]
    ):
        raise ValueError("Future split disagrees with the source census")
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
        seen_items=np.concatenate(seen),
        seen_offsets=np.r_[0, np.cumsum(history[sample])],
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
        "history_policy": HISTORY_POLICY,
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
            "min_history": int(history[sample[sl]].min()),
            "mean_history": float(history[sample[sl]].mean()),
            "median_history": float(np.median(history[sample[sl]])),
            "max_history": int(history[sample[sl]].max()),
            "history_above_five": int((history[sample[sl]] > 5).sum()),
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
        users, offsets, targets = (
            data[k] for k in ("users", "future_offsets", "targets")
        )
        if "seen_offsets" in data:
            boundaries = data["seen_offsets"]
            seen_items = data["seen_items"]
            if (
                len(boundaries) != len(users) + 1
                or boundaries[0] != 0
                or boundaries[-1] != len(seen_items)
                or np.any(np.diff(boundaries) < 1)
            ):
                raise ValueError("Invalid past review boundaries")
            seen = np.split(seen_items, boundaries[1:-1])
        else:
            seen = list(data["seen"])
    if (
        len(users) != N_VALID + N_TEST
        or len(np.unique(users)) != len(users)
        or audit.get("history_policy", "five") != HISTORY_POLICY
        or len(seen) != len(users)
        or len(offsets) != len(users) + 1
        or offsets[0] != 0
        or offsets[-1] != len(targets)
        or np.any(np.diff(offsets) < 2)
    ):
        raise ValueError("Invalid held-out histories")
    return audit, users, seen, offsets, targets


def exact_lists(items, queries, seen, count, raw=None):
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    quality = np.empty((len(queries), K), dtype=np.int32)
    # Score the whole catalog for every query, then expand only rows with too few unseen products.
    for start in range(0, len(queries), 2000):
        _, ids = flat.search(queries[start : start + 2000], min(len(items), 2 * K))
        if raw is not None:
            raw[start : start + len(ids)] = ids[:, :K]
        for row, candidates in enumerate(ids, start):
            past = seen[row]
            eligible = candidates[~np.isin(candidates, past)]
            if len(eligible) < K:
                _, expanded = flat.search(
                    queries[row : row + 1], min(len(items), K + len(past))
                )
                eligible = expanded[0][~np.isin(expanded[0], past)]
            quality[row] = eligible[:K]
    sample = np.linspace(0, len(queries) - 1, min(32, len(queries)), dtype=int)
    reference = search(flat, queries[sample], count, [seen[i] for i in sample])
    scores = np.einsum("qkd,qd->qk", items[quality[sample]], queries[sample])
    ref_scores = np.einsum("qkd,qd->qk", items[reference], queries[sample])
    np.testing.assert_allclose(scores, ref_scores, rtol=2e-5, atol=2e-5)
    if raw is not None:
        reference = search(flat, queries[sample], K)
        raw_scores = np.einsum("qkd,qd->qk", items[raw[sample]], queries[sample])
        ref_scores = np.einsum("qkd,qd->qk", items[reference], queries[sample])
        np.testing.assert_allclose(raw_scores, ref_scores, rtol=2e-5, atol=2e-5)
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
    raw = (
        np.empty((len(queries), K), dtype=np.int32) if HISTORY_POLICY == "all" else None
    )
    quality = exact_lists(v, queries, seen, count, raw)
    print(category, seed, "exact ready", flush=True)
    graph = faiss.IndexHNSWFlat(v.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.add(v)
    index_file = case / "hnsw.faiss"
    tmp = index_file.with_suffix(".tmp")
    faiss.write_index(graph, str(tmp))
    tmp.replace(index_file)
    graph.hnsw.efSearch = ANN_EF
    recommendations = search(graph, queries, count, seen)
    rankings = {"exact": quality, f"ef_{ANN_EF}": recommendations}
    if raw is not None:
        rankings["raw_exact"] = raw
        for ef in SEARCH_EF:
            graph.hnsw.efSearch = ef
            rankings[f"raw_{ef}"] = search(graph, queries, K)
    save_lists(case / "rankings.npz", **rankings)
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
