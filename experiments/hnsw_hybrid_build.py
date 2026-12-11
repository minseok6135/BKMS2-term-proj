"""Rebuild HNSW using item-item BPR + reviewer cosine + rare-edge TF-IDF cosine.

From the repository root, run 'python experiments/native/build_hnsw.py FAISS_SOURCE'
with the Faiss v1.15.1 source tree. The input profiles and controls come from
hnsw_hybrid_search and hnsw_direct_top10.
Run 'build CATEGORY' then 'evaluate CATEGORY' for each category, and 'report'.
"""

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import faiss
import numpy as np
from hnsw_direct_top10 import DEST as CONTROL
from hnsw_direct_top10 import FIELDS, direct_search
from hnsw_hybrid_search import OUT as PROFILES
from hnsw_hybrid_search import WORK, Search
from improve_hits import counts, read_csv
from search import (
    CATEGORIES,
    NTEST,
    NVALID,
    SEEDS,
    K,
    check,
    csv_write,
    get_inputs,
    save_arrays,
    sha256,
)
from similar_reviewers import bootstrap

DEST = Path("runs/hnsw_hybrid_build")
ARMS = ("search_only", "build_and_search")
MEASURES = (*FIELDS, "rare_targets_reached", "common_targets_reached", "items_reached")
WEIGHT = 32.0


def training_features(cat, folder, split):
    events, degree = counts(folder, split)
    check(
        sha256(folder / "users.i32") == split["split_sha256"]["users.i32"],
        "Changed training reviewers",
    )
    users = np.memmap(folder / "users.i32", np.int32, "r")
    order = np.lexsort((users, events))
    reviewers = np.ascontiguousarray(users[order])
    ptr = np.r_[0, degree.cumsum()].astype(np.int32)
    adjacent = reviewers[:-1] >= reviewers[1:]
    adjacent[ptr[1:-1] - 1] = False
    check(not adjacent.any(), "Expected distinct sorted reviewers per product")
    mask = np.bitwise_or.reduceat(
        np.left_shift(np.uint64(1), (reviewers % 64).astype(np.uint64)), ptr[:-1]
    )
    norm = np.asarray(1 / np.sqrt(degree), np.float32)
    tptr, terms, weights = (
        np.load(PROFILES / cat / f"items_{key}.npy", mmap_mode="r")
        for key in ("ptr", "terms", "values")
    )
    check(
        (tptr.dtype, terms.dtype, weights.dtype) == (np.int32, np.int32, np.float32)
        and len(tptr) == len(degree) + 1
        and tptr[-1] == len(terms) == len(weights),
        "Unexpected text matrix",
    )
    return ptr, reviewers, norm, mask, tptr, terms, weights


def make_graph(vectors, features, weight):
    graph = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 40
    fn = ct.CDLL(str((DEST / "build.so").resolve())).hybrid_build
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, *([ct.c_void_p] * 7), ct.c_int, ct.c_float]
    fn.restype = ct.c_int
    check(
        fn(
            int(graph.this),
            len(vectors),
            vectors.ctypes.data,
            *[a.ctypes.data for a in features],
            int(features[5].max()) + 1,
            weight,
        )
        == 0,
        "Failed to build index",
    )
    return graph


def build(cat, threads):
    faiss.omp_set_num_threads(threads)
    folder = WORK / cat
    dest = DEST / cat
    dest.mkdir(parents=True, exist_ok=True)
    split = json.loads((folder / "split.json").read_text())
    features = training_features(cat, folder, split)
    for seed in SEEDS:
        path = dest / f"{seed}.faiss"
        if path.exists():
            continue
        _, _, vectors, *_ = get_inputs(WORK, cat, seed)
        started = time.monotonic()
        graph = make_graph(vectors, features, WEIGHT)
        baseline = faiss.read_index(str(folder / str(seed) / "hnsw.faiss"))
        np.testing.assert_array_equal(
            faiss.vector_to_array(graph.hnsw.levels), faiss.vector_to_array(baseline.hnsw.levels)
        )
        check(
            graph.hnsw.entry_point == baseline.hnsw.entry_point
            and graph.ntotal == baseline.ntotal
            and graph.hnsw.nb_neighbors(0) == baseline.hnsw.nb_neighbors(0) == 64,
            "Different HNSW configuration",
        )
        check(
            not np.array_equal(
                faiss.vector_to_array(graph.hnsw.neighbors),
                faiss.vector_to_array(baseline.hnsw.neighbors),
            ),
            "Graph connections did not change",
        )
        tmp = path.with_suffix(".tmp")
        faiss.write_index(graph, str(tmp))
        tmp.replace(path)
        print(cat, seed, "built", round(time.monotonic() - started, 1), "s", flush=True)


def evaluate(cat, seeds):
    faiss.omp_set_num_threads(1)
    checked_weight = float(read_csv(PROFILES / "selected.csv")[0]["weight"])
    check(checked_weight == WEIGHT, "Mismatch with previous search weight")
    folder = WORK / cat
    dest = DEST / cat
    degree = counts(folder, json.loads((folder / "split.json").read_text()))[1]
    signals = Search(cat, degree)
    search, seen_mask, ids, _ = direct_search(signals)
    with np.load(folder / "cohort.npz") as cohort:
        np.testing.assert_array_equal(signals.users, cohort["users"])
    for seed in seeds:
        path = dest / f"test_{seed}.npz"
        if path.exists():
            continue
        _, _, _, queries, seen, truth, _ = get_inputs(WORK, cat, seed)
        graphs = (
            faiss.read_index(str(folder / str(seed) / "hnsw.faiss")),
            faiss.read_index(str(dest / f"{seed}.faiss")),
        )
        for graph in graphs:
            graph.hnsw.efSearch = 160
        arrays = {a: np.zeros((NTEST, len(MEASURES)), np.int32) for a in ARMS}
        for j, i in enumerate(range(NVALID, len(queries))):
            history, query = seen[i], queries[i]
            future = truth[i][truth[i] >= 0]
            is_rare = degree[future] <= 5
            signals.set_profile(i)
            seen_mask[history] = 1
            for arm, graph in zip(ARMS, graphs, strict=True):
                search(graph, query, True, WEIGHT)
                reached, _, _ = signals.search(graph, query, True, WEIGHT)
                check(
                    np.unique(ids).size == K and not seen_mask[ids].any(), "Invalid native top ten"
                )
                if j % 500 == 0:
                    check(np.isin(ids, reached).all(), "Top ten outside search trace")
                rare = degree[ids] <= 5
                hits = np.isin(ids, future)
                covered = np.isin(future, reached)
                arrays[arm][j] = (
                    (hits & rare).sum(),
                    (hits & ~rare).sum(),
                    rare.sum(),
                    (covered & is_rare).sum(),
                    (covered & ~is_rare).sum(),
                    len(reached),
                )
            signals.clear_profile(i)
            seen_mask[history] = 0
        with np.load(CONTROL / f"paired_{cat}_{seed}.npz") as control:
            np.testing.assert_array_equal(control["users"], signals.users[NVALID:])
            np.testing.assert_array_equal(arrays[ARMS[0]][:, : len(FIELDS)], control["hybrid"])
        save_arrays(path, users=signals.users[NVALID:], **arrays)
        print(cat, seed, [(a, arr.sum(0).tolist()) for a, arr in arrays.items()], flush=True)


def report():
    totals = {}
    differences = []
    available = {}
    for cat in CATEGORIES:
        folder = WORK / cat
        degree = counts(folder, json.loads((folder / "split.json").read_text()))[1]
        with np.load(folder / "cohort.npz") as cohort:
            targets = cohort["targets"][cohort["future_offsets"][NVALID] :]
        known = targets[targets >= 0]
        available[cat] = np.array([(degree[known] <= 5).sum(), (degree[known] > 5).sum()])
        paired = []
        for seed in SEEDS:
            with np.load(DEST / cat / f"test_{seed}.npz") as f:
                arms = [f[a] for a in ARMS]
                check(all(v.shape == (NTEST, len(MEASURES)) for v in arms), "Incomplete results")
                paired.append(arms[1] - arms[0])
                for arm, values in zip(ARMS, arms, strict=True):
                    totals[cat, seed, arm] = values.sum(0)
        differences.append(np.mean(paired, axis=0))
    rows = []
    for scope in (*CATEGORIES, "All"):
        for arm in ARMS:
            subset = [
                v
                for (cat, _, a), v in totals.items()
                if a == arm and (scope == "All" or scope == cat)
            ]
            summed = np.sum(subset, axis=0) / len(SEEDS)
            hits = summed[0] + summed[1]
            users = NTEST * len(subset) // len(SEEDS)
            possible = sum(v for c, v in available.items() if scope == "All" or scope == c)
            rows.append(
                dict(
                    scope=scope,
                    arm=arm,
                    users=users,
                    known_rare_targets=possible[0],
                    known_common_targets=possible[1],
                    rare_reach_rate=summed[3] / possible[0],
                    common_reach_rate=summed[4] / possible[1],
                    **dict(zip(MEASURES, summed.tolist())),
                    total_hits=hits,
                    precision10=hits / (users * K),
                    rare_share=summed[2] / (users * K),
                )
            )
    csv_write(Path("data/hnsw_hybrid_build.csv"), rows)
    intervals = []
    rng = np.random.default_rng(20261207)
    for metric, cols in (
        ("rare_hits", [0]),
        ("common_hits", [1]),
        ("total_hits", [0, 1]),
        ("rare_targets_reached", [3]),
        ("common_targets_reached", [4]),
    ):
        deltas = [d[:, cols].sum(1) for d in differences]
        low, high = bootstrap(deltas, rng)
        intervals.append(
            {
                "metric": metric,
                "change": sum(d.sum() for d in deltas),
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    csv_write(DEST / "intervals.csv", intervals)
    print(rows[-2:], intervals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "evaluate", "report"))
    cli.add_argument("category", nargs="?", choices=CATEGORIES)
    cli.add_argument("--threads", type=int, default=12)
    cli.add_argument("--seed", type=int, choices=SEEDS, help="Evaluate one completed index")
    args = cli.parse_args()
    if args.stage != "report" and args.category is None:
        cli.error("category is required")
    if args.stage == "build":
        build(args.category, args.threads)
    elif args.stage == "evaluate":
        evaluate(args.category, [args.seed] if args.seed else SEEDS)
    else:
        report()
