"""Measure recommendation quality on the same unseen top ten for both search methods."""

import argparse
import csv
import hashlib
import json

import faiss
import numpy as np
from prepare import CATEGORIES, N_TEST, N_VALID, SEEDS, WORK, save_json

K = 10
GRAPH_M = (16, 32)
SEARCH_EF = (16, 32, 64, 128, 256)
CONSTRUCTION_EF = 40
PRIMARY_M, PRIMARY_EF = 32, 64
TARGET = 0.95
THREADS = 4


def top_ten(index, queries, seen):
    # Ask for the ten plus enough extra candidates for every possible exclusion.
    # A -1 validation target denotes an out-of-catalog item and excludes nothing.
    result = np.empty((len(queries), K), dtype="int32")
    for start in range(0, len(queries), 128):
        sl = slice(start, start + 128)
        _, ids = index.search(queries[sl], K + seen.shape[1])
        excluded = (ids[:, :, None] == seen[sl, None, :]).any(axis=2)
        keep = (ids >= 0) & ~excluded
        if np.any(keep.sum(axis=1) < K):
            raise ValueError("Fewer than ten unseen items")
        mask = keep & (np.cumsum(keep, axis=1) <= K)
        result[sl] = ids[mask].reshape(-1, K)
    if np.any(np.diff(np.sort(result, axis=1), axis=1) == 0):
        raise ValueError("Duplicate recommendation")
    return result


def quality(top, targets):
    hits = top == targets[:, None]
    discounts = 1 / np.log2(np.arange(2, K + 2))
    return hits.any(axis=1), (hits * discounts).sum(axis=1)


def metrics(top, exact, targets):
    hits, ndcg = quality(top, targets)
    exact_hits, exact_ndcg = quality(exact, targets)
    overlap = (top[:, :, None] == exact[:, None, :]).any(axis=2).sum(axis=1)
    row = {
        "n_queries": len(targets),
        "warm_users": int((targets >= 0).sum()),
        "overlap_items": int(overlap.sum()),
        "ann_recall": float(overlap.mean() / K),
    }
    for suffix, mask in [("", np.ones(len(targets), dtype=bool)), ("_warm", targets >= 0)]:
        for key, values in [
            ("exact_recall", exact_hits),
            ("ann_relevance_recall", hits),
            ("exact_ndcg", exact_ndcg),
            ("ann_ndcg", ndcg),
        ]:
            row[key + suffix] = float(values[mask].mean())
        row["delta_recall" + suffix] = (
            row["ann_relevance_recall" + suffix] - row["exact_recall" + suffix]
        )
        row["delta_ndcg" + suffix] = row["ann_ndcg" + suffix] - row["exact_ndcg" + suffix]
    return row


def verify_flat(vectors, queries, seen, flat_top):
    # Independent exhaustive dot products on a fixed set of real queries per split.
    # A difference is allowed only at float32 tie precision. Check rank-wise scores too.
    tol = 2e-5
    same = 0
    for j in np.linspace(0, len(queries) - 1, 16, dtype=int):
        scores = vectors @ queries[j]
        scores[seen[j, seen[j] >= 0]] = -np.inf
        ref = np.argpartition(scores, -K)[-K:]
        ref = ref[np.argsort(-scores[ref])]
        if not np.allclose(scores[flat_top[j]], scores[ref], rtol=tol, atol=tol):
            raise ValueError("FlatIP failed independent exhaustive top-10 check")
        same += int(set(flat_top[j]) == set(ref))
    return same


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(category, seed, *, work=WORK, graph_order=GRAPH_M):
    faiss.omp_set_num_threads(THREADS)
    split = work / category
    d = split / str(seed)
    census = json.loads((split / "split.json").read_text())
    data = np.load(split / "queries.npz")
    ids, train_seen = data["users"], data["train_seen"]
    if len(np.unique(ids)) != N_VALID + N_TEST or len(ids) != N_VALID + N_TEST:
        raise ValueError("Query cohorts must be disjoint and complete")
    p = np.memmap(d / "users.f32", dtype="float32", mode="r", shape=(census["retained_users"], 64))
    v = np.memmap(d / "items.f32", dtype="float32", mode="r", shape=(census["train_items"], 65))
    queries = np.column_stack((p[ids], np.ones(len(ids), dtype="float32")))
    if not np.isfinite(queries).all() or not np.isfinite(v).all():
        raise ValueError("Non-finite embedding")
    cohorts = {
        "validation": (queries[:N_VALID], train_seen[:N_VALID], data["val"][:N_VALID]),
        "test": (
            queries[N_VALID:],
            np.column_stack((train_seen[N_VALID:], data["val"][N_VALID:])),
            data["test"][N_VALID:],
        ),
    }
    audit = {
        "category": category,
        "seed": seed,
        "faiss": faiss.__version__,
        "faiss_threads": THREADS,
        "efConstruction": CONSTRUCTION_EF,
        "query_id_sha256": census["query_id_sha256"],
        "item_vector_sha256": fingerprint(d / "items.f32"),
        "user_vector_sha256": fingerprint(d / "users.f32"),
        "flat_checks": {},
        "graph_sha256": {},
    }
    flat = faiss.IndexFlatIP(v.shape[1])
    flat.add(v)
    exact = {}
    for stage, (q, seen, target) in cohorts.items():
        exact[stage] = top_ten(flat, q, seen)
        audit["flat_checks"][stage] = {
            "checked": 16,
            "identical_sets": verify_flat(v, q, seen, exact[stage]),
            "rank_scores_passed": True,
        }
        np.save(d / f"{stage}_exact.npy", exact[stage])
    del flat
    rows = []
    for m in graph_order:
        idx = faiss.IndexHNSWFlat(v.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = CONSTRUCTION_EF
        print(category, seed, "building HNSW", m, flush=True)
        idx.add(v)
        graph = d / f"hnsw_m{m}.faiss"
        faiss.write_index(idx, str(graph.with_suffix(".tmp")))
        graph.with_suffix(".tmp").replace(graph)
        audit["graph_sha256"][m] = fingerprint(graph)
        selected = None
        for stage, (q, seen, targets) in cohorts.items():
            for ef in SEARCH_EF:
                idx.hnsw.efSearch = ef
                ann = top_ten(idx, q, seen)
                score = metrics(ann, exact[stage], targets)
                if (
                    stage == "validation"
                    and selected is None
                    and score["overlap_items"] >= int(TARGET * N_VALID * K)
                ):
                    selected = ef
                rows.append(dict(category=category, seed=seed, split=stage, m=m, ef=ef, **score))
                np.save(d / f"{stage}_m{m}_ef{ef}.npy", ann)
        audit.setdefault("validation_selected_ef", {})[m] = selected
        print(category, seed, "M", m, "selected ef", selected, flush=True)
    temp = d / "metrics.csv.tmp"
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(d / "metrics.csv")
    save_json(d / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    evaluate(args.category, args.seed)
