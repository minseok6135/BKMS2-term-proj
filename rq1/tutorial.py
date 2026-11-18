"""Apply the notebook's two retrieval protocols to the frozen RQ1 cohorts and BPR-Adam models."""

import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np
from evaluate import K, fingerprint
from prepare import CATEGORIES, N_TEST, N_VALID, ROOT, SEEDS, WORK, read_csv, save_json

MODELS = Path(os.environ.get("RQ1_OPT_WORK", WORK.parent / "rq1-optimizer")).resolve()
RUN = Path(os.environ.get("RQ1_TUTORIAL_WORK", WORK.parent / "rq1-tutorial")).resolve()
RESULTS = Path(
    os.environ.get("RQ1_TUTORIAL_RESULTS", ROOT / "rq1/tutorial_results")
).resolve()
SEARCH_EF = (10, 20, 40, 80, 160)
MATCH_EF = (*SEARCH_EF, 192, 224, 256, 320, 384, 512, 768, 1024, 1536, 2048)
M = 32


def read_json(path):
    return json.loads(path.read_text())


def training_inputs(category, seed):
    model = MODELS / category / str(seed) / "adam"
    split = WORK / category
    return {
        "category": category,
        "seed": seed,
        "split_sha256": fingerprint(split / "split.json"),
        "cohort_file_sha256": fingerprint(split / "queries.npz"),
        "models": {
            "adam": {
                name + "_sha256": fingerprint(model / f"{name}.f32")
                for name in ("items", "users")
            }
        },
    }


def record_training(category, seed):
    model = MODELS / category / str(seed) / "adam"
    training = read_csv(model / "training.csv")
    if len(training) != 50 or int(training[-1]["epoch"]) != 50:
        raise ValueError("Expected 50 complete Adam epochs")
    save_json(model / "inputs.json", training_inputs(category, seed))


def build(category, seed):
    split = WORK / category
    model = MODELS / category / str(seed) / "adam"
    case = RUN / category / str(seed)
    case.mkdir(exist_ok=True, parents=True)
    source_path = model / "inputs.json"
    if not source_path.exists():
        source_path = model.parent / "evaluation.json"
    source = read_json(source_path)
    current = training_inputs(category, seed)
    if any(
        source[key] != current[key]
        for key in ("category", "seed", "cohort_file_sha256", "split_sha256")
    ) or any(
        source["models"]["adam"][k] != v for k, v in current["models"]["adam"].items()
    ):
        raise ValueError("Frozen Adam model or RQ1 split mismatch")
    digests = {k: current["models"]["adam"][k + "_sha256"] for k in ("items", "users")}
    items = np.memmap(model / "items.f32", mode="r", dtype="float32").reshape(-1, 65)
    if len(items) != read_json(split / "split.json")["train_items"]:
        raise ValueError("Item catalog size mismatch")
    index_path = case / "hnsw.faiss"
    audit_path = case / "build.json"
    inputs = {
        "category": category,
        "seed": seed,
        "model_sha256": digests,
        "faiss": faiss.__version__,
        "split_sha256": source["split_sha256"],
        "queries_sha256": source["cohort_file_sha256"],
        "M": M,
        "faiss_threads": 1,
        "catalog": len(items),
    }
    if audit_path.exists() and index_path.is_file():
        audit = read_json(audit_path)
        if (
            all(audit.get(k) == v for k, v in inputs.items())
            and fingerprint(index_path) == audit["index_sha256"]
        ):
            return
    faiss.omp_set_num_threads(1)
    graph = faiss.IndexHNSWFlat(items.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    print(category, seed, "building tutorial HNSW", flush=True)
    graph.add(items)
    temp = index_path.with_suffix(".tmp")
    faiss.write_index(graph, str(temp))
    temp.replace(index_path)
    save_json(
        audit_path,
        dict(
            **inputs,
            efConstruction=int(graph.hnsw.efConstruction),
            index_sha256=fingerprint(index_path),
        ),
    )
    print(category, seed, "graph ready", flush=True)


def load_cohort(category):
    split = WORK / category
    with np.load(split / "queries.npz") as data:
        ids, history, val, test = (
            data[k] for k in ("users", "train_seen", "val", "test")
        )
    if len(np.unique(ids)) != N_VALID + N_TEST or history.shape != (
        N_VALID + N_TEST,
        5,
    ):
        raise ValueError("Unexpected cohort size or evaluation history")
    prior_val = val.copy()
    prior_val[:N_VALID] = -1
    seen = np.column_stack((history, prior_val))
    target = np.concatenate((val[:N_VALID], test[N_VALID:]))
    return ids, seen, target


def load_inputs(category, seed):
    ids, seen, target = load_cohort(category)
    d = MODELS / category / str(seed) / "adam"
    items = np.memmap(d / "items.f32", mode="r", dtype="float32").reshape(-1, 65)
    users = np.memmap(d / "users.f32", mode="r", dtype="float32").reshape(-1, 64)
    queries = np.column_stack((users[ids], np.ones(len(ids), dtype="float32")))
    offsets = np.memmap(WORK / category / "offsets.i32", mode="r", dtype="int32")
    # Notebook cell 39 computes max_seen from every row of the training CSR.
    max_seen = int(np.max(np.diff(offsets)))
    return items, queries, seen, target, K + max_seen


def search(index, queries, count, seen=None):
    result = np.empty((len(queries), K), dtype=np.int32)
    for i in range(len(queries)):
        _, ids = index.search(queries[i : i + 1], count)
        if seen is None:
            top = ids[0, :K]
        else:
            # At most len(seen[i]) excluded IDs can occur before the tenth eligible one.
            prefix = ids[0, : K + len(seen[i])]
            top = prefix[(prefix >= 0) & ~(prefix[:, None] == seen[i]).any(axis=1)][:K]
        if len(top) != K or top[-1] < 0:
            raise ValueError("Fewer than ten eligible recommendations")
        result[i] = top
    return result


def save_lists(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **arrays)
    temp.replace(path)


def popular(category):
    split = WORK / category
    items = np.memmap(split / "items.i32", dtype="int32", mode="r")
    popularity = np.bincount(items).astype(np.float64)
    _, seen, _ = load_cohort(category)
    recs = np.empty((len(seen), K), dtype=np.int32)
    for i, past in enumerate(seen):
        scores = popularity.copy()
        scores[past[past >= 0]] = -np.inf
        best = np.argpartition(-scores, K)[:K]
        recs[i] = best[np.argsort(-scores[best])]
    save_lists(RUN / category / "popularity.npz", quality=recs)
    print(category, "popularity ready", flush=True)


def exact(category, seed):
    faiss.omp_set_num_threads(1)
    items, queries, seen, _, count = load_inputs(category, seed)
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    raw = search(flat, queries, K)
    recs = search(flat, queries, count, seen)
    saved = MODELS / category / str(seed)
    case = RUN / category / str(seed)
    # Batched and individual FlatIP kernels can differ at a float32 tie.
    comparisons = {}
    for stage, rows in (
        ("validation", slice(None, N_VALID)),
        ("test", slice(N_VALID, None)),
    ):
        previous = saved / f"adam_{stage}.npy"
        if previous.is_file():
            before = np.load(previous)
            now = recs[rows]
            different = np.any(before != now, axis=1)
            for q, a, b in zip(
                queries[rows][different], before[different], now[different]
            ):
                np.testing.assert_allclose(
                    items[a] @ q, items[b] @ q, rtol=2e-5, atol=2e-5
                )
            comparisons[stage] = {
                "users": len(now),
                "identical_order": int((~different).sum()),
            }
    save_lists(case / "exact.npz", raw=raw, quality=recs)
    checks = check_numpy(items, queries[N_VALID:], raw[N_VALID:])
    save_json(
        case / "exact_checks.json",
        {"retrieved_before_filter": count, "previous_adam": comparisons, **checks},
    )
    print(category, seed, "Exact ready", flush=True)


def check_numpy(items, queries, raw):
    # Notebook cell 33 checks the first 1,000 test users. Bound the score matrix size.
    n = min(1000, len(queries))
    equal = 0
    for start in range(0, n, 16):
        sl = slice(start, min(start + 16, n))
        scores = queries[sl] @ items.T
        best = np.argpartition(-scores, K, axis=1)[:, :K]
        ref = np.sort(np.take_along_axis(scores, best, axis=1), axis=1)
        actual = np.sort(np.take_along_axis(scores, raw[sl], axis=1), axis=1)
        np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-5)
        equal += int(
            (np.sort(best, axis=1) == np.sort(raw[sl], axis=1)).all(axis=1).sum()
        )
    return {"numpy_queries": n, "numpy_identical_sets": equal}


def approximate(category, seed):
    faiss.omp_set_num_threads(1)
    case = RUN / category / str(seed)
    audit = read_json(case / "build.json")
    if fingerprint(case / "hnsw.faiss") != audit["index_sha256"]:
        raise ValueError("Saved HNSW fingerprint mismatch")
    graph = faiss.read_index(str(case / "hnsw.faiss"))
    items, queries, seen, _, count = load_inputs(category, seed)
    if graph.ntotal != len(items) or graph.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Unexpected FAISS index")
    for item in np.linspace(0, len(items) - 1, 32, dtype=int):
        np.testing.assert_array_equal(graph.reconstruct(int(item)), items[item])
    for ef in SEARCH_EF:
        graph.hnsw.efSearch = ef
        raw = search(graph, queries, K)
        recs = search(graph, queries, count, seen)
        save_lists(case / f"ef{ef}.npz", raw=raw, quality=recs)
        print(category, seed, "efSearch", ef, "ready", flush=True)


def match(category, seed):
    """Choose the first 95% validation setting, then evaluate that setting on test."""
    faiss.omp_set_num_threads(1)
    case = RUN / category / str(seed)
    audit = read_json(case / "build.json")
    if fingerprint(case / "hnsw.faiss") != audit["index_sha256"]:
        raise ValueError("Saved HNSW fingerprint mismatch")
    graph = faiss.read_index(str(case / "hnsw.faiss"))
    _, queries, seen, _, count = load_inputs(category, seed)
    with np.load(case / "exact.npz") as data:
        reference = data["raw"][:N_VALID]
    arrays = {}
    chosen = 0
    for ef in MATCH_EF:
        if ef in SEARCH_EF:
            with np.load(case / f"ef{ef}.npz") as saved:
                valid = saved["raw"][:N_VALID]
        else:
            graph.hnsw.efSearch = ef
            valid = search(graph, queries[:N_VALID], K)
            arrays[f"validation_{ef}"] = valid
        common = (valid[:, :, None] == reference[:, None, :]).any(axis=2).sum()
        if common * 100 >= 95 * K * N_VALID:
            chosen = ef
            break
    if chosen in SEARCH_EF:
        with np.load(case / f"ef{chosen}.npz") as saved:
            arrays.update({key: saved[key][N_VALID:] for key in ("raw", "quality")})
    elif chosen:
        graph.hnsw.efSearch = chosen
        arrays["raw"] = search(graph, queries[N_VALID:], K)
        arrays["quality"] = search(graph, queries[N_VALID:], count, seen[N_VALID:])
    save_lists(
        case / "matched.npz",
        selected_ef=chosen,
        index_sha256=audit["index_sha256"],
        **arrays,
    )
    print(category, seed, "95% validation efSearch", chosen or "unreached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    for action in ("popular", "record-training", "build", "exact", "ann", "match"):
        task = tasks.add_parser(action)
        task.add_argument("category", choices=CATEGORIES)
        if action != "popular":
            task.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "popular":
        popular(args.category)
    else:
        {
            "record-training": record_training,
            "build": build,
            "exact": exact,
            "ann": approximate,
            "match": match,
        }[args.action](args.category, args.seed)
