"""Run the original RQ1 retrieval protocol on the frozen mini-batch SGD embeddings."""

import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import PRIMARY_EF, PRIMARY_M, THREADS, K, evaluate, fingerprint
from prepare import CATEGORIES, N_VALID, SEEDS, WORK, save_json
from summarize import main as summarize_retrieval

MODELS = Path(os.environ.get("RQ1_OPT_WORK", WORK.parent / "rq1-optimizer")).resolve()
RUN = Path(os.environ.get("RQ1_BATCH_ANN_WORK", WORK.parent / "rq1-batch-sgd-ann")).resolve()
RESULTS = Path(os.environ.get("RQ1_BATCH_ANN_RESULTS", HERE / "results" / "batch_sgd_ann")).resolve()


def link_input(source, destination):
    if destination.is_symlink():
        if destination.resolve(strict=True) != source.resolve(strict=True):
            raise ValueError(f"Staged input points to a different file: {destination}")
    else:
        try:
            destination.symlink_to(source.resolve(strict=True))
        except FileExistsError:
            if not destination.samefile(source):
                raise


def run_case(category, seed):
    split = WORK / category
    saved = MODELS / category / str(seed)
    frozen = saved / "batch_sgd"
    staged = RUN / category
    case = staged / str(seed)
    case.mkdir(parents=True, exist_ok=True)
    evidence = json.loads((saved / "evaluation.json").read_text())
    if evidence["category"] != category or evidence["seed"] != seed:
        raise ValueError("Optimizer comparison identity mismatch")
    sources = {
        "split.json": (split, staged, evidence["split_sha256"]),
        "queries.npz": (split, staged, evidence["cohort_file_sha256"]),
        "items.f32": (frozen, case, evidence["models"]["batch_sgd"]["items_sha256"]),
        "users.f32": (frozen, case, evidence["models"]["batch_sgd"]["users_sha256"]),
    }
    for name, (src, dest, digest) in sources.items():
        if fingerprint(src / name) != digest:
            raise ValueError(f"Frozen input fingerprint mismatch: {src / name}")
        link_input(src / name, dest / name)
    evaluate(category, seed, work=RUN, graph_order=(32, 16))
    verify_exact(category, seed)


def verify_exact(category, seed):
    case = RUN / category / str(seed)
    saved = MODELS / category / str(seed)
    for stage in ("validation", "test"):
        if not np.array_equal(
            np.load(case / f"{stage}_exact.npy"), np.load(saved / f"batch_sgd_{stage}.npy")
        ):
            raise ValueError(f"Optimizer comparison Exact rankings differ: {category}/{seed}/{stage}")
    print(category, seed, "all adjusted-SGD Exact rankings reproduced", flush=True)


def replay_primary(category, seed):
    """Verify the serialized inner-product index and replay individual held-out queries."""
    case = RUN / category / str(seed)
    source = MODELS / category / str(seed) / "batch_sgd"
    graph = faiss.read_index(str(case / f"hnsw_m{PRIMARY_M}.faiss"))
    items = np.memmap(source / "items.f32", dtype=np.float32, mode="r").reshape(-1, 65)
    users = np.memmap(source / "users.f32", dtype=np.float32, mode="r").reshape(-1, 64)
    if (graph.metric_type, graph.ntotal, graph.d, graph.hnsw.nb_neighbors(1)) != (
        faiss.METRIC_INNER_PRODUCT,
        len(items),
        65,
        PRIMARY_M,
    ):
        raise ValueError("Unexpected index type, size, dimension or M")
    for item in np.linspace(0, len(items) - 1, 32, dtype=int):
        np.testing.assert_array_equal(graph.reconstruct(int(item)), items[item])
    graph.hnsw.efSearch = PRIMARY_EF
    faiss.omp_set_num_threads(THREADS)
    with np.load(WORK / category / "queries.npz") as data:
        ids, train_seen, val = data["users"], data["train_seen"], data["val"]
    for stage, offset, n in [("validation", 0, N_VALID), ("test", N_VALID, len(ids) - N_VALID)]:
        saved = np.load(case / f"{stage}_m{PRIMARY_M}_ef{PRIMARY_EF}.npy")
        for i in np.linspace(0, n - 1, 32, dtype=int):
            j = offset + i
            seen = train_seen[j].tolist()
            if stage == "test":
                seen.append(int(val[j]))
            query = np.append(users[ids[j]], np.float32(1))[None, :]
            _, raw = graph.search(query, K + len(seen))
            top = [v for v in raw[0] if v >= 0 and v not in seen][:K]
            np.testing.assert_array_equal(top, saved[i])
    return {
        "category": category,
        "seed": seed,
        "catalog": len(items),
        "identical_vectors": 32,
        "identical_validation_lists": 32,
        "identical_test_lists": 32,
    }


def summarize_cases():
    replay = []
    for category in CATEGORIES:
        for seed in SEEDS:
            verify_exact(category, seed)
            replay.append(replay_primary(category, seed))
    summarize_retrieval(work=RUN, results=RESULTS, batch_sgd=True)
    evidence = RESULTS / "verification.json"
    data = json.loads(evidence.read_text())
    data["primary_graph_replay"] = replay
    data["exact_rankings_reference"] = (
        "Identical to the frozen batch_sgd optimizer comparison for every validation and test query in each of the 12 models."
    )
    save_json(evidence, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    case = sub.add_parser("evaluate")
    case.add_argument("category", choices=CATEGORIES)
    case.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("summarize")
    sub.add_parser("run")
    args = parser.parse_args()
    if args.action == "evaluate":
        run_case(args.category, args.seed)
    else:
        if args.action == "run":
            for category in CATEGORIES:
                for seed in SEEDS:
                    run_case(category, seed)
        summarize_cases()
