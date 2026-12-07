"""Rebuild and audit one original all-history graph, or trace its search."""
import argparse
import ctypes
import os
import sys
from pathlib import Path

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from search import CATEGORIES, SEEDS, check, csv_write, dump, get_inputs, sha256
sys.path.insert(0, str(HERE.parent))
from intervention import writable_graph

COUNTS = ("born", "forward", "reverse", "adopted_f", "adopted_r", "eligible", "lost_by_horizon", "evicted", "score_pairs")
STATS = np.dtype([(k, "=i4") for k in COUNTS] + [(k, "=f8") for k in ("lost_score", "retained_score")])


def library(path):
    native = ctypes.CDLL(str(path.resolve()))
    p, i, s = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
    native.study_build.argtypes = [p, i, p, s, s]
    native.study_path.argtypes = [p, p, i, p, p, p, i]
    return native


def equal_graph(a, b):
    return (a.hnsw.entry_point == b.hnsw.entry_point and a.hnsw.max_level == b.hnsw.max_level and
            all(np.array_equal(faiss.vector_to_array(getattr(a.hnsw, field)),
                               faiss.vector_to_array(getattr(b.hnsw, field)))
                for field in ("levels", "offsets", "neighbors")))


def build(args, path):
    split, ev, items, _, _, _, exact = get_inputs(args.work, args.category, args.seed)
    folder = args.work / args.category
    saved = folder / str(args.seed) / "hnsw.faiss"
    check(sha256(saved) == ev["index_sha256"], "Archived graph checksum differs")
    check(sha256(folder / "items.i32") == split["split_sha256"]["items.i32"], "Reviewer count inputs changed")
    native = library(args.lib)
    graph = faiss.IndexHNSWFlat(65, 32, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 40
    lost, stages = path / "evictions.bin", path / "stages.bin"
    check(native.study_build(int(graph.this), len(items), items.ctypes.data,
                             os.fsencode(lost), os.fsencode(stages)) == 0, "Instrumented build failed")
    archive = faiss.read_index(str(saved))
    same = equal_graph(graph, archive)
    if not same:
        control = faiss.IndexHNSWFlat(65, 32, faiss.METRIC_INNER_PRODUCT)
        control.hnsw.efConstruction = 40
        control.add(items)
        check(equal_graph(graph, control), "Hooks changed the native graph")
        faiss.write_index(graph, str(path / "rebuilt.faiss"))
    stats = np.fromfile(stages, dtype=STATS)
    check(len(stats) == len(items) and stats["born"].min() > 0 and stats["born"].max() == len(items),
          "Unexpected insertion times")
    degree = np.bincount(np.memmap(folder/"items.i32", np.int32, "r"), minlength=len(items))
    check(len(degree) == len(items) and degree.min() > 0, "Invalid reviewer degree")
    slots = np.bincount(exact[split["validation"]["users"]:].ravel(), minlength=len(items))
    neigh, offsets, width = writable_graph(faiss, graph)
    final = np.zeros(len(items), dtype=np.int64)
    for first in range(0, len(items), 8192):
        block = neigh[offsets[first:first+8192, None] + np.arange(width)]
        valid = block[block >= 0]
        np.add.at(final, valid, 1)
    adopted = stats["adopted_f"] + stats["adopted_r"]
    check(np.array_equal(adopted - stats["evicted"], final), "Edge accounting differs from final graph")
    check(lost.stat().st_size == int(stats["evicted"].sum()) * 8, "Truncated event log")
    check(np.all(stats["forward"] >= stats["adopted_f"]) and np.all(stats["reverse"] >= stats["adopted_r"])
          and np.all(stats["eligible"] >= stats["lost_by_horizon"]), "Invalid event counts")
    rows = []
    for population, weights in (("catalog", np.ones(len(items), np.int64)), ("exact_slots", slots)):
        for name, group in (("1-5", degree <= 5), ("6+", degree > 5)):
            w = weights * group
            def summed(arr):
                return float(w @ arr) if arr.dtype.kind == "f" else int(w @ arr.astype(np.int64))
            rows.append(dict(category=args.category, seed=args.seed, population=population, group=name,
                             weight=int(w.sum()), **{k:summed(stats[k]) for k in STATS.names if k != "born"},
                             final=summed(final)))
    csv_write(path/"construction.csv", rows)
    dump(path/"build.json", dict(category=args.category, seed=args.seed, ntotal=len(items),
        matching_archived_adjacency=same, stock_native_adjacency_identical=True, faiss=faiss.__version__,
        horizon=50000, evictions=int(stats["evicted"].sum()), item_hash=ev["model_sha256"]["items.f32"],
        archive_sha256=ev["index_sha256"]))
    print(args.category, args.seed, "build verified. Archive identity:", same, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "search"))
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--lib", type=Path, required=True)
    cli.add_argument("--category", choices=CATEGORIES, required=True)
    cli.add_argument("--seed", choices=SEEDS, type=int, required=True)
    args = cli.parse_args()
    faiss.omp_set_num_threads(1)
    check(faiss.__version__ == "1.15.1", "Expected Faiss 1.15.1")
    path = args.out / args.category / str(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        build(args, path)
    else:
        from restoration import measure
        measure(args, path)
