"""Remove item bias only from graph construction, then search with the original BPR scores."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np

from run import CATEGORIES, SEEDS, STATS, check, csv_write, get_inputs, library, sha256, writable_graph
from equalize_incoming import evaluate, graph_degrees
from proposal_scores import matched_weights
from search import NVALID

ARMS = ("original", "no_build_bias")


def build_without_bias(items, native):
    zero_bias = items.copy()
    zero_bias[:, -1] = 0
    graph = faiss.IndexHNSWFlat(items.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 40
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"stages.bin"
        check(native.study_build(int(graph.this), len(items), zero_bias.ctypes.data,
                                 os.fsencode(os.devnull), os.fsencode(path)) == 0, "Build failed")
        stats = np.fromfile(path, dtype=STATS)
    # Change only the vectors used for user queries; the newly built adjacency stays frozen.
    storage = faiss.downcast_index(graph.storage)
    vectors = faiss.rev_swig_ptr(storage.get_xb(), graph.d*graph.ntotal).reshape(items.shape)
    neighbors, _, _ = writable_graph(faiss, graph)
    before = hashlib.sha256(neighbors).digest()
    check(np.array_equal(vectors, zero_bias), "Unexpected construction vectors")
    vectors[:, -1] = items[:, -1]
    check(np.array_equal(vectors, items) and before == hashlib.sha256(neighbors).digest(),
          "Restoring recommendation scores modified the graph")
    return graph, stats


def measure(args):
    split, ev, items, queries, seen, truth, exact = get_inputs(args.work, args.category, args.seed)
    folder = args.work/args.category
    archive = folder/str(args.seed)/"hnsw.faiss"
    trace = args.trace/args.category/str(args.seed)
    meta = json.loads((trace/"build.json").read_text())
    check(meta["matching_archived_adjacency"] and sha256(archive) == ev["index_sha256"] == meta["archive_sha256"]
          and sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Input alignment failed")
    degrees = np.bincount(np.memmap(folder/"items.i32", np.int32, "r"), minlength=len(items))
    check(len(degrees) == len(items) and degrees.min() > 0, "Invalid reviewer counts")
    exact = exact[NVALID:]
    rare = degrees[exact] <= 5
    original = faiss.read_index(str(archive))
    old_stats = np.memmap(trace/"stages.bin", dtype=STATS, mode="r")
    born = old_stats["born"]
    weights = matched_weights(exact, degrees, born)
    opportunities = weights @ (len(items)-born)
    check(opportunities.min() > 0 and np.allclose(opportunities[0], opportunities[1]), "Unmatched opportunities")
    rows = []
    for arm in ARMS:
        if arm == "original":
            graph, stats = original, old_stats
        else:
            graph, stats = build_without_bias(items, library(args.trace/"trace.so"))
            check(np.array_equal(born, stats["born"]) and
                  np.array_equal(faiss.vector_to_array(original.hnsw.levels), faiss.vector_to_array(graph.hnsw.levels)),
                  "Layer or insertion schedule changed")
        check(graph.ntotal == len(items) and graph.hnsw.nb_neighbors(0) == 64 and graph.hnsw.efConstruction == 40,
              "Unexpected build settings")
        graph.hnsw.efSearch = 160
        neighbors, starts, width = writable_graph(faiss, graph)
        incoming, _ = graph_degrees(neighbors, starts, width)
        check(np.array_equal(incoming, stats["adopted_f"] + stats["adopted_r"] - stats["evicted"]),
              "Trace disagrees with final edges")
        probes = queries[NVALID::1000]
        scores, labels = graph.search(probes, 10)
        check(np.allclose(scores, np.einsum("bd,bkd->bk", probes, items[labels]), atol=2e-5),
              "Native search did not use the original BPR score")
        metrics = evaluate(graph, queries[NVALID:], seen[NVALID:], truth[NVALID:], exact, rare, incoming)
        rates = 10000*(weights @ stats["forward"])/opportunities
        rows.append(dict(category=args.category, seed=args.seed, arm=arm, rare_offers_per_10000=rates[0],
                         other_offers_per_10000=rates[1], **metrics))
        print(args.category, args.seed, arm, metrics["rare_recovered"], metrics["other_recovered"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_write(args.out/f"{args.category}_{args.seed}.csv", rows)


def summarize(out, dest):
    summary = []
    for cat in CATEGORIES:
        cases = []
        for seed in SEEDS:
            with (out/f"{cat}_{seed}.csv").open() as f:
                case = list(csv.DictReader(f))
            check([r["arm"] for r in case] == list(ARMS) and all(r["category"] == cat and int(r["seed"]) == seed
                  for r in case), "Incomplete case")
            for k in ("test_users", "rare_slots", "other_slots"):
                check(case[0][k] == case[1][k], "Unpaired cohort")
            cases.extend(case)
        for arm in ARMS:
            sub = [r for r in cases if r["arm"] == arm]
            def total(key):
                return sum(int(r[key]) for r in sub)
            row = dict(category=cat, arm=arm, future_hits=total("future_hits"),
                       overall_recovery=(total("rare_recovered")+total("other_recovered"))/
                                        (total("rare_slots")+total("other_slots")))
            for group in ("rare", "other"):
                row[group+"_recovery"] = total(group+"_recovered")/total(group+"_slots")
                row[group+"_mean_incoming"] = total(group+"_incoming_sum")/total(group+"_slots")
                key = group+"_offers_per_10000"
                row[key] = np.mean([float(r[key]) for r in sub])
            summary.append(row)
    for arm in ARMS:
        sub = [r for r in summary if r["category"] in CATEGORIES and r["arm"] == arm]
        metrics = {k:np.mean([r[k] for r in sub]) for k in sub[0] if k not in ("category", "arm", "future_hits")}
        summary.append(dict(category="All (equal category means; hits summed)", arm=arm,
                            future_hits=sum(r["future_hits"] for r in sub), **metrics))
    csv_write(dest, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--trace", type=Path, default=Path("runs/construction"))
    parser.add_argument("--out", type=Path, default=Path("runs/build_bias"))
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary:
        summarize(args.out, args.summary)
    elif args.category and args.seed:
        check(faiss.__version__ == "1.15.1", "Use the original Faiss version")
        faiss.omp_set_num_threads(1)
        measure(args)
    else:
        parser.error("Specify --category and --seed, or --summary")
