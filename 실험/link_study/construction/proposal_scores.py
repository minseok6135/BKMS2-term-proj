"""Replay forward candidate selection for a uniform sample of actual insertions.

For each source, exhaustive search considers exactly the products in the
builder's pre-batch snapshot. All scoring arms reuse the same sources, candidate
pool, and rank/birth-batch matched Exact recommendation slots.
"""
import argparse
import csv
import json
from pathlib import Path

import faiss
import numpy as np

from run import CATEGORIES, SEEDS, STATS, check, csv_write, sha256, writable_graph

ARMS = ("build", "exact", "no_bias", "fixed_length", "fixed_length_no_bias")


def matched_weights(exact, degree, born):
    n = len(born)
    _, batch = np.unique(born[exact].ravel(), return_inverse=True)
    strata = batch.reshape(exact.shape)*10 + np.arange(10)
    groups = [(degree[exact] <= 5), (degree[exact] > 5)]
    masks = [group & (n-born[exact] >= 50000) for group in groups]
    counts = [np.bincount(strata[m], minlength=strata.max()+1) for m in masks]
    common = np.minimum(*counts)
    weights = []
    for mask, count in zip(masks, counts, strict=True):
        keys = strata[mask]
        slot_weights = common[keys] / count[keys]
        weights.append(np.bincount(exact[mask], weights=slot_weights, minlength=n))
    return np.array(weights)


def original_proposals(graph, trace, stats, sources):
    # In this build every forward proposal was accepted. An incoming arrow
    # from a later insertion is a forward arrow, either still present or logged
    # as evicted. Verify this identity for every target before using source rows.
    check(np.array_equal(stats["forward"], stats["adopted_f"]), "Forward pruning occurred")
    born = stats["born"]
    neighbors, starts, width = writable_graph(faiss, graph)
    n = len(born)
    lookup = np.full(n, -1, dtype=int)
    lookup[sources] = np.arange(len(sources))
    totals = np.zeros(n, dtype=np.int64)
    pairs = []

    def collect(src, dst):
        forward = born[src] > born[dst]
        src, dst = src[forward], dst[forward]
        np.add.at(totals, dst, 1)
        sampled = lookup[src] >= 0
        pairs.append(np.column_stack((lookup[src[sampled]], dst[sampled])))

    for i in range(0, n, 8192):
        block = neighbors[starts[i:i+8192, None] + np.arange(width)]
        r, c = np.nonzero(block >= 0)
        collect(i+r, block[r, c])
    evictions = np.memmap(trace/"evictions.bin", dtype=np.int32, mode="r").reshape(-1, 2)
    for block in np.array_split(evictions, 48):
        collect(block[:, 0], block[:, 1])
    check(np.array_equal(totals, stats["forward"]), "Reconstruction disagrees with the build trace")
    pairs = np.concatenate(pairs)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    ids, starts, lengths = np.unique(pairs[:, 0], return_index=True, return_counts=True)
    check(lengths.max() <= 40 and not (np.diff(pairs, axis=0) == 0).all(axis=1).any(), "Repeated proposal")
    result = np.full((len(sources), 40), -1, dtype=np.int32)
    for row, start, length in zip(ids, starts, lengths, strict=True):
        result[row, :length] = pairs[start:start+length, 1]
    return result


def exhaustive(items, born, sources, arm, norms):
    keep_bias = arm in ("exact", "fixed_length")
    width = 65 if keep_bias else 64
    order = np.argsort(born, kind="stable")
    corpus = np.ascontiguousarray(items[order, :width])
    if arm in ("fixed_length", "fixed_length_no_bias"):
        # Scale only the target's latent vector. The source, direction and
        # (if included) bias product keep their original values.
        corpus[:, :64] *= (norms.mean() / norms[order])[:, None]
    index = faiss.IndexFlatIP(width)
    result = np.full((len(sources), 40), -1, dtype=np.int32)
    sorted_birth = born[order]
    for tick in np.unique(born[sources]):
        end = int(np.searchsorted(sorted_birth, tick))
        if not end:
            continue
        index.add(corpus[index.ntotal:end])
        rows = np.flatnonzero(born[sources] == tick)
        k = min(40, end)
        _, local = index.search(np.ascontiguousarray(items[sources[rows], :width]), k)
        check(np.all((local >= 0) & (local < end)), "Invalid exhaustive candidate")
        result[rows, :k] = order[local]
    return result


def measure(work, logs, category, seed, sample):
    folder = work/category
    case = folder/str(seed)
    trace = logs/category/str(seed)
    meta = json.loads((trace/"build.json").read_text())
    split = json.loads((folder/"split.json").read_text())
    ev = json.loads((case/"evaluation.json").read_text())
    graphfile = case/"hnsw.faiss"
    check(meta["matching_archived_adjacency"] and sha256(graphfile) == meta["archive_sha256"] == ev["index_sha256"]
          and sha256(case/"rankings.npz") == ev["rankings_sha256"]
          and sha256(case/"adam/items.f32") == meta["item_hash"] == ev["model_sha256"]["items.f32"]
          and sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Input mismatch")
    graph = faiss.read_index(str(graphfile))
    check(graph.metric_type == faiss.METRIC_INNER_PRODUCT and graph.hnsw.efConstruction == 40,
          "Unexpected build score or candidate width")
    n = graph.ntotal
    items = np.memmap(case/"adam/items.f32", dtype=np.float32, mode="r").reshape(n, 65)
    stats = np.memmap(trace/"stages.bin", dtype=STATS, mode="r")
    degree = np.bincount(np.memmap(folder/"items.i32", np.int32, "r"), minlength=n)
    with np.load(case/"rankings.npz") as f:
        exact = f["exact"][split["validation"]["users"]:]
    born = stats["born"].copy()
    check(len(born) == n and born.min() == 1 and born.max() == n, "Invalid timeline")
    weights = matched_weights(exact, degree, born)
    rng = np.random.default_rng([20261207, CATEGORIES.index(category), seed, 40])
    sources = np.sort(rng.choice(n, size=sample, replace=False))
    actual = original_proposals(graph, trace, stats, sources)
    del graph
    norms = np.linalg.norm(items[:, :64], axis=1)
    check(np.all(norms > 0), "Zero latent length in model")
    sorted_ticks = np.sort(born[sources])
    opportunities = sample - np.searchsorted(sorted_ticks, born, side="right")
    denominators = weights @ opportunities
    check(np.allclose(denominators[0], denominators[1]) and denominators.min() > 0, "Unmatched exposure")
    weights = np.pad(weights, ((0, 0), (0, 1)))  # zero weight for padded -1
    rows = []
    for arm in ARMS:
        candidates = actual if arm == "build" else exhaustive(items, born, sources, arm, norms)
        check(np.all((candidates < 0) | (born[candidates] < born[sources, None])), "Future candidate")
        found = ((candidates[:, :, None] == actual[:, None, :]) & (candidates[:, :, None] >= 0)).any(axis=2)
        for i, group in enumerate(("1-5", "6+")):
            slot_weight = weights[i, candidates]
            rows.append(dict(category=category, seed=seed, sampled_sources=sample, arm=arm, reviewers=group,
                             offers_per_10000=10000*slot_weight.sum()/denominators[i],
                             also_in_build_fraction=slot_weight[found].sum()/slot_weight.sum(),
                             mean_latent_length=np.average(norms, weights=weights[i, :-1]),
                             mean_bias=np.average(items[:, -1], weights=weights[i, :-1])))
        print(category, seed, arm, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--sample", type=int, default=4096)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--logs", type=Path, default=Path("runs/construction"))
    parser.add_argument("--out", type=Path, default=Path("runs/proposal_scores"))
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary:
        rows = []
        for category in CATEGORIES:
            for seed in SEEDS:
                with (args.out/f"{category}_{seed}.csv").open() as f:
                    case = list(csv.DictReader(f))
                check(len(case) == 2*len(ARMS) and all(int(r["sampled_sources"]) == args.sample
                      and r["category"] == category and int(r["seed"]) == seed for r in case), "Incomplete case")
                rows.extend(case)
        for arm in ARMS:
            for group in ("1-5", "6+"):
                sub = [r for r in rows if r["category"] in CATEGORIES and r["arm"] == arm
                       and r["reviewers"] == group]
                check(len(sub) == len(CATEGORIES)*len(SEEDS), "Incomplete arm")
                means = {k: np.mean([float(r[k]) for r in sub]) for k in
                         ("offers_per_10000", "also_in_build_fraction", "mean_latent_length", "mean_bias")}
                rows.append(dict(category="All (equal graph means)", seed="", sampled_sources=args.sample*len(sub),
                                 arm=arm, reviewers=group, **means))
        csv_write(args.summary, rows)
    elif args.category and args.seed:
        faiss.omp_set_num_threads(1)
        args.out.mkdir(parents=True, exist_ok=True)
        csv_write(args.out/f"{args.category}_{args.seed}.csv",
                  measure(args.work, args.logs, args.category, args.seed, args.sample))
    else:
        parser.error("Specify a category and seed, or --summary")
