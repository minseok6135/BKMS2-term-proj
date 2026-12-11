"""Add random incoming level-0 links to rare Exact items in frozen HNSW graphs.

The diagnostic uses test Exact rankings to name targets and set the mean degree.
The validation arm sets both from a separate cohort before running test queries.
Neither arm uses test user vectors, HNSW hits, or future reviews to choose links.
"""
import argparse
import csv
from pathlib import Path
import sys

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import CATEGORIES, SEEDS, NVALID, check, csv_write, get_inputs, sha256, top_for_user, valid
from intervention import incoming_sources, writable_graph


def graph_degrees(neighbors, starts, width):
    incoming = np.zeros(len(starts), dtype=np.int64)
    outgoing = np.empty(len(starts), dtype=np.int32)
    cols = np.arange(width)
    for i in range(0, len(starts), 8192):
        block = neighbors[starts[i:i+8192, None] + cols]
        check(not np.any((block[:, :-1] < 0) & (block[:, 1:] >= 0)), "Gap in adjacency list")
        live = block >= 0
        np.add.at(incoming, block[live], 1)
        outgoing[i:i+len(block)] = live.sum(axis=1)
    return incoming, outgoing


def target_plan(ranking, rare_item, incoming):
    ids, weights = np.unique(ranking[rare_item[ranking]], return_counts=True)
    old = incoming[ids]
    reference = incoming[ranking[~rare_item[ranking]]].mean()
    # Raise the lowest degrees first. Keep existing edges, including those of hubs.
    low, high = 0, int(np.ceil(reference))
    while low < high:
        middle = (low + high) // 2
        if np.average(np.maximum(old, middle), weights=weights) < reference:
            low = middle + 1
        else:
            high = middle
    floor = min((max(0, low-1), low),
                key=lambda k: abs(np.average(np.maximum(old, k), weights=weights) - reference))
    additions = np.maximum(floor-old, 0)
    check(abs(np.average(old+additions, weights=weights) - reference) <= 0.51,
          "Could not match the calibration group means")
    return ids, additions, floor


def add_links(neighbors, starts, width, outgoing, targets, additions, existing, rng):
    stamp = np.full(len(starts), -1, dtype=np.int32)
    allocated = np.zeros(len(starts), dtype=np.int32)
    check(additions.sum() <= (width-outgoing).sum(), "Insufficient empty slots")
    for i in rng.permutation(len(targets)):
        target, remaining = int(targets[i]), int(additions[i])
        stamp[target] = target
        if target in existing:
            stamp[existing[target][:, 0]] = target
        while remaining:
            drawn = np.unique(rng.integers(len(starts), size=2*remaining+64))
            eligible = drawn[(stamp[drawn] != target) & (outgoing[drawn]+allocated[drawn] < width)]
            if not len(eligible):
                continue
            sources = rng.choice(eligible, min(len(eligible), remaining), replace=False)
            positions = starts[sources] + outgoing[sources] + allocated[sources]
            check(np.all(neighbors[positions] == -1), "Existing edge would be overwritten")
            neighbors[positions] = target
            stamp[sources] = target
            allocated[sources] += 1
            remaining -= len(sources)
    return allocated


def evaluate(graph, queries, seen, truth, exact, rare, incoming):
    top = np.stack([top_for_user(graph, q[None, :], past) for q, past in zip(queries, seen, strict=True)])
    valid(top, graph.ntotal)
    hits = (exact[:, :, None] == top[:, None, :]).any(axis=2)
    future = sum(int((t[:, None] == row).any(axis=1).sum()) for t, row in zip(truth, top, strict=True))
    metrics = dict(test_users=len(top), future_hits=future)
    for name, mask in (("rare", rare), ("other", ~rare)):
        metrics.update({name+"_slots": int(mask.sum()), name+"_recovered": int(hits[mask].sum()),
                        name+"_incoming_sum": int(incoming[exact[mask]].sum())})
    return metrics


def run(work, out, category, seed):
    split, ev, items, queries, seen, truth, exact = get_inputs(work, category, seed)
    folder = work/category
    archive = folder/str(seed)/"hnsw.faiss"
    check(sha256(archive) == ev["index_sha256"] and
          sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Input checksum mismatch")
    reviews = np.bincount(np.memmap(folder/"items.i32", np.int32, "r"), minlength=len(items))
    check(reviews.min() > 0 and len(reviews) == len(items), "Invalid reviewer counts")
    rare_item = reviews <= 5
    test = exact[NVALID:]
    rare = rare_item[test]
    rows = []
    for arm, training in (("baseline", None), ("validation", exact[:NVALID]), ("test_diagnostic", test)):
        graph = faiss.read_index(str(archive))
        graph.hnsw.efSearch = 160
        neighbors, starts, width = writable_graph(faiss, graph)
        if training is None:
            original, outgoing = graph_degrees(neighbors, starts, width)
            degree = original
            targets = np.array([], dtype=np.int64)
            added, floor = 0, 0
        else:
            targets, counts, floor = target_plan(training, rare_item, original)
            sources = incoming_sources(neighbors, starts, width, targets[counts > 0])
            rng = np.random.default_rng([20261207, CATEGORIES.index(category), seed])
            allocated = add_links(neighbors, starts, width, outgoing, targets, counts, sources, rng)
            degree, final_out = graph_degrees(neighbors, starts, width)
            expected = original.copy()
            expected[targets] += counts
            check(np.array_equal(degree, expected) and np.array_equal(final_out, outgoing+allocated),
                  "Edited adjacency differs from the intended degree changes")
            added = int(counts.sum())
        metrics = evaluate(graph, queries[NVALID:], seen[NVALID:], truth[NVALID:], test, rare, degree)
        rows.append(dict(category=category, seed=seed, arm=arm, target_items=len(targets),
                         rare_test_slots_targeted=int(np.isin(test[rare], targets).sum()),
                         floor=floor, added_edges=added, **metrics))
        print(category, seed, arm, added, metrics["rare_recovered"], flush=True)
        del graph, neighbors
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out/f"{category}_{seed}.csv", rows)


def summarize(out, dest):
    rows = []
    for cat in CATEGORIES:
        runs = []
        for seed in SEEDS:
            with (out/f"{cat}_{seed}.csv").open() as f:
                runs.extend(csv.DictReader(f))
        for arm in ("baseline", "validation", "test_diagnostic"):
            subset = [r for r in runs if r["arm"] == arm]
            check([int(r["seed"]) for r in subset] == list(SEEDS), "Incomplete seed panel")
            def total(key):
                return sum(int(r[key]) for r in subset)
            rows.append(dict(category=cat, arm=arm,
                             rare_recovery=total("rare_recovered")/total("rare_slots"),
                             other_recovery=total("other_recovered")/total("other_slots"),
                             rare_mean_incoming=total("rare_incoming_sum")/total("rare_slots"),
                             other_mean_incoming=total("other_incoming_sum")/total("other_slots"),
                             rare_test_slot_coverage=total("rare_test_slots_targeted")/total("rare_slots"),
                             mean_edges_added=total("added_edges")/len(subset), future_hits=total("future_hits")))
    for arm in ("baseline", "validation", "test_diagnostic"):
        sub = [r for r in rows if r["category"] in CATEGORIES and r["arm"] == arm]
        mean = {k: np.mean([r[k] for r in sub]) for k in sub[0] if k not in ("category", "arm", "future_hits")}
        rows.append(dict(category="All (equal category means; hits summed)", arm=arm,
                         **mean, future_hits=sum(r["future_hits"] for r in sub)))
    csv_write(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--out", type=Path, default=Path("runs/equalize_incoming"))
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary:
        summarize(args.out, args.summary)
    elif args.category and args.seed:
        check(faiss.__version__ == "1.15.1", "Use the archived Faiss version")
        faiss.omp_set_num_threads(1)
        run(args.work, args.out, args.category, args.seed)
    else:
        parser.error("Specify --category and --seed, or --summary")
