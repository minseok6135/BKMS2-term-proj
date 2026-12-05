"""Measure unseen-only popularity search with the frozen four-category test cohorts."""
import argparse
import csv
from pathlib import Path
import socket
import time

import numpy as np


CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")


def recommend(order, seen):
    prefix = order[:len(seen)+10]
    return prefix[~np.isin(prefix, seen)][:10]


def benchmark(work, ranks, category):
    split = work / category
    train = np.memmap(split/"items.i32", mode="r", dtype=np.int32)
    degree = np.bincount(train)
    order = np.lexsort((np.arange(len(degree)), -degree)).astype(np.int32)
    with np.load(split/"cohort.npz") as data:
        seen = np.split(data["seen_items"], data["seen_offsets"][1:-1])
    with np.load(ranks/category/"42/ranks.npz") as data:
        reference = data["popularity_top10"]
    nvalid, ntest = 2000, 8000
    if len(seen) != nvalid+ntest or reference.shape != (ntest,10):
        raise ValueError("Unexpected test cohort")
    rng = np.random.default_rng(20261203)
    for i in rng.choice(nvalid, size=200, replace=False):
        recommend(order, seen[i])
    times = np.empty((3,ntest), dtype=np.int64)
    for rep in range(3):
        for u in rng.permutation(ntest):
            history = seen[nvalid+u]
            start = time.perf_counter_ns()
            result = recommend(order, history)
            times[rep,u] = time.perf_counter_ns() - start
            if not np.array_equal(result, reference[u]):
                raise ValueError(f"Popularity mismatch for {category}, trial {rep}")
    p50, p95 = np.percentile(times, [50,95])/1e6
    return dict(category=category, method="popularity", test_users=ntest, warmup_users=200,
                timed_passes=len(times), p50_ms=p50, p95_ms=p95, host=socket.gethostname(),
                batch_size=1, time_scope="precomputed training popularity; remove seen and select ten",
                all_rankings_match_reference=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--ranks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows=[benchmark(args.work, args.ranks, c) for c in CATEGORIES]
    tmp=args.out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.out)
