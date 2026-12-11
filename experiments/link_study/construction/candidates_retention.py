"""PDF p.11, steps 1 and 3. Compare Exact slots at the same insertion batch and rank.

Count new products' forward candidate proposals per 10,000 subsequent insertions
and measure the share of adopted incoming links lost within 50,000 insertions.
Use the same distribution of insertion batches and Exact ranks in both groups.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run import CATEGORIES, SEEDS, STATS, check, csv_write, sha256


def measure(work, logs, category, seed):
    folder = work/category
    case = folder/str(seed)
    trace = logs/category/str(seed)
    meta = json.loads((trace/"build.json").read_text())
    split = json.loads((folder/"split.json").read_text())
    ev = json.loads((case/"evaluation.json").read_text())
    n, horizon = meta["ntotal"], meta["horizon"]
    check(meta["category"] == category and meta["seed"] == seed and horizon == 50000 and
          meta["matching_archived_adjacency"] and n == split["train_items"], "Mismatched build")
    check(sha256(case/"hnsw.faiss") == meta["archive_sha256"] == ev["index_sha256"] and
          sha256(case/"rankings.npz") == ev["rankings_sha256"] and
          sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Input checksum mismatch")
    stats = np.memmap(trace/"stages.bin", dtype=STATS, mode="r")
    evicted = np.memmap(trace/"evictions.bin", dtype=np.int32, mode="r").reshape(-1, 2)
    check(len(stats) == n and len(evicted) == meta["evictions"] and
          np.array_equal(np.bincount(evicted[:, 1], minlength=n), stats["evicted"]),
          "Per-item eviction counts differ from the event log")
    check(np.all(stats["lost_by_horizon"] <= stats["eligible"]) and
          np.all(stats["lost_by_horizon"] <= stats["evicted"]), "Invalid loss counts")
    degree = np.bincount(np.memmap(folder/"items.i32", dtype=np.int32, mode="r"), minlength=n)
    with np.load(case/"rankings.npz") as f:
        exact = f["exact"][split["validation"]["users"]:]
    check(len(degree) == n and degree.min() >= 1 and exact.shape == (8000, 10), "Unexpected cohort")
    opportunities = n - stats["born"][exact]
    # At each tick a whole batch is published. A new item can propose only
    # items present before its batch. Every member of a batch has the same horizon.
    _, batch = np.unique(stats["born"][exact].ravel(), return_inverse=True)
    strata = batch.reshape(exact.shape)*10 + np.arange(10)
    observed = opportunities >= horizon
    masks = [observed & (degree[exact] <= 5), observed & (degree[exact] >= 6)]
    counts = [np.bincount(strata[m], minlength=strata.max()+1) for m in masks]
    common = np.minimum(*counts)
    check(common.sum() > 0, "No shared insertion batch and rank")
    rows = []
    for name, mask, count in zip(("1-5", "6+"), masks, counts, strict=True):
        keys = strata[mask]
        weights = common[keys]/count[keys]
        targets = exact[mask]
        check(np.allclose(np.bincount(keys, weights, minlength=len(common)), common),
              "Rank or insertion times differ between groups")
        available = weights @ opportunities[mask]
        proposals = weights @ stats["forward"][targets]
        eligible = weights @ stats["eligible"][targets]
        lost = weights @ stats["lost_by_horizon"][targets]
        check(available > 0 and eligible > 0, "Empty opportunity or survival denominator")
        rows.append(dict(category=category, seed=seed, reviewers=name,
                         matched_slot_weight=int(common.sum()),
                         forward_offers_per_10000=float(10000*proposals/available),
                         percent_lost_by_50000=float(100*lost/eligible),
                         percent_retained_at_50000=float(100*(1-lost/eligible))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--logs", type=Path, default=Path("runs/construction"))
    parser.add_argument("--output", type=Path, default=Path("data/link_study/construction/candidates_retention.csv"))
    args = parser.parse_args()
    rows = []
    for cat in CATEGORIES:
        for seed in SEEDS:
            rows.extend(measure(args.work, args.logs, cat, seed))
    for name in ("1-5", "6+"):
        group = [r for r in rows if r["category"] in CATEGORIES and r["reviewers"] == name]
        rates = {k: np.mean([r[k] for r in group]) for k in
                 ("forward_offers_per_10000", "percent_lost_by_50000", "percent_retained_at_50000")}
        rows.append(dict(category="All (equal graph means)", seed="", reviewers=name,
                         matched_slot_weight=sum(r["matched_slot_weight"] for r in group), **rates))
    csv_write(args.output, rows)
