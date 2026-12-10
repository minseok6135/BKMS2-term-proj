"""Summarize the paired graph experiment, pooling seeds within each category."""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np

from search import CATEGORIES, K, NTEST, SEEDS, check, csv_write

ARMS = ("original_graph", "hybrid_graph")


def overlap(exact, result):
    return (exact[:, :, None] == result[:, None, :]).any(axis=2)


def describe(category, seed, counts):
    rows = []
    for group, values in zip(("rare", "common", "all"), counts, strict=True):
        slots, original, hybrid = values.T
        denominator = slots.sum()
        change = (hybrid.sum() - original.sum()) / denominator
        # Linearized paired ratio difference; each user keeps all their seed results.
        residual = (hybrid - original) - change * slots
        se = residual.std(ddof=1) * np.sqrt(len(slots)) / denominator
        margin = NormalDist().inv_cdf(.975) * se
        rows.append(dict(category=category, seed=seed, group=group, exact_slots=int(denominator),
                         original_recovered=int(original.sum()), hybrid_recovered=int(hybrid.sum()),
                         original_pct=100*original.sum()/denominator,
                         hybrid_pct=100*hybrid.sum()/denominator, change_pp=100*change,
                         low95_pp=100*(change-margin), high95_pp=100*(change+margin)))
    return rows


def summarize(root, out):
    rows, hits = [], []
    for cat in CATEGORIES:
        per_seed = []
        users = None
        for seed in SEEDS:
            path = root/cat/"runs/fixed_score"/cat/str(seed)/"paired.npz"
            with np.load(path) as data:
                exact, rare = data["exact"], data["exact_rare"]
                check(exact.shape == rare.shape == (NTEST, K), "Unexpected test panel")
                if users is None:
                    users = data["users"]
                    check(len(np.unique(users)) == NTEST, "Repeated test users")
                else:
                    np.testing.assert_array_equal(users, data["users"])
                common = ~rare
                matched = [overlap(exact, data[arm]) for arm in ARMS]
                subgroups = [np.column_stack((mask.sum(1), *((mask & arm).sum(1) for arm in matched)))
                             for mask in (rare, common)]
                counts = np.stack([*subgroups, subgroups[0] + subgroups[1]])
                for arm in ("exact", *ARMS):
                    hits.append(dict(category=cat, seed=seed, arm=arm, test_users=NTEST,
                                     future_hits=int(data[arm+"_hits"].sum()),
                                     rare_hits=int(data[arm+"_rare_hit_counts"].sum())))
                per_seed.append(counts)
                rows.extend(describe(cat, str(seed), counts))
        rows.extend(describe(cat, "pooled", np.sum(per_seed, axis=0)))
    out.mkdir(exist_ok=True, parents=True)
    csv_write(out/"recovery.csv", rows)
    csv_write(out/"future_hits.csv", hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
