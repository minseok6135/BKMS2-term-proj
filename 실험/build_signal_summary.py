"""Summarize the 2x2 graph ablation, with equal category weight for recall."""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np

from fixed_score_summary import overlap
from search import CATEGORIES, K, NTEST, SEEDS, check, csv_write

ARMS = ("neither", "review", "text", "both")
METRICS = ("rare_recovery_pct", "common_recovery_pct", "all_recovery_pct",
           "future_hits", "rare_future_hits")


def summarize(root, out):
    raw, conditions, effects, intervals = [], [], [], []
    cat_results = []
    for cat in CATEGORIES:
        totals, user_panels = [], []
        users = None
        for seed in SEEDS:
            base = root / cat / "runs"
            with (np.load(base / "fixed_score" / cat / str(seed) / "paired.npz") as old,
                  np.load(base / "build_signal_ablation" / cat / str(seed) / "paired.npz") as new):
                exact, rare = old["exact"], old["exact_rare"]
                check(exact.shape == rare.shape == (NTEST, K), "Wrong Exact panel")
                np.testing.assert_array_equal(new["users"], old["users"])
                if users is None:
                    users = new["users"]
                np.testing.assert_array_equal(new["users"], users)
                seed_counts, by_user = [], [rare.sum(axis=1)]
                for name in (*ARMS, "stock"):
                    key = {"both": "hybrid_graph", "stock": "original_graph"}.get(name, name)
                    source = old if name in ("both", "stock") else new
                    found = overlap(exact, source[key])
                    if name in ARMS:
                        by_user.append((found & rare).sum(axis=1))
                    counts = [rare.sum(), (~rare).sum(), (found & rare).sum(),
                              (found & ~rare).sum(), source[key + "_hits"].sum(),
                              source[key + "_rare_hit_counts"].sum()]
                    raw.append(dict(category=cat, seed=seed, arm=name, stock_graph_identical=int(new["stock_equal"]),
                                    rare_slots=counts[0], common_slots=counts[1],
                                    rare_found=counts[2], common_found=counts[3], future_hits=counts[4],
                                    rare_future_hits=counts[5]))
                    seed_counts.append(counts)
                totals.append(seed_counts)
                user_panels.append(by_user)
        slots, off, review, text, both = np.sum(user_panels, axis=0)
        for effect, change in (("review_share", (review-off+both-text)/2),
                               ("text_share", (text-off+both-review)/2),
                               ("interaction", both-review-text+off)):
            rate = change.sum() / slots.sum()
            se = (change - rate*slots).std(ddof=1) * np.sqrt(NTEST) / slots.sum()
            margin = NormalDist().inv_cdf(.975) * se
            intervals.append(dict(category=cat, effect=effect, estimate_pp=100*rate,
                                  low95_pp=100*(rate-margin), high95_pp=100*(rate+margin)))
        rare_n, common_n, rare_y, common_y, hits, rare_hits = np.sum(totals, axis=0).T
        results = np.stack([100 * rare_y / rare_n, 100 * common_y / common_n,
                            100 * (rare_y + common_y) / (rare_n + common_n),
                            hits / len(SEEDS), rare_hits / len(SEEDS)], axis=1)
        cat_results.append(results)
    combined = np.mean(cat_results, axis=0)
    combined[:, 3:] = np.sum(cat_results, axis=0)[:, 3:]
    for cat, results in zip((*CATEGORIES, "combined"), (*cat_results, combined), strict=True):
        for name, values in zip((*ARMS, "stock"), results, strict=True):
            conditions.append(dict(category=cat, arm=name, **dict(zip(METRICS, values, strict=True))))
        off, review, text, both, _ = results
        interaction = both - review - text + off
        review_share = (review - off + both - text) / 2
        text_share = (text - off + both - review) / 2
        np.testing.assert_allclose(review_share + text_share, both - off, atol=1e-10)
        for i, metric in enumerate(METRICS):
            effects.append(dict(category=cat, metric=metric, total=(both-off)[i],
                                review_first=(review-off)[i], text_first=(text-off)[i],
                                review_after_text=(both-text)[i], text_after_review=(both-review)[i],
                                interaction=interaction[i], review_share=review_share[i], text_share=text_share[i]))
    for name, rows in (("counts", raw), ("conditions", conditions), ("effects", effects),
                       ("rare_paired_intervals", intervals)):
        csv_write(out / (name + ".csv"), rows)
        for row in rows:
            if row["category"] == "combined":
                print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
