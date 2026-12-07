"""Cross HNSW construction bias with recommendation-score bias on held-out users.

Exact top ten is recomputed when the recommendation score changes. Score each
returned list under both formulas to allow same-scale and same-item comparisons.
"""
import argparse
import csv
from pathlib import Path

import faiss
import numpy as np

from build_bias import build_without_bias
from exact import exact_lists
from run import CATEGORIES, SEEDS, check, csv_write, get_inputs, library, sha256
from search import NVALID, quality, top_for_user, valid


def scores(items, queries, rows, ids):
    # The BPR bias is additive for user-item scores. Keep identical row/item pairs.
    dot = np.einsum("ij,ij->i", queries[rows, :-1], items[ids, :-1])
    return float(np.mean(dot + items[ids, -1], dtype=np.float64)), float(np.mean(dot, dtype=np.float64))


def measure(args):
    split, ev, items, queries, seen, truth, full_exact = get_inputs(args.work, args.category, args.seed)
    folder = args.work/args.category
    saved = folder/str(args.seed)/"hnsw.faiss"
    check(sha256(saved) == ev["index_sha256"] and
          sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Changed inputs")
    queries, seen, truth = queries[NVALID:], seen[NVALID:], truth[NVALID:]
    no_bias_queries = queries.copy()
    no_bias_queries[:, -1] = 0
    degree = np.bincount(np.memmap(folder/"items.i32", np.int32, "r"), minlength=len(items))
    users = np.arange(len(queries))
    truth_rows = np.repeat(users, [len(t) for t in truth])
    truth_ids = np.concatenate(truth)
    warm = truth_ids >= 0
    truth_full, truth_dot = scores(items, queries, truth_rows[warm], truth_ids[warm])
    exact = {"on": full_exact[NVALID:],
             "off": exact_lists(items, no_bias_queries, seen, split["max_train_history"]+10)}
    print(args.category, args.seed, "two Exact references ready", flush=True)
    rows = []
    for build in ("exact", "on", "off"):
        if build == "on":
            graph = faiss.read_index(str(saved))
        elif build == "off":
            graph, _ = build_without_bias(items, library(args.trace/"trace.so"))
        if build != "exact":
            graph.hnsw.efSearch = 160
        for bias, q in (("on", queries), ("off", no_bias_queries)):
            ref = exact[bias]
            top = ref if build == "exact" else np.stack([
                top_for_user(graph, qu[None, :], past) for qu, past in zip(q, seen, strict=True)])
            valid(top, len(items))
            score_full, score_dot = scores(items, queries, np.repeat(users, top.shape[1]), top.ravel())
            rare = degree[ref] <= 5
            found = (ref[:, :, None] == top[:, None, :]).any(axis=2)
            metrics = quality(top, truth)
            rows.append(dict(category=args.category, seed=args.seed, build_bias=build, recommendation_bias=bias,
                             future_hits=metrics["hits"], total_future=metrics["targets"], warm_future=metrics["warm_targets"],
                             recall10_all=metrics["recall10_macro_all"], precision10=metrics["precision10"],
                             rare_exact_slots=int(rare.sum()), other_exact_slots=int((~rare).sum()),
                             rare_recovered=int(found[rare].sum()), other_recovered=int(found[~rare].sum()),
                             returned_rare_slots=int((degree[top] <= 5).sum()),
                             top10_mean_score=score_full if bias=="on" else score_dot,
                             top10_mean_full_score=score_full, top10_mean_dot_score=score_dot,
                             future_warm_mean_full_score=truth_full, future_warm_mean_dot_score=truth_dot))
            print(args.category, args.seed, build, bias, metrics["hits"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_write(args.out/f"{args.category}_{args.seed}.csv", rows)


def summarize(out, dest):
    summary = []
    for cat in CATEGORIES:
        cases = []
        for seed in SEEDS:
            with (out/f"{cat}_{seed}.csv").open() as f:
                case = list(csv.DictReader(f))
            check(len(case) == 6 and all(r["category"] == cat and int(r["seed"]) == seed for r in case),
                  "Incomplete case")
            cases.extend(case)
        for build in ("exact","on","off"):
            for bias in ("on","off"):
                sub = [r for r in cases if (r["build_bias"],r["recommendation_bias"]) == (build,bias)]
                check(len(sub) == len(SEEDS), "Incomplete arm")
                def total(key):
                    return sum(int(r[key]) for r in sub)
                def avg(key):
                    return np.mean([float(r[key]) for r in sub])
                cols = ("recall10_all","precision10","top10_mean_score","top10_mean_full_score","top10_mean_dot_score",
                        "future_warm_mean_full_score","future_warm_mean_dot_score")
                slots = total("rare_exact_slots")+total("other_exact_slots")
                summary.append(dict(category=cat, build_bias=build, recommendation_bias=bias,
                                    future_hits=total("future_hits"), total_future=total("total_future"),
                                    warm_future=total("warm_future"), **{k:avg(k) for k in cols},
                                    rare_recovery=total("rare_recovered")/total("rare_exact_slots"),
                                    other_recovery=total("other_recovered")/total("other_exact_slots"),
                                    overall_recovery=(total("rare_recovered")+total("other_recovered"))/slots,
                                    returned_rare_share=total("returned_rare_slots")/slots))
    for build in ("exact","on","off"):
        for bias in ("on","off"):
            sub = [r for r in summary if r["category"] in CATEGORIES and
                   (r["build_bias"],r["recommendation_bias"]) == (build,bias)]
            counts = ("future_hits","total_future","warm_future")
            rates = {k:np.mean([r[k] for r in sub]) for k in sub[0]
                     if k not in ("category","build_bias","recommendation_bias",*counts)}
            summary.append(dict(category="All (equal category means; counts summed)", build_bias=build,
                                recommendation_bias=bias, **{k:sum(r[k] for r in sub) for k in counts}, **rates))
    csv_write(dest, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    p.add_argument("--trace", type=Path, default=Path("runs/construction"))
    p.add_argument("--out", type=Path, default=Path("runs/recommendation_bias"))
    p.add_argument("--category", choices=CATEGORIES)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    if args.summary:
        summarize(args.out, args.summary)
    elif args.category and args.seed:
        check(faiss.__version__ == "1.15.1", "Unexpected Faiss version")
        faiss.omp_set_num_threads(1)
        measure(args)
    else:
        p.error("Specify --category and --seed, or --summary")
