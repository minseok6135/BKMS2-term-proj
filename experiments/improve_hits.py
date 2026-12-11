"""Compare popularity, BPR plus popularity, and item co-review on future-review hits@10.

Select one shared BPR weight using validation hits across categories and seeds.
The fixed co-review score sums item-item cosine similarities from training
interactions, with 10 added to each item frequency to shrink sparse pairs.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from exact import exact_lists
from search import CATEGORIES, SEEDS, K, NVALID, check, csv_write, get_inputs, quality, sha256, top_for_user, valid

WEIGHTS = (0.0, 0.125, 0.5, 1.0, 2.0)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counts(folder, split):
    check(sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Changed training events")
    events = np.memmap(folder/"items.i32", np.int32, "r")
    degree = np.bincount(events, minlength=split["train_items"])
    check(len(degree) == split["train_items"] and degree.min() > 0, "Unexpected catalog")
    return events, degree


def popular_lists(degree, seen):
    order = np.lexsort((np.arange(len(degree)), -degree))
    top = []
    for history in seen:
        head = order[:K+len(history)]
        top.append(head[~np.isin(head, history)][:K])
    return np.array(top, dtype=np.int32)


def metrics(top, truth, degree):
    valid(top, len(degree))
    result = quality(top, truth)
    rare_hits = 0
    for pred, future in zip(top, truth, strict=True):
        hits = pred[np.isin(pred, future)]
        rare_hits += int((degree[hits] <= 5).sum())
    return dict(users=len(top), hits=result["hits"], targets=result["targets"],
                recall10=result["recall10_macro_all"], rare_hits=rare_hits,
                rare_slots=int((degree[top] <= 5).sum()))


def blend(args):
    split, ev, items, queries, seen, truth, bpr = get_inputs(args.work, args.category, args.seed)
    _, degree = counts(args.work/args.category, split)
    if args.stage == "validation":
        part = slice(0, NVALID)
        weights = WEIGHTS
    else:
        part = slice(NVALID, None)
        weights = (float(read_csv(args.out/"selected.csv")[0]["weight"]),)
    q, histories, future = queries[part], seen[part], truth[part]
    log_pop = np.log1p(degree).astype(np.float32)
    rows = []
    for weight in weights:
        if weight == 0:
            top = popular_lists(degree, histories)
        else:
            # q = [user vector, 1]; the full-catalog score is log(1+count) + weight*BPR.
            vectors = weight*items
            vectors[:, -1] += log_pop
            top = exact_lists(vectors, q, histories, K+split["max_train_history"])
        rows.append(dict(category=args.category, seed=args.seed, method="blend", weight=weight,
                         **metrics(top, future, degree)))
    rows.append(dict(category=args.category, seed=args.seed, method="exact_bpr", weight="",
                     **metrics(bpr[part], future, degree)))
    if args.stage == "test":
        archive = args.work/args.category/str(args.seed)/"hnsw.faiss"
        check(sha256(archive) == ev["index_sha256"], "Changed HNSW graph")
        graph = faiss.read_index(str(archive))
        graph.hnsw.efSearch = 160
        top = np.stack([top_for_user(graph, x[None,:], past) for x,past in zip(q,histories,strict=True)])
        rows.append(dict(category=args.category, seed=args.seed, method="hnsw_bpr", weight="",
                         **metrics(top, future, degree)))
    csv_write(args.out/f"{args.stage}_{args.category}_{args.seed}.csv", rows)
    print(args.stage, args.category, args.seed, [r["hits"] for r in rows], flush=True)


def select_weight(out):
    cases = []
    for cat in CATEGORIES:
        for seed in SEEDS:
            rows = read_csv(out/f"validation_{cat}_{seed}.csv")
            check([float(r["weight"]) for r in rows if r["method"]=="blend"] == list(WEIGHTS), "Incomplete grid")
            cases.extend(rows)
    totals = {w: sum(int(r["hits"]) for r in cases if r["method"]=="blend" and float(r["weight"])==w)
              for w in WEIGHTS}
    winner = max(WEIGHTS, key=lambda w: totals[w])  # increasing grid breaks ties toward popularity
    csv_write(out/"selected.csv", [dict(weight=winner, validation_hits_summed=totals[winner])])
    print("Validation totals:", totals, "selected", winner)


def co_review(args):
    folder = args.work/args.category
    split = json.loads((folder/"split.json").read_text())
    events, degree = counts(folder, split)
    for name in ("cohort.npz", "offsets.i32", "users.i32"):
        check(sha256(folder/name) == split["split_sha256"][name], f"Changed input: {name}")
    with np.load(folder/"cohort.npz") as cohort:
        seen = np.split(cohort["seen_items"], cohort["seen_offsets"][1:-1])
        truth = np.split(cohort["targets"], cohort["future_offsets"][1:-1])
        user_ids = cohort["users"]
    offsets = np.memmap(folder/"offsets.i32", np.int32, "r")
    reviewers = np.memmap(folder/"users.i32", np.int32, "r")
    check(len(reviewers) == len(events) == offsets[-1] and len(offsets) == split["train_users"]+1,
          "Invalid training matrix")
    check(all(np.array_equal(h,events[offsets[u]:offsets[u+1]]) for u,h in zip(user_ids,seen,strict=True)),
          "Cohort and training histories differ")
    by_item = reviewers[np.argsort(events, kind="stable")]
    item_offsets = np.r_[0, np.cumsum(degree)]
    scale = 1/np.sqrt(10+degree)

    @lru_cache(maxsize=10000)
    def neighbors(item):
        shared_users = by_item[item_offsets[item]:item_offsets[item+1]]
        starts = offsets[shared_users]
        lengths = offsets[shared_users+1]-starts
        ends = np.cumsum(lengths)
        positions = np.arange(ends[-1]) + np.repeat(starts-(ends-lengths), lengths)
        ids, together = np.unique(events[positions], return_counts=True)
        return ids, together*scale[item]*scale[ids]

    fallback = popular_lists(degree, seen)
    scores = np.zeros(len(degree))
    top = np.empty_like(fallback)
    for row, history in enumerate(seen):
        parts = []
        for item in history:
            ids, similarity = neighbors(int(item))
            scores[ids] += similarity
            parts.append(ids)
        touched = np.unique(np.concatenate(parts))
        ids = touched[~np.isin(touched,history)]
        ranking = ids[np.lexsort((ids, -degree[ids], -scores[ids]))[:K]]
        if len(ranking) < K:
            fill = fallback[row][~np.isin(fallback[row], ranking)]
            ranking = np.r_[ranking, fill[:K-len(ranking)]]
        top[row] = ranking
        scores[touched] = 0
    neighbors.cache_clear()
    result = []
    for part, sample in (("validation",slice(0,NVALID)), ("test",slice(NVALID,None))):
        for name, pred in (("popularity",fallback[sample]), ("co_review",top[sample])):
            check(all(not np.isin(r,h).any() for r,h in zip(pred,seen[sample],strict=True)), "Seen recommendation")
            result.append(dict(category=args.category, sample=part, method=name, **metrics(pred,truth[sample],degree)))
    csv_write(args.out/f"coreview_{args.category}.csv", result)
    print(args.category, [(r["sample"], r["method"], r["hits"]) for r in result], flush=True)


def summarize(out, dest):
    result = []
    weight = float(read_csv(out/"selected.csv")[0]["weight"])
    for cat in CATEGORIES:
        deterministic = [r for r in read_csv(out/f"coreview_{cat}.csv") if r["sample"]=="test"]
        fitted = []
        for seed in SEEDS:
            rows = read_csv(out/f"test_{cat}_{seed}.csv")
            check(len(rows)==3 and float(rows[0]["weight"])==weight and all(r["category"]==cat and
                  int(r["seed"])==seed for r in rows), "Test model differs from validation choice")
            fitted.extend(rows)
        for method in ("exact_bpr","hnsw_bpr","popularity","blend","co_review"):
            sub = [r for r in deterministic+fitted if r["method"]==method]
            check(len(sub)==(1 if method in ("popularity","co_review") else len(SEEDS)), "Incomplete method")
            result.append(dict(category=cat, method=method, distinct_runs=len(sub),
                               bpr_weight=weight if method=="blend" else "",
                               hits_per_run=np.mean([int(r["hits"]) for r in sub]),
                               recall10=np.mean([float(r["recall10"]) for r in sub]),
                               rare_hits_per_run=np.mean([int(r["rare_hits"]) for r in sub]),
                               rare_slots_per_run=np.mean([int(r["rare_slots"]) for r in sub])))
    for method in ("exact_bpr","hnsw_bpr","popularity","blend","co_review"):
        sub = [r for r in result if r["category"] in CATEGORIES and r["method"]==method]
        result.append(dict(category="All (four categories)", method=method, distinct_runs=sub[0]["distinct_runs"],
                           bpr_weight=sub[0]["bpr_weight"], hits_per_run=sum(r["hits_per_run"] for r in sub),
                           recall10=np.mean([r["recall10"] for r in sub]),
                           rare_hits_per_run=sum(r["rare_hits_per_run"] for r in sub),
                           rare_slots_per_run=sum(r["rare_slots_per_run"] for r in sub)))
    csv_write(dest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation","select","test","coreview","summary"))
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--out", type=Path, default=Path("runs/improve_hits"))
    parser.add_argument("--summary", type=Path, default=Path("data/future_hit_improvement.csv"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(1)
    if args.stage=="select":
        select_weight(args.out)
    elif args.stage=="summary":
        summarize(args.out,args.summary)
    elif args.stage=="coreview" and args.category:
        co_review(args)
    elif args.category and args.seed and args.stage in ("test","validation"):
        blend(args)
    else:
        parser.error("Specify a category for coreview, or a category and seed for validation/test")
