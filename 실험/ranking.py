"""Audit the original test cohort's future targets under Exact BPR, filtered ef160 HNSW, and training popularity.

Example: python ranking.py --split WORK/Toys_and_Games --seed 42 --output OUT/Toys_and_Games/42
Run with --ranks-only before the HNSW lists arrive, then repeat with --ann PATH/legacy.npz.
"""

import argparse
import csv
import gzip
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def atomic_path(path):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def parts(data, offsets):
    if offsets[0] != 0 or offsets[-1] != len(data) or np.any(np.diff(offsets) <= 0):
        raise ValueError("Invalid nonempty ragged array")
    return np.split(data, offsets[1:-1])


def cohort(split, audit):
    if audit.get("history_policy") != "all":
        raise ValueError("Expected the original all-history split")
    nval = audit["validation"]["users"]
    ntest = audit["test"]["users"]
    with np.load(split / "cohort.npz") as c:
        users = c["users"]
        histories = parts(c["seen_items"], c["seen_offsets"])
        targets = parts(c["targets"], c["future_offsets"])
    if (len(users) != nval + ntest or len(np.unique(users)) != len(users)
            or len(histories) != len(users) or len(targets) != len(users)
            or np.any((users < 0) | (users >= audit["train_users"]))):
        raise ValueError("Invalid original cohort membership")
    catalog = audit["train_items"]
    for seen, truth in zip(histories[nval:], targets[nval:]):
        if (len(np.unique(truth)) != len(truth) or len(np.unique(seen)) != len(seen)
                or np.any(truth >= catalog) or np.any((seen < 0) | (seen >= catalog))
                or np.intersect1d(seen, truth).size or catalog - len(seen) < 10):
            raise ValueError("Invalid seen items or future targets")
    return users[nval:], histories[nval:], targets[nval:]


def signature(paths):
    return [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def rank_cache(split, case, output, seed, audit, users, histories, truths, block):
    """Count exact ranks by streaming matrix products. Ties favor ascending catalog IDs."""
    model = case / "adam"
    paths = [split / x for x in ("split.json", "cohort.npz", "items.i32")]
    paths += [model / "items.f32", model / "users.f32"]
    ident = json.dumps([2, seed, signature(paths)])
    cache = output / "ranks.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["signature"]) == ident:
                return {k: saved[k] for k in saved.files if k != "signature"}
    training = np.memmap(split / "items.i32", mode="r", dtype=np.int32)
    degree = np.bincount(training, minlength=audit["train_items"])
    catalog = len(degree)
    if catalog != audit["train_items"] or np.any(degree == 0):
        raise ValueError("Training degrees do not cover the audited catalog")
    ids = np.arange(catalog, dtype=np.int32)
    popular = np.lexsort((ids, -degree)).astype(np.int32)
    pop_position = np.empty_like(ids)
    pop_position[popular] = ids
    items = np.memmap(model / "items.f32", mode="r", dtype=np.float32).reshape(-1, 65)
    user_vectors = np.memmap(model / "users.f32", mode="r", dtype=np.float32).reshape(-1, 64)
    if (len(items), len(user_vectors)) != (catalog, audit["train_users"]):
        raise ValueError("Model sizes differ from audited split")
    q = np.empty((len(users), 65), dtype=np.float32)
    q[:, :-1] = user_vectors[users]
    q[:, -1] = 1
    target = np.concatenate(truths)
    boundaries = np.r_[0, np.cumsum([len(t) for t in truths])]
    warm = target >= 0
    ranks = np.zeros(len(target), dtype=np.int32)
    pop_ranks = np.zeros_like(ranks)
    scores = np.full(len(target), np.nan, dtype=np.float32)
    counts = np.zeros_like(ranks)
    counts[warm] = degree[target[warm]]
    pop_lists = np.empty((len(users), 10), dtype=np.int32)
    for i, seen in enumerate(histories):
        head = popular[:len(seen) + 10]
        pop_lists[i] = head[~np.isin(head, seen)][:10]
    observed = [i for i, t in enumerate(truths) if np.any(t >= 0)]
    for first in range(0, len(observed), block):
        rows = observed[first:first + block]
        batch = q[rows] @ items.T
        if not np.isfinite(batch).all():
            raise ValueError("Invalid BPR score")
        for values, i in zip(batch, rows):
            values[histories[i]] = -np.inf
            seen_positions = np.sort(pop_position[histories[i]])
            valid = np.flatnonzero(truths[i] >= 0) + boundaries[i]
            position = pop_position[target[valid]]
            pop_ranks[valid] = 1 + position - np.searchsorted(seen_positions, position)
            for j in valid:
                item = target[j]
                val = values[item]
                scores[j] = val
                ranks[j] = 1 + np.count_nonzero(values > val) + np.count_nonzero(values[:item] == val)
    arrays = dict(bpr_rank=ranks, popularity_rank=pop_ranks, bpr_score=scores,
                  degree=counts, popularity_top10=pop_lists)
    with atomic_path(cache) as temp, temp.open("wb") as writer:
        np.savez_compressed(writer, signature=ident, **arrays)
    return arrays


def lists(path, key, audit, histories):
    if path.suffix == ".npy":
        top = np.load(path)
    else:
        with np.load(path) as packed:
            top = packed[key]
    ntest, nval = len(histories), audit["validation"]["users"]
    if top.shape == (ntest + nval, 10):
        top = top[nval:]
    if (top.shape != (ntest, 10) or not np.issubdtype(top.dtype, np.integer)
            or np.any((top < 0) | (top >= audit["train_items"]))
            or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0)):
        raise ValueError(f"Invalid top-10 rankings in {path}")
    if any(np.isin(row, history).any() for row, history in zip(top, histories)):
        raise ValueError(f"Previously seen item leaked into {path}")
    return top


def mean_or_none(x):
    return None if len(x) == 0 else float(np.mean(x))


def quantiles(x):
    if len(x) == 0:
        return {"mean": None, "p50": None, "p95": None}
    return {"mean": float(np.mean(x)), "p50": float(np.median(x)), "p95": float(np.percentile(x, 95))}


def history_band(n):
    return "1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"


def degree_band(d):
    return "1" if d == 1 else "2-5" if d <= 5 else "6-20" if d <= 20 else "21+"


def csv_rows(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with atomic_path(path) as temp, opener(temp, "wt", newline="", encoding="utf-8") as writer:
        table = csv.writer(writer)
        table.writerow(fields)
        table.writerows(rows)


def diagnose(output, seed, audit, users, histories, truths, arrays, exact, ann, sources):
    target = np.concatenate(truths)
    lengths = np.asarray([len(t) for t in truths])
    row = np.repeat(np.arange(len(users)), lengths)
    history = np.asarray([len(x) for x in histories])
    warm = target >= 0
    wcounts = np.bincount(row[warm], minlength=len(users))
    valid = wcounts > 0
    methods = {"exact": exact, "hnsw_ef160": ann, "popularity": arrays["popularity_top10"]}
    hit = {name: np.any(top[row] == target[:, None], axis=1) for name, top in methods.items()}
    cells = np.select([~warm, hit["exact"] & hit["hnsw_ef160"], hit["exact"], hit["hnsw_ef160"]],
                      ["unavailable", "both", "exact_only", "hnsw_only"], default="both_miss")
    bpr, pop, score, degree = (arrays[k] for k in ("bpr_rank", "popularity_rank", "bpr_score", "degree"))
    eligible = audit["train_items"] - history[row]
    if (np.any(bpr[warm] < 1) or np.any(bpr > eligible) or np.any(pop[warm] < 1)
            or np.any(pop > eligible) or not np.array_equal(hit["popularity"], warm & (pop <= 10))):
        raise ValueError("Invalid filtered ranks or popularity lists")
    methods_summary = {}
    user_hits = {}
    for name, flags in hit.items():
        hits = np.bincount(row[flags], minlength=len(users))
        user_hits[name] = hits
        methods_summary[name] = dict(hits=int(hits.sum()), precision_10=float(hits.mean()/10),
            recall_10_all=float(np.mean(hits/lengths)), recall_10_warm=mean_or_none(hits[valid]/wcounts[valid]),
            micro_recall_10_warm=(float(hits.sum()/wcounts.sum()) if wcounts.sum() else None))
    rank_delta = bpr.astype(np.float64) - pop
    user_delta = np.full(len(users), np.nan)
    user_delta[valid] = np.bincount(row[warm], weights=rank_delta[warm], minlength=len(users))[valid]/wcounts[valid]
    paired = user_delta[valid]
    summary = dict(category=audit["category"], seed=seed, test_users=len(users), test_targets=len(target),
        warm_targets=int(warm.sum()), warm_target_share=float(warm.mean()), warm_users=int(valid.sum()),
        no_warm_users=int((~valid).sum()), mean_user_warm_fraction=float(np.mean(wcounts/lengths)),
        warm_hit_cells={c: int(np.count_nonzero(cells == c)) for c in ("both","exact_only","hnsw_only","both_miss")},
        methods=methods_summary, warm_target_bpr_rank=quantiles(bpr[warm]), warm_target_popularity_rank=quantiles(pop[warm]),
        paired_user_mean_rank_delta_bpr_minus_popularity=mean_or_none(paired),
        paired_user_rank_delta_se=(float(np.std(paired, ddof=1)/np.sqrt(len(paired))) if len(paired)>1 else None),
        bpr_rank_cutoff_vs_archived_exact_hit_disagreements=int(np.sum(hit["exact"] != (warm & (bpr<=10)))),
        rank_order="BPR float32 dot including bias, descending, then ascending item ID. Popularity: descending training distinct user count, then ascending item ID. Exact hits use the archived top 10.",
        cutoff_note="recall_10_warm is macro over users with >=1 warm target. No-warm users contribute zero to recall_10_all. Rank differences are averaged over each user's warm targets; SE is across those users within this category and seed.",
        ranking_sources=sources)

    def target_rows():
        for j, u in enumerate(row):
            yield (int(users[u]), target[j], history[u], lengths[u], int(warm[j]), degree[j], cells[j],
                   int(hit["exact"][j]), int(hit["hnsw_ef160"][j]), int(hit["popularity"][j]),
                   bpr[j] if warm[j] else "", pop[j] if warm[j] else "", float(score[j]) if warm[j] else "",
                   eligible[j], j)
    csv_rows(output/"targets.csv.gz", ("user","item","history","targets","warm","train_degree","cell",
        "exact_hit","hnsw_hit","popularity_hit","bpr_rank","popularity_rank","bpr_score","eligible_catalog","target_row"),
        target_rows())
    csv_rows(output/"users.csv.gz", ("user","history","targets","warm_targets","exact_hits","hnsw_hits",
        "popularity_hits","mean_rank_delta_bpr_minus_popularity"),
        ((users[i], history[i], lengths[i], wcounts[i], user_hits["exact"][i], user_hits["hnsw_ef160"][i],
          user_hits["popularity"][i], user_delta[i] if valid[i] else "") for i in range(len(users))))
    bands_h = np.array([history_band(n) for n in history])[row]
    bands_d = np.array([degree_band(n) if n else "0" for n in degree])
    missed = cells == "both_miss"
    strata = []
    for h in ("1", "2", "3-5", "6-10", "11+"):
        for d in ("1", "2-5", "6-20", "21+"):
            base = (bands_h == h) & (bands_d == d)
            which = base & missed
            count = int(which.sum())
            strata.append((h, d, int(base.sum()), count, count/int(base.sum()) if base.any() else "",
                           np.median(bpr[which]) if count else "", np.median(bpr[which]/eligible[which]) if count else "",
                           np.median(pop[which]) if count else "", np.median(score[which]) if count else ""))
    csv_rows(output/"shared_miss_strata.csv", ("history_band","training_degree_band","warm_targets","both_miss",
        "both_miss_fraction","median_bpr_rank_misses","median_bpr_rank_fraction_misses","median_pop_rank_misses",
        "median_bpr_score_misses"), strata)
    with atomic_path(output/"summary.json") as temp:
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, type=Path, help="Original all-history category directory")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path, help="Results directory exclusive to this category/seed")
    parser.add_argument("--ann", type=Path, help="Filtered legacy .npy or .npz with ef_160")
    parser.add_argument("--exact", type=Path, help="Filtered Exact .npy or .npz with exact")
    parser.add_argument("--block-users", type=int, default=32, help="BLAS block size; memory approx. 4 × block × catalog bytes")
    parser.add_argument("--ranks-only", action="store_true", help="Only prepare reusable rank cache without requiring HNSW lists")
    args = parser.parse_args()
    if args.block_users < 1:
        parser.error("--block-users must be positive")
    audit = json.loads((args.split/"split.json").read_text())
    case = args.split / str(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    users, seen, truth = cohort(args.split, audit)
    arrays = rank_cache(args.split, case, args.output, args.seed, audit, users, seen, truth, args.block_users)
    if args.ranks_only:
        print(args.output/"ranks.npz", flush=True)
        return
    exact_path = args.exact or case/"rankings.npz"
    ann_path = args.ann or case/"rankings.npz"
    exact = lists(exact_path, "exact", audit, seen)
    ann = lists(ann_path, "ef_160", audit, seen)
    diagnose(args.output, args.seed, audit, users, seen, truth, arrays, exact, ann,
             {"exact": str(exact_path.resolve()), "hnsw_ef160": str(ann_path.resolve())})
    print(args.output/"summary.json", flush=True)


if __name__ == "__main__":
    main()
