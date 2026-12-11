"""Recommend rare items reviewed by other users with similar training histories.

Use binary-cosine user similarity, at most 50 positive-overlap rare-item reviewers,
and sum their similarities per unseen item. Rank the union of these items and
the original filtered HNSW top ten by original BPR score plus a reviewer bonus.
"""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np

from improve_hits import counts, read_csv
from search import (CATEGORIES, SEEDS, K, NVALID, NTEST, check, csv_write, get_inputs,
                    save_arrays, sha256, top_for_user, valid)

NEIGHBORS = 50
WEIGHTS = (0.5, 1., 2., 4., 8., 16., 32.)
METHODS = ("baseline", "candidates_only", "similar_reviewers", "shuffled_bonus", "same_rare_count_bpr")
WITHIN_RARE = "same_rare_count_reviewer_bonus"


def candidate_cache(args):
    cat = args.category
    folder = args.work/cat
    split = json.loads((folder/"split.json").read_text())
    items, degree = counts(folder, split)
    for name in ("cohort.npz", "users.i32", "offsets.i32"):
        check(sha256(folder/name) == split["split_sha256"][name], "Training or cohort input changed")
    row_ids = np.memmap(folder/"users.i32", np.int32, "r")
    offsets = np.memmap(folder/"offsets.i32", np.int32, "r")
    lengths = np.diff(offsets)
    with np.load(folder/"cohort.npz") as cohort:
        users = cohort["users"]
        histories = np.split(cohort["seen_items"], cohort["seen_offsets"][1:-1])
    check(len(users) == NVALID+NTEST and lengths.min() > 0 and
          all(np.array_equal(h, items[offsets[u]:offsets[u+1]]) for u,h in zip(users,histories,strict=True)),
          "Cohort history differs from training")
    # Two inverted lists: item -> all reviewers, and reviewer -> their rare items.
    by_item = row_ids[np.argsort(items, kind="stable")]
    item_ptr = np.r_[0, degree.cumsum()]
    rare_event = degree[items] <= 5
    rare_items = items[rare_event]
    rare_count = np.bincount(row_ids[rare_event], minlength=len(lengths))
    rare_ptr = np.r_[0, rare_count.cumsum()]
    rng = np.random.default_rng([20261207, CATEGORIES.index(cat)])
    tie_key = rng.permutation(len(lengths))
    all_ids, all_votes, row_ptr = [], [], [0]
    for u, history in zip(users,histories,strict=True):
        shared = np.concatenate([by_item[item_ptr[i]:item_ptr[i+1]] for i in history])
        reviewers, overlap = np.unique(shared, return_counts=True)
        keep = (reviewers != u) & (rare_count[reviewers] > 0)
        reviewers = reviewers[keep]
        sim = overlap[keep]/np.sqrt(len(history)*lengths[reviewers].astype(np.float64))
        order = np.lexsort((tie_key[reviewers], -sim))[:NEIGHBORS]
        peers, sim = reviewers[order], sim[order]
        if len(peers):
            starts, sizes = rare_ptr[peers], rare_count[peers]
            ends = sizes.cumsum()
            indices = np.arange(ends[-1])+np.repeat(starts-(ends-sizes), sizes)
            ids, inv = np.unique(rare_items[indices],return_inverse=True)
            votes = np.bincount(inv,weights=np.repeat(sim,sizes))
            unseen = ~np.isin(ids,history)
            ids, votes = ids[unseen], votes[unseen]
        else:
            ids, votes = np.empty(0,np.int32), np.empty(0,np.float64)
        check(np.all((degree[ids] <= 5) & (votes > 0) & (votes <= degree[ids]+1e-8)), "Invalid rare-item vote")
        all_ids.append(ids)
        all_votes.append(votes.astype(np.float32))
        row_ptr.append(row_ptr[-1]+len(ids))
    save_arrays(args.out/f"candidates_{cat}.npz", ids=np.concatenate(all_ids), votes=np.concatenate(all_votes),
                ptr=np.array(row_ptr), users=users)
    print(cat, "candidates ready", row_ptr[-1], flush=True)


def per_user(top, truth, degree, exact):
    valid(top,len(degree))
    n = len(top)
    nfuture = np.array([len(t) for t in truth])
    targets = np.concatenate(truth)
    rows = np.repeat(np.arange(n), nfuture)
    hits = (targets[:, None] == top[rows]).any(axis=1)
    rare_target = (targets >= 0) & (degree[targets.clip(min=0)] <= 5)
    rare_exact = degree[exact] <= 5
    found = (exact[:, :, None] == top[:, None, :]).any(axis=2)
    return np.column_stack(((degree[top] <= 5).sum(1), np.bincount(rows[hits],minlength=n),
                            np.bincount(rows[hits & rare_target],minlength=n),
                            np.bincount(rows[rare_target],minlength=n), nfuture,
                            (found & rare_exact).sum(1), rare_exact.sum(1))).astype(np.int32)


def summarize_users(values):
    rare_slots,hits,rare_hits,rare_targets,targets,exact_hits,exact_slots = values.T
    return dict(rare_slots=int(rare_slots.sum()), rare_share=rare_slots.mean()/K,
                hits=int(hits.sum()), precision10=hits.mean()/K,
                recall10=float((hits/targets).mean()), rare_hits=int(rare_hits.sum()),
                rare_future_targets=int(rare_targets.sum()), rare_hit_recall=rare_hits.sum()/rare_targets.sum(),
                rare_slot_precision=rare_hits.sum()/rare_slots.sum() if rare_slots.sum() else 0.0,
                rare_exact_recovery=exact_hits.sum()/exact_slots.sum())


def evaluate(args):
    cat, seed = args.category, args.seed
    folder = args.work/cat
    split, ev, items, queries, seen, truth, exact = get_inputs(args.work,cat,seed)
    _, degree = counts(folder,split)
    graph_file = folder/str(seed)/"hnsw.faiss"
    check(sha256(graph_file) == ev["index_sha256"], "Changed baseline graph")
    graph = faiss.read_index(str(graph_file))
    graph.hnsw.efSearch = 160
    candidate_dir = args.candidate_dir if args.candidate_dir is not None else args.out
    with np.load(candidate_dir/f"candidates_{cat}.npz") as f:
        ptr, ids, votes, cached_users = (f[k] for k in ("ptr","ids","votes","users"))
    with np.load(folder/"cohort.npz") as cohort:
        check(np.array_equal(cohort["users"],cached_users), "Candidate rows do not match the user cohort")
    if args.stage=="validation":
        part = slice(0,NVALID)
        arms = [("baseline",0.), ("candidates_only",0.)]+[("similar_reviewers",w) for w in args.weights]
    else:
        part = slice(NVALID,None)
        w = float(read_csv(args.out/"selected.csv")[0]["weight"])
        arms = [(name,w if name in ("similar_reviewers","shuffled_bonus") else 0.) for name in METHODS]
        if args.within_rare_weight is not None:
            arms.append((WITHIN_RARE,args.within_rare_weight))
    idx = np.arange(len(queries))[part]
    tops = {arm:np.empty((len(idx),K),np.int32) for arm in arms}
    rng = np.random.default_rng([20261218, CATEGORIES.index(cat)])  # identical control for all model seeds
    for r, i in enumerate(idx):
        base = top_for_user(graph,queries[i:i+1],seen[i])
        cand = ids[ptr[i]:ptr[i+1]]
        bonus = votes[ptr[i]:ptr[i+1]]
        if not len(cand):
            for output in tops.values():
                output[r] = base
            continue
        check(not np.isin(cand,seen[i]).any() and np.all(degree[cand]<=5), "Ineligible candidate")
        pool = np.union1d(base,cand)
        score = items[pool] @ queries[i]
        pos = np.searchsorted(pool,cand)
        normal = np.zeros(len(pool),np.float64)
        normal[pos] = bonus
        if args.stage=="test":
            shuffled = normal.copy()
            shuffled[pos] = rng.permutation(bonus)
        for arm, output in tops.items():
            method, weight = arm
            if method=="baseline":
                output[r] = base
            elif method in ("same_rare_count_bpr",WITHIN_RARE):
                # Hold the personalized arm's rare exposure fixed for this user;
                # vary the score used to choose products within those slots.
                personalized = tops[("similar_reviewers",w)][r]
                nrare = int((degree[personalized]<=5).sum())
                within_score = score+weight*normal
                ordered = pool[np.lexsort((pool,-within_score))]
                fixed = np.r_[ordered[degree[ordered]<=5][:nrare], ordered[degree[ordered]>5][:K-nrare]]
                check(np.array_equal(np.sort(fixed[degree[fixed]>5]),np.sort(personalized[degree[personalized]>5])),
                      "Non-rare recommendations changed in the matched exposure control")
                fixed_scores = within_score[np.searchsorted(pool,fixed)]
                output[r] = fixed[np.lexsort((fixed,-fixed_scores))]
            else:
                signal = shuffled if method=="shuffled_bonus" else normal
                rank_score = score + weight*signal
                output[r] = pool[np.lexsort((pool, -rank_score))[:K]]
    rows, arrays = [], {}
    for (method,weight), top in tops.items():
        values = per_user(top,truth[part],degree,exact[part])
        rows.append(dict(category=cat, seed=seed, method=method, weight=weight, users=len(idx),
                         users_with_candidates=int(np.count_nonzero(np.diff(ptr)[part])),
                         **summarize_users(values)))
        if args.stage=="test":
            arrays[method] = values
    if arrays:
        save_arrays(args.out/f"paired_{cat}_{seed}.npz", user=cached_users[part], **arrays)
    csv_write(args.out/f"{args.stage}_{cat}_{seed}.csv", rows)
    print(args.stage, cat, seed, [(r["weight"],r["hits"]) for r in rows], flush=True)


def select(out, weights=WEIGHTS):
    rows = [r for cat in CATEGORIES for seed in SEEDS
            for r in read_csv(out/f"validation_{cat}_{seed}.csv")]
    def summed(method, weight, key):
        subset = [r for r in rows if r["method"]==method and float(r["weight"])==weight]
        check(len(subset)==len(CATEGORIES)*len(SEEDS), "Incomplete validation grid")
        return sum(int(r[key]) for r in subset)
    baseline = summed("baseline",0,"rare_slots")
    choices = sorted(w for w in weights if summed("similar_reviewers",w,"rare_slots") > baseline)
    check(choices, "No bonus increased validation rare exposure")
    winner = max(choices, key=lambda w:summed("similar_reviewers",w,"hits"))
    csv_write(out/"selected.csv", [dict(weight=winner,validation_hits=summed("similar_reviewers",winner,"hits"),
                                        baseline_hits=summed("baseline",0,"hits"))])
    print("Selected reviewer bonus", winner)


def select_exposure(out, work):
    # Every seed uses the same validation cohort. Count future reviews once and
    # compare their prevalence with the exposure averaged across all model runs.
    nrare = nfuture = 0
    slots = {}
    grid = None
    for cat in CATEGORIES:
        folder = work/cat
        split = json.loads((folder/"split.json").read_text())
        _, degree = counts(folder,split)
        with np.load(folder/"cohort.npz") as cohort:
            y = cohort["targets"][:cohort["future_offsets"][NVALID]]
        nrare += int(np.count_nonzero(degree[y[y>=0]] <= 5))
        nfuture += len(y)
        for seed in SEEDS:
            rows = [r for r in read_csv(out/f"validation_{cat}_{seed}.csv") if r["method"]=="similar_reviewers"]
            weights = [float(r["weight"]) for r in rows]
            check(all(r["category"]==cat and int(r["seed"])==seed and int(r["users"])==NVALID for r in rows)
                  and len(set(weights))==len(weights) and (grid is None or weights==grid), "Validation grid mismatch")
            grid = weights
            for w,r in zip(weights,rows,strict=True):
                slots[w] = slots.get(w,0) + int(r["rare_slots"])
    target = nrare/nfuture
    total_slots = NVALID*K*len(SEEDS)*len(CATEGORIES)
    check(slots and min(slots.values()) <= target*total_slots <= max(slots.values()), "Grid misses target")
    winner = min(slots,key=lambda w:(abs(slots[w]/total_slots-target),w))
    csv_write(out/"selected.csv",[dict(weight=winner, validation_rare_reviews=nrare, validation_reviews=nfuture,
              validation_target=target, validation_exposure=slots[winner]/total_slots)])
    print("Selected",winner,"validation exposure",slots[winner]/total_slots,"target",target)


def bootstrap(differences, rng, replicates=10000):
    # Resample users within category, keeping their three model runs paired.
    draws = np.zeros(replicates)
    for user_deltas in differences:
        distinct, count = np.unique(user_deltas,return_counts=True)
        draws += rng.multinomial(len(user_deltas),count/count.sum(),size=replicates) @ distinct
    return np.quantile(draws,[.025,.975]).tolist()


def report(args):
    by_cat = {}
    records = []
    weight = float(read_csv(args.out/"selected.csv")[0]["weight"])
    methods = METHODS if args.within_rare_weight is None else (*METHODS,WITHIN_RARE)
    for cat in CATEGORIES:
        cases = []
        for seed in SEEDS:
            with np.load(args.out/f"paired_{cat}_{seed}.npz") as f:
                cases.append({k:f[k] for k in ("user",*methods)})
            if WITHIN_RARE in methods:
                arm = next(r for r in read_csv(args.out/f"test_{cat}_{seed}.csv") if r["method"]==WITHIN_RARE)
                check(float(arm["weight"]) == args.within_rare_weight, "Within-rare bonus differs from test")
        check(all(np.array_equal(c["user"],cases[0]["user"]) and len(c["user"])==NTEST for c in cases),
              "Bootstrap users not aligned across seeds")
        by_cat[cat] = {m:np.stack([c[m] for c in cases]) for m in methods}
    for scope in (*CATEGORIES,"All"):
        cats = CATEGORIES if scope=="All" else (scope,)
        for m in methods:
            values = np.concatenate([by_cat[cat][m] for cat in cats],axis=1)
            # Pool the same sample across seeds; only counts are divided by run count.
            flat = values.reshape(-1,values.shape[-1])
            metrics = summarize_users(flat)
            # Keep the established equal-category averaging of Exact rare-slot recovery.
            metrics["rare_exact_recovery"] = np.mean([by_cat[cat][m][:,:,5].sum()/
                                                      by_cat[cat][m][:,:,6].sum() for cat in cats])
            for k in ("rare_slots","hits","rare_hits","rare_future_targets"):
                metrics[k] /= len(SEEDS)
            method_weight = args.within_rare_weight if m==WITHIN_RARE else (
                weight if m in ("similar_reviewers","shuffled_bonus") else 0.)
            records.append(dict(scope=scope,method=m,weight=method_weight,
                                users_per_run=values.shape[1],**metrics))
    csv_write(args.summary,records)
    differences = []
    rng = np.random.default_rng(20261221)
    users_per_run = NTEST*len(CATEGORIES)
    pairs = [("similar_reviewers",control) for control in
             ("baseline","candidates_only","shuffled_bonus","same_rare_count_bpr")]
    if WITHIN_RARE in methods:
        pairs.extend([(WITHIN_RARE,"baseline"),(WITHIN_RARE,"similar_reviewers")])
    for treatment,control in pairs:
        for label, col, scale in (("rare_share_pp",0,100/(K*users_per_run)),
                                  ("hits_per_run",1,1),("rare_hits_per_run",2,1)):
            deltas = [(by_cat[cat][treatment][:,:,col]-by_cat[cat][control][:,:,col]).mean(0)
                      for cat in CATEGORIES]
            low,high = bootstrap(deltas,rng)
            row = dict(control=control,metric=label,estimate=sum(d.sum() for d in deltas)*scale,
                       ci95_low=low*scale,ci95_high=high*scale)
            if WITHIN_RARE in methods:
                row = dict(treatment=treatment,**row)
            differences.append(row)
    csv_write(args.summary.with_name(args.summary.stem+"_paired.csv"),differences)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("candidates","validation","select","select-exposure","test","report"))
    p.add_argument("--category",choices=CATEGORIES)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--work",type=Path,default=Path("work/rq1-all-history"))
    p.add_argument("--out",type=Path,default=Path("runs/similar_reviewers"))
    p.add_argument("--candidate-dir",type=Path,help="Reuse candidate lists from another run directory")
    p.add_argument("--weights",type=float,nargs="+",default=WEIGHTS,help="Positive bonus weights to validate")
    p.add_argument("--within-rare-weight",type=float,help="Rerank within the calibrated number of rare slots using this bonus")
    p.add_argument("--summary",type=Path,default=Path("data/similar_reviewer_rare.csv"))
    args = p.parse_args()
    if not all(np.isfinite(w) and w > 0 for w in args.weights) or len(set(args.weights)) != len(args.weights):
        p.error("Validation weights must be distinct positive finite numbers")
    args.out.mkdir(parents=True,exist_ok=True)
    faiss.omp_set_num_threads(1)
    if args.stage=="candidates" and args.category:
        candidate_cache(args)
    elif args.stage=="select":
        select(args.out,args.weights)
    elif args.stage=="select-exposure":
        select_exposure(args.out,args.work)
    elif args.stage=="report":
        report(args)
    elif args.stage in ("test","validation") and args.category and args.seed:
        evaluate(args)
    else:
        p.error("Candidates requires a category; validation/test require a category and seed")
