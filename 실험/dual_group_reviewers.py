"""Use similar reviewers to choose both rare and common products at fixed exposure.

The per-user rare quota is frozen from the preceding calibrated trial. Tune only
within-group ranking on validation hits, then evaluate both groups on test users.
"""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np

from improve_hits import counts, read_csv
from search import (CATEGORIES, SEEDS, NVALID, NTEST, K, check, csv_write, get_inputs,
                    save_arrays, sha256, top_for_user)
from similar_reviewers import WITHIN_RARE, bootstrap

GROUPS = ("rare", "common")
PEER_COUNTS = (50, 200)
BONUSES = (8, 32, 128)
# Ties on validation retain the previous rule, then prefer fewer peers and a smaller bonus.
RULES = ("previous",) + tuple(f"{n}_{b}" for n in PEER_COUNTS for b in BONUSES)


def candidates(args):
    cat = args.category
    folder = args.work/cat
    split = json.loads((folder/"split.json").read_text())
    events, degree = counts(folder, split)
    for name in ("cohort.npz","offsets.i32","users.i32"):
        check(sha256(folder/name)==split["split_sha256"][name], f"Changed training input: {name}")
    users = np.memmap(folder/"users.i32", np.int32, "r")
    offsets = np.memmap(folder/"offsets.i32", np.int32, "r")
    lengths = np.diff(offsets)
    with np.load(folder/"cohort.npz") as c:
        cohort = c["users"]
        histories = np.split(c["seen_items"],c["seen_offsets"][1:-1])
    check(all(np.array_equal(h,events[offsets[u]:offsets[u+1]]) for u,h in zip(cohort,histories,strict=True)),
          "Cohort or training history mismatch")
    by_item = users[np.argsort(events,kind="stable")]
    item_ptr = np.r_[0,degree.cumsum()]
    rare = degree[events] <= 5
    matrices = {}
    for group, mask in (("rare",rare),("common",~rare)):
        sizes = np.bincount(users[mask],minlength=len(lengths))
        matrices[group] = (events[mask],np.r_[0,sizes.cumsum()],sizes)
    ties = np.random.default_rng([20261207,CATEGORIES.index(cat)]).permutation(len(lengths))
    chunks = {g:[] for g in GROUPS}
    for u,h in zip(cohort,histories,strict=True):
        shared = [by_item[item_ptr[i]:item_ptr[i+1]] for i in h]
        peers, inv, overlap = np.unique(np.concatenate(shared),return_inverse=True,return_counts=True)
        rare_flag = np.repeat(degree[h]<=5,[len(x) for x in shared])
        shared_rare = np.bincount(inv[rare_flag],minlength=len(peers))
        sim = overlap/np.sqrt(len(h)*lengths[peers].astype(np.float64))
        for g,already_seen in (("rare",shared_rare),("common",overlap-shared_rare)):
            group_events, p, count = matrices[g]
            # A neighbor must have reviewed at least one item new to this user in this group.
            eligible = np.flatnonzero((peers!=u) & (count[peers]>already_seen))
            selected = eligible[np.lexsort((ties[peers[eligible]],-sim[eligible]))[:max(PEER_COUNTS)]]
            if not len(selected):
                chunks[g].append((np.empty(0,np.int32),np.empty((0,2),np.float32)))
                continue
            authors = peers[selected]
            sizes = count[authors]
            ends = sizes.cumsum()
            indices = np.arange(ends[-1])+np.repeat(p[authors]-(ends-sizes),sizes)
            ids, matching = np.unique(group_events[indices],return_inverse=True)
            weights = np.repeat(sim[selected],sizes)
            votes = []
            for n in PEER_COUNTS:
                end = ends[min(n,len(ends))-1]
                votes.append(np.bincount(matching[:end],weights=weights[:end],minlength=len(ids)))
            keep = ~np.isin(ids,h)
            chunks[g].append((ids[keep],np.column_stack(votes)[keep].astype(np.float32)))
    for g in GROUPS:
        ids, votes = zip(*chunks[g])
        saved_ids, saved_votes = np.concatenate(ids), np.concatenate(votes)
        check(np.all((degree[saved_ids]<=5)==(g=="rare")) and np.all(saved_votes[:,0]<=saved_votes[:,1])
              and np.all(saved_votes[:,1]>0), "Invalid grouped neighbor candidates")
        save_arrays(args.out/f"{cat}_{g}.npz",ids=saved_ids,votes=saved_votes,users=cohort,
                    ptr=np.r_[0,np.cumsum([len(x) for x in ids])])
    print(cat,"neighbor candidates ready",flush=True)


def read_candidates(path, users):
    with np.load(path) as f:
        check(np.array_equal(f["users"],users),"Reviewer candidates refer to a different cohort")
        return f["ptr"],f["ids"],f["votes"]


def choices(pool, score, count):
    return pool[np.lexsort((pool,-score))[:count]]


def within_group(previous_pool, previous_order, new_ids, new_votes, n, rules, items, query):
    result = {"previous":previous_order[:n]}
    if n==0:
        return {rule:previous_order[:0] for rule in rules}
    for column,limit in enumerate(PEER_COUNTS):
        bonuses = [b for b in BONUSES if f"{limit}_{b}" in rules]
        if not bonuses:
            continue
        positive = new_votes[:,column]>0
        ids = new_ids[positive]
        pool = np.union1d(previous_pool,ids)
        check(len(pool)>=n,"Too few items for the frozen quota")
        score = items[pool] @ query
        vote = np.zeros(len(pool))
        vote[np.searchsorted(pool,ids)] = new_votes[positive,column]
        for b in bonuses:
            result[f"{limit}_{b}"] = choices(pool,score+b*vote,n)
    return result


def group_head(rule, old_pool, old_score, new_ids, new_votes, items, query):
    """Highest-scoring candidates for one group before deciding its slot count."""
    if rule=="previous":
        pool, score = old_pool, old_score
    else:
        limit,weight = map(int,rule.split("_"))
        column = PEER_COUNTS.index(limit)
        keep = new_votes[:,column]>0
        ids = new_ids[keep]
        pool = np.union1d(old_pool,ids)
        score = (items[pool] @ query).astype(np.float64)
        score[np.searchsorted(pool,ids)] += weight*new_votes[keep,column].astype(np.float64)
    rank = np.lexsort((pool,-score))[:K]
    return pool[rank],score[rank]


def slot_thresholds(score, common_scale):
    # The j-th rare item must outrank the (K-j+1)-th common item. Missing
    # alternatives give structural lower or upper bounds on each user's quota.
    rare, common = score[:,0,:],score[:,1,::-1]
    valid_rare, valid_common = np.isfinite(rare),np.isfinite(common)
    threshold = np.full_like(rare,np.inf)
    threshold[valid_rare & ~valid_common] = -np.inf
    both = valid_rare & valid_common
    threshold[both] = common_scale*common[both]-rare[both]
    check(np.all(threshold[:,1:]>=threshold[:,:-1]),"Nonmonotone rare-slot threshold")
    return threshold


def allocation_hits(head_hits,quota):
    positions = np.arange(K)
    return np.column_stack(((head_hits[:,0,:] & (positions < quota[:,None])).sum(1),
                            (head_hits[:,1,:] & (positions < K-quota[:,None])).sum(1)))


def evaluate(args):
    cat, seed = args.category, args.seed
    folder = args.work/cat
    split, ev, items, queries, seen, truth, _ = get_inputs(args.work,cat,seed)
    _, degree = counts(folder,split)
    graph_path = folder/str(seed)/"hnsw.faiss"
    check(sha256(graph_path)==ev["index_sha256"],"HNSW baseline changed")
    graph = faiss.read_index(str(graph_path))
    graph.hnsw.efSearch = 160
    with np.load(folder/"cohort.npz") as f:
        users = f["users"]
    op,oi,ov = read_candidates(args.rare_run/f"candidates_{cat}.npz",users)
    candidates_by_group = {g:read_candidates(args.out/f"{cat}_{g}.npz",users) for g in GROUPS}
    allocation_weight = float(read_csv(args.calibration/"selected.csv")[0]["weight"])
    rare_weight = float(read_csv(args.rare_run/"selected.csv")[0]["weight"])
    validation = args.stage in ("validation","allocation-validation")
    allocation = args.stage.startswith("allocation-")
    part = np.arange(NVALID) if validation else np.arange(NVALID,NVALID+NTEST)
    if validation and not allocation:
        rules = {g:RULES for g in GROUPS}
    else:
        with_rules = {r["group"]:r["rule"] for r in read_csv(args.out/"selected.csv")}
        rules = {g:tuple(dict.fromkeys(("previous",with_rules[g]))) for g in GROUPS}
    if allocation:
        head_score = np.full((len(part),2,K),-np.inf)
        head_hit = np.zeros((len(part),2,K),bool)
    hits = {g:{rule:np.zeros(len(part),np.int32) for rule in rules[g]} for g in GROUPS}
    base_hits = np.zeros((len(part),2),np.int32)
    quota = np.zeros(len(part),np.int32)
    for row,i in enumerate(part):
        q = queries[i]
        base = top_for_user(graph,q[None,:],seen[i])
        cids = oi[op[i]:op[i+1]]
        old_pool = np.union1d(base,cids)
        score = items[old_pool] @ q
        bonus = np.zeros(len(old_pool))
        bonus[np.searchsorted(old_pool,cids)] = ov[op[i]:op[i+1]]
        slot_list = choices(old_pool,score+allocation_weight*bonus,K) if len(cids) else base
        nrare = int((degree[slot_list]<=5).sum())
        quota[row] = nrare
        previous = choices(old_pool,score+rare_weight*bonus,len(old_pool)) if len(cids) else base
        future = set(truth[i].tolist())
        for j,(g,n) in enumerate((("rare",nrare),("common",K-nrare))):
            ptr,ids,votes = candidates_by_group[g]
            sl = slice(ptr[i],ptr[i+1])
            old_g = old_pool[(degree[old_pool]<=5)==(g=="rare")]
            ordered_g = previous[(degree[previous]<=5)==(g=="rare")]
            if allocation:
                old_scores = (score+rare_weight*bonus)[np.searchsorted(old_pool,old_g)]
                ranked, scores = group_head(with_rules[g],old_g,old_scores,ids[sl],votes[sl],items,q)
                head_score[row,j,:len(ranked)] = scores
                head_hit[row,j,:len(ranked)] = [p in future for p in ranked.tolist()]
                continue
            predictions = within_group(old_g,ordered_g,ids[sl],votes[sl],n,rules[g],items,q)
            for rule in rules[g]:
                pred = predictions[rule]
                check(len(pred)==n,"Group quota not filled")
                hits[g][rule][row] = sum(p in future for p in pred.tolist())
            base_g = base[(degree[base]<=5)==(g=="rare")]
            base_hits[row,j] = sum(p in future for p in base_g.tolist())
    if allocation and validation:
        save_arrays(args.out/f"allocation_validation_{cat}_{seed}.npz",score=head_score,hit=head_hit,quota=quota)
    elif allocation:
        selected = read_csv(args.out/"allocation.csv")[0]
        fixed = allocation_hits(head_hit,quota)
        with np.load(args.out/f"test_{cat}_{seed}.npz") as f:
            check(np.array_equal(f["quota"],quota) and np.array_equal(f["dual"],fixed),
                  "Fixed allocation or group ranking changed")
        if selected["rule"]!="fixed":
            threshold = slot_thresholds(head_score,float(selected["rule"]))
            quota = (threshold<float(selected["offset"])).sum(1)
        save_arrays(args.out/f"allocation_test_{cat}_{seed}.npz",users=users[part],quota=quota,
                    joint=allocation_hits(head_hit,quota))
    elif validation:
        rows = [dict(category=cat,seed=seed,group=g,rule=rule,hits=v.sum())
                for g in GROUPS for rule,v in hits[g].items()]
        csv_write(args.out/f"validation_{cat}_{seed}.csv",rows)
    else:
        old = np.column_stack([hits[g]["previous"] for g in GROUPS])
        new = np.column_stack([hits[g][with_rules[g]] for g in GROUPS])
        with np.load(args.calibration/f"paired_{cat}_{seed}.npz") as f:
            check(np.array_equal(users[part],f["user"]) and np.array_equal(quota,f[WITHIN_RARE][:,0]),
                  "Per-user quota changed")
            for method,counts_by_group in (("baseline",base_hits),(WITHIN_RARE,old)):
                reference = f[method]
                check(np.array_equal(reference[:,2],counts_by_group[:,0]) and
                      np.array_equal(reference[:,1],counts_by_group.sum(1)), "Earlier hits not reproduced")
            base_quota = f["baseline"][:,0]
        save_arrays(args.out/f"test_{cat}_{seed}.npz",users=users[part],quota=quota,base_quota=base_quota,
                    baseline=base_hits,previous=old,dual=new)
    print(args.stage,cat,seed,"complete",flush=True)


def select(out):
    rows = [r for c in CATEGORIES for s in SEEDS for r in read_csv(out/f"validation_{c}_{s}.csv")]
    selected = []
    for g in GROUPS:
        counts = {}
        for rule in RULES:
            sub = [r for r in rows if r["group"]==g and r["rule"]==rule]
            check({(r["category"],int(r["seed"])) for r in sub}=={(c,s) for c in CATEGORIES for s in SEEDS}
                  and len(sub)==len(CATEGORIES)*len(SEEDS),"Incomplete grid")
            counts[rule] = sum(int(r["hits"]) for r in sub)
        chosen = max(RULES,key=counts.get)
        selected.append(dict(group=g,rule=chosen,validation_hits_summed=counts[chosen],
                             previous_hits_summed=counts["previous"]))
    csv_write(out/"selected.csv",selected)
    print(selected)


def select_allocation(args):
    target = float(read_csv(args.calibration/"selected.csv")[0]["validation_target"])
    cases = []
    for cat in CATEGORIES:
        for seed in SEEDS:
            with np.load(args.out/f"allocation_validation_{cat}_{seed}.npz") as f:
                cases.append({k:f[k] for k in f.files})
    scores = np.concatenate([a["score"] for a in cases])
    future = np.concatenate([a["hit"] for a in cases])
    fixed = np.concatenate([a["quota"] for a in cases])
    options = []
    for rule in ("fixed","0","1"):
        offset = None
        quota = fixed
        if rule!="fixed":
            thresholds = slot_thresholds(scores,float(rule))
            ordered = np.sort(thresholds,axis=None)
            goal = int(round(target*len(ordered)))
            lo,hi = ordered[goal-1:goal+1]
            check(np.isfinite(lo) and np.isfinite(hi),"Target outside feasible range")
            offset = float((lo+hi)/2 if lo<hi else np.nextafter(hi,np.inf))
            quota = (thresholds<offset).sum(1)
        rare,common = allocation_hits(future,quota).sum(0)
        options.append(dict(rule=rule,offset=offset,validation_target=target,validation_share=quota.mean()/K,
                            rare_hits=int(rare),common_hits=int(common)))
    previous_common = int(next(r["previous_hits_summed"] for r in read_csv(args.out/"selected.csv")
                               if r["group"]=="common"))
    feasible = [r for r in options if abs(r["validation_share"]-target)<.001 and r["common_hits"]>=previous_common]
    check(feasible,"No validation allocation matched the exposure and common-hit constraints")
    winner = max(feasible,key=lambda r:(r["rare_hits"],r["common_hits"]))
    csv_write(args.out/"allocation_options.csv",options)
    csv_write(args.out/"allocation.csv",[winner])
    print(options,"selected",winner["rule"])


def report(args):
    records = []
    by_cat = {}
    methods = ("baseline","previous","dual","joint") if args.include_allocation else ("baseline","previous","dual")
    for cat in CATEGORIES:
        cases = []
        for seed in SEEDS:
            with np.load(args.out/f"test_{cat}_{seed}.npz") as f:
                cases.append({k:f[k] for k in f.files})
            if args.include_allocation:
                with np.load(args.out/f"allocation_test_{cat}_{seed}.npz") as f:
                    check(np.array_equal(f["users"],cases[-1]["users"]),"Allocation users mismatch")
                    cases[-1].update(joint=f["joint"],joint_quota=f["quota"])
        check(all(np.array_equal(cases[0]["users"],c["users"]) and len(c["users"])==NTEST for c in cases),
              "Unpaired users")
        by_cat[cat] = {k:np.stack([c[k] for c in cases]) for k in cases[0] if k!="users"}
    for scope in (*CATEGORIES,"All"):
        cats = CATEGORIES if scope=="All" else [scope]
        for m in methods:
            a = np.concatenate([by_cat[c][m] for c in cats],axis=1)
            slot_key = {"baseline":"base_quota","joint":"joint_quota"}.get(m,"quota")
            rare_slots = np.concatenate([by_cat[c][slot_key] for c in cats],axis=1)
            total_slots = K*rare_slots.size
            rare,common = a.sum(axis=(0,1))/len(SEEDS)
            records.append(dict(scope=scope,method=m,users_per_run=a.shape[1],rare_share=rare_slots.sum()/total_slots,
                                rare_hits_per_run=rare,common_hits_per_run=common,total_hits_per_run=rare+common,
                                precision10=a.sum()/total_slots,rare_slot_precision=a[:,:,0].sum()/rare_slots.sum(),
                                common_slot_precision=a[:,:,1].sum()/(total_slots-rare_slots.sum())))
    csv_write(args.summary,records)
    paired = []
    rng = np.random.default_rng(20261222)
    pairs = [("dual","baseline"),("dual","previous")]
    if args.include_allocation:
        pairs.extend([("joint",control) for control in ("baseline","previous","dual")])
    for treatment,control in pairs:
        for col,name in enumerate(GROUPS):
            d = [(by_cat[c][treatment][:,:,col]-by_cat[c][control][:,:,col]).mean(axis=0) for c in CATEGORIES]
            lower,upper = bootstrap(d,rng)
            paired.append(dict(treatment=treatment,control=control,group=name,difference_hits_per_run=sum(x.sum() for x in d),
                               ci95_low=lower,ci95_high=upper))
    csv_write(args.summary.with_name(args.summary.stem+"_paired.csv"),paired)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("candidates","validation","select","test","report",
                                    "allocation-validation","select-allocation","allocation-test"))
    p.add_argument("--category",choices=CATEGORIES)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--work",type=Path,default=Path("work/rq1-all-history"))
    p.add_argument("--rare-run",type=Path,default=Path("runs/similar_reviewers"))
    p.add_argument("--calibration",type=Path,default=Path("runs/similar_reviewers_calibrated"))
    p.add_argument("--out",type=Path,default=Path("runs/dual_group_reviewers"))
    p.add_argument("--summary",type=Path,default=Path("data/dual_group_reviewers.csv"))
    p.add_argument("--include-allocation",action="store_true",help="Include the validation-selected quota policy")
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    faiss.omp_set_num_threads(1)
    if args.stage=="candidates" and args.category:
        candidates(args)
    elif args.stage in ("validation","test","allocation-validation","allocation-test") and args.category and args.seed:
        evaluate(args)
    elif args.stage=="select":
        select(args.out)
    elif args.stage=="report":
        report(args)
    elif args.stage=="select-allocation":
        select_allocation(args)
    else:
        p.error("Specify the category for candidates, or category and seed for evaluation")
