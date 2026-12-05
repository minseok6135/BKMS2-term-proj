"""Aggregate paired target-edge masking. User and item identifiers stay in the run directory."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
GROUPS = ("1-5", "6+")
ARMS = ("baseline", "control", "treatment")


def flag(value):
    if value in ("1", "True", "true"): return 1
    if value in ("0", "False", "false"): return 0
    raise ValueError(f"Unexpected or missing trace indicator: {value!r}")


def write(directory, name, rows):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(root, out, reps):
    rows, audits = [], []
    for category in CATEGORIES:
        for seed in (42, 43, 44):
            with (root/category/str(seed)/"slots.csv").open() as f:
                group = list(csv.DictReader(f))
            assert group and all(r["category"] == category and int(r["seed"]) == seed for r in group)
            with (root/category/str(seed)/"summary.json").open() as f:
                meta = json.load(f)
            expected = dict(category=category, seed=seed, faiss_version="1.15.1", trace=True,
                            sample_seed=20261206, edge_seed=20261207, fraction=.5, caliper=.10,
                            efSearch=160, layer=0, per_group=400, higher_layers_unchanged=True, restored=True)
            if any(meta.get(key)!=value for key,value in expected.items()):
                raise ValueError(f"Unverified graph or inconsistent intervention: {category}/{seed}")
            keys = {(r["test_row"],r["rank"]) for r in group}
            if len(keys) != len(group):
                raise ValueError(f"Duplicate sampled recommendation slots: {category}/{seed}")
            slots = {g:sum(r["group"]==g for r in group) for g in GROUPS}
            if any(slots[g] != meta["groups"][g]["sampled_slots"] or not slots[g] for g in GROUPS):
                raise ValueError(f"Missing group or incomplete slot file: {category}/{seed}")
            audits.append(dict(category=category,seed=seed,rare_slots=slots["1-5"],nonrare_slots=slots["6+"],
                               traced_arm_queries=3*len(group),native_trace_checks=True,restored=meta["restored"],
                               graph_sha256=meta["hashes"]["hnsw.faiss"],rankings_sha256=meta["hashes"]["test_rankings.npz"],
                               faiss=meta["faiss_version"],seconds=meta["seconds"]["total"]))
            rows.extend(group)
    def values(key, convert):
        return np.array([convert(r[key]) for r in rows])
    cat = values("category", CATEGORIES.index)
    grp = values("group", GROUPS.index)
    seed = values("seed", int) - 42
    rank = values("rank", int) - 1
    assert np.all((rank >= 0) & (rank < 10))
    keys = ((cat * 2 + grp) * 3 + seed) * 10 + rank
    ncell = 4*2*3*10
    n = np.bincount(keys, minlength=ncell)
    assert np.all(n[keys] == values("stratum_sample", int))
    pop = np.zeros(ncell, dtype=int)
    pop[keys] = values("stratum_total", int)
    assert np.array_equal(pop[keys], values("stratum_total", int))
    # Each graph counts equally. Within graph and group the ten ranks have their
    # original slot frequencies, correcting the equal-size stratified sample.
    mass = pop.reshape(4,2,3,10)
    mass = (mass/mass.sum(axis=-1, keepdims=True)).reshape(-1)
    recovered = np.stack([values(a+"_recovered",flag) for a in ARMS],axis=1)
    visit = np.stack([values(a+"_visited_any",flag) for a in ARMS],axis=1)
    assert (visit >= recovered).all()
    matched = values("n_matched",int)
    degree = values("n_incoming",int)
    drawn = values("n_drawn",int)
    assert np.all((0 <= matched)&(matched<=drawn)&(drawn<=degree))
    losses = np.column_stack([recovered[:,1]-recovered[:,2],visit[:,1]-visit[:,2]])
    def ids(col):
        return np.unique(np.column_stack([cat, values(col,int)]),axis=0,return_inverse=True)[1].reshape(-1)
    uid, product = ids("user_id"),ids("target")
    def estimates(x, w):
        denom=np.bincount(keys,weights=w,minlength=ncell)
        denom[denom==0]=1
        means=np.array([np.bincount(keys,weights=w*y,minlength=ncell)/denom for y in x.T])
        return (means*mass).reshape(x.shape[1],4,2,3,10).sum(axis=-1).mean(axis=-1)
    metrics = np.column_stack([recovered,visit,losses,matched>0,matched/np.maximum(1,degree),
                               (visit[:,0]==0)&(recovered[:,0]==0), (visit[:,0]==1)&(recovered[:,0]==0)])
    est = estimates(metrics, np.ones(len(rows)))
    rng = np.random.default_rng(20261208)
    boot = np.empty((reps,2,4,2))
    for i in range(reps):
        # Independent positive user and product multipliers, shared across arms and model seeds.
        w = rng.exponential(size=uid.max()+1)[uid]*rng.exponential(size=product.max()+1)[product]
        boot[i] = estimates(losses, w)*100
    records, contrasts, transitions = [], [], []
    for c, scope in enumerate((*CATEGORIES, "All")):
        mask = np.ones(len(rows),dtype=bool) if scope=="All" else cat==c
        points = est.mean(axis=1) if scope=="All" else est[:,c,:]
        sims = boot.mean(axis=2) if scope=="All" else boot[:,:,c,:]
        for g,label in enumerate(GROUPS):
            pick=mask&(grp==g)
            lost = pick & (recovered[:,1]==1) & (recovered[:,2]==0)
            transitions.append(dict(scope=scope,group=label,slots=int(pick.sum()),
                baseline_vs_control_changed_recovery=int(np.count_nonzero(pick & (recovered[:,0]!=recovered[:,1]))),
                baseline_vs_control_changed_visit=int(np.count_nonzero(pick & (visit[:,0]!=visit[:,1]))),
                control_only_hits=int(lost.sum()),
                control_only_hits_not_visited_after_target_mask=int(np.count_nonzero(lost & (visit[:,2]==0))),
                control_only_hits_still_visited_after_target_mask=int(np.count_nonzero(lost & (visit[:,2]==1))),
                treatment_only_hits=int(np.count_nonzero(pick & (recovered[:,1]==0) & (recovered[:,2]==1))),
                baseline_missed=int(np.count_nonzero(pick & (recovered[:,0]==0))),
                baseline_missed_never_visited=int(np.count_nonzero(pick & (recovered[:,0]==0) & (visit[:,0]==0)))))
            ci = np.quantile(sims[:,:,g],[.025,.975],axis=0)
            if scope=="All":
                # Cross-category users cannot be linked. Simultaneous marginal
                # 98.75% intervals cover all four category effects at nominal 95%.
                ci = np.quantile(boot[:,:,:,g],[.00625,.99375],axis=0).mean(axis=2)
            p = points[:,g]
            records.append(dict(scope=scope,group=label,sample_slots=int(pick.sum()),graphs=int(12 if scope=="All" else 3),
                baseline_recovery=p[0],control_recovery=p[1],treatment_recovery=p[2],
                control_minus_treatment_pp=p[6]*100,ci_low_pp=ci[0,0],ci_high_pp=ci[1,0],
                baseline_visit=p[3],control_visit=p[4],treatment_visit=p[5],
                visit_loss_pp=p[7]*100,visit_ci_low_pp=ci[0,1],visit_ci_high_pp=ci[1,1],
                control_only=int(np.count_nonzero(pick & (losses[:,0]==1))),
                treatment_only=int(np.count_nonzero(pick & (losses[:,0]==-1))),
                distinct_users=len(np.unique(uid[pick])),distinct_products=len(np.unique(product[pick])),
                nonzero_mask_share=p[8],masked_edge_fraction=p[9],
                baseline_unseen_miss_rate=p[10],baseline_seen_miss_rate=p[11]))
        effect=points[6:8,0]-points[6:8,1]
        bounds=np.quantile(sims[:,:,0]-sims[:,:,1],[.025,.975],axis=0)
        if scope=="All":
            bounds=np.quantile(boot[:,:,:,0]-boot[:,:,:,1],[.00625,.99375],axis=0).mean(axis=2)
        contrasts.append(dict(scope=scope,rare_minus_common_loss_pp=100*effect[0],ci_low_pp=bounds[0,0],
                              ci_high_pp=bounds[1,0],rare_minus_common_visit_loss_pp=100*effect[1],
                              visit_ci_low_pp=bounds[0,1],visit_ci_high_pp=bounds[1,1],replicates=reps))
    write(out,"group_summary.csv",records)
    write(out,"group_contrast.csv",contrasts)
    write(out,"graphs.csv",audits)
    write(out,"transitions.csv",transitions)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replicates",type=int,default=2000)
    args=p.parse_args()
    aggregate(args.input,args.out,args.replicates)
