"""Publish aggregate counts and paired recovery effects; keep item IDs local."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import CATEGORIES, SEEDS, check, csv_write


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stage_rates(r):
    def n(key):
        return float(r[key])
    proposals = n("forward") + n("reverse")
    adopted = n("adopted_f") + n("adopted_r")
    return dict(proposals_per_item=proposals/n("weight"), forward_proposals_per_item=n("forward")/n("weight"),
                reverse_proposals_per_item=n("reverse")/n("weight"), forward_adoption=n("adopted_f")/n("forward"),
                reverse_adoption=n("adopted_r")/n("reverse"), overall_adoption=adopted/proposals,
                survival_50k=1-n("lost_by_horizon")/n("eligible"),
                final_incoming_per_item=n("final")/n("weight"),
                evicted_similarity=n("lost_score")/n("score_pairs"),
                same_source_kept_similarity=n("retained_score")/n("score_pairs"))


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=True)
    all_slots, stage, graphs = [], [], []
    original = {(r["category"], int(r["seed"]), r["reviewers"]): r for r in
                read(Path(__file__).resolve().parents[3]/"data"/"hnsw_indegree.csv")}
    for cat in CATEGORIES:
        for seed in SEEDS:
            case = root/cat/str(seed)
            with (case/"build.json").open() as f:
                graphs.append(json.load(f))
            rows = read(case/"queries.csv")
            check(len(rows) == 800, "Missing intervention slots")
            all_slots.extend(rows)
            for r in read(case/"construction.csv"):
                ref = original[cat,seed,r["group"]]
                if r["population"] == "catalog":
                    denom, old_mean = int(ref["group_catalog_n"]), float(ref["group_catalog_mean_in"])
                else:
                    denom = int(ref["all_slots"])
                    old_mean = int(ref["all_incoming_sum"])/denom
                check(int(r["weight"]) == denom, "Population sizes differ from the submitted study")
                gap = abs(int(r["final"])/denom-old_mean)
                key = "max_abs_mean_indegree_delta_vs_report_"+r["population"]
                graphs[-1][key] = max(gap, graphs[-1].get(key,0))
                stage.append(dict(category=cat, seed=seed, population=r["population"], group=r["group"], **stage_rates(r)))
    csv_write(out/"build_validation.csv", graphs)
    csv_write(out/"construction_by_graph.csv", stage)
    averages = []
    for scope in ("All", *CATEGORIES):
        for pop in ("catalog", "exact_slots"):
            for group in ("1-5", "6+"):
                rr = [r for r in stage if r["population"] == pop and r["group"] == group
                      and scope in ("All", r["category"])]
                averages.append(dict(scope=scope,population=pop,group=group,graphs=len(rr),
                                     **{m:np.mean([r[m] for r in rr]) for m in stage_rates_keys(rr[0])}))
    csv_write(out/"construction_summary.csv", averages)

    def values(key, convert=int):
        return np.array([convert(r[key]) for r in all_slots])
    cat = values("category", CATEGORIES.index)
    seed = values("seed")-42
    group = values("group", ("1-5", "6+").index)
    rank = values("rank")-1
    weight = values("weight", float)
    cell = ((cat*3+seed)*2+group)*10+rank
    pop = np.zeros(240)
    pop[cell] = values("stratum_total")
    mass = pop.reshape(4,3,2,10)
    mass = mass/mass.sum(axis=-1, keepdims=True)
    baseline, target, control = [values(k) for k in ("baseline","restore_target","restore_control")]
    outcome = target - control
    eligible = values("restored_edges") > 0
    bridge = values("degree_swap_target") >= 0
    audit = []
    routes = values("route", str)
    for scope in ("All", *CATEGORIES):
        for label, g in (("1-5",0),("6+",1)):
            ix = (group == g) & ((cat == CATEGORIES.index(scope)) if scope in CATEGORIES else True)
            missed = ix & (baseline == 0)
            applied = ix & bridge
            both = ix & eligible
            audit.append(dict(scope=scope,group=label,sampled=int(ix.sum()),baseline_misses=int(missed.sum()),
                              no_incoming=int((missed & (routes=="no_incoming")).sum()),
                              no_predecessor_scored=int((missed & (routes=="no_predecessor_scored")).sum()),
                              predecessor_scored_unexpanded=int((missed & (routes=="predecessor_scored_unexpanded")).sum()),
                              scored_still_missed=int((missed & (routes=="scored")).sum()),
                              ef480_recovered_from_misses=int(values("wide")[missed].sum()),
                              degree_swaps=int(applied.sum()),degree_swap_target_hits=int(values("degree_swap_target")[applied].sum()),
                              degree_swap_control_hits=int(values("degree_swap_control")[applied].sum()),
                              natural_restore_eligible=int(both.sum()),mean_edges_if_eligible=values("restored_edges")[both].mean(),
                              restored_only_hits=int(np.sum(ix & (outcome==1))),
                              placebo_only_hits=int(np.sum(ix & (outcome==-1)))))
    csv_write(out/"search_counts.csv", audit)
    def graph_means(v, w):
        counts = np.bincount(cell, weights=w, minlength=240)
        sums = np.bincount(cell, weights=v*w, minlength=240)
        return ((sums/np.maximum(counts, 1e-20)).reshape(4,3,2,10)*mass).sum(axis=3).mean(axis=1)
    def clusters(key):
        return np.unique(np.column_stack((cat, values(key))),axis=0,return_inverse=True)[1].reshape(-1)
    users, products = clusters("test_row"), clusters("target")
    rng = np.random.default_rng(20261209)
    boots = []
    for _ in range(2000):
        # Same user and same product keep their weights across graph seeds.
        w = rng.exponential(size=users.max()+1)[users] * rng.exponential(size=products.max()+1)[products]
        boots.append(graph_means(outcome, w))
    boots = np.array(boots)
    effects = []
    for scope in ("All", *CATEGORIES):
        cats = list(range(4)) if scope=="All" else [CATEGORIES.index(scope)]
        for label, g in (("1-5",0),("6+",1),("rare_minus_common",2)):
            def groups(x):
                return x[...,g] if g < 2 else x[...,0]-x[...,1]
            def estimate(v):
                return groups(graph_means(v, np.ones_like(weight)))[cats].mean()
            # Simultaneous category intervals allow overlapping identities across categories.
            q = [.00625,.99375] if scope=="All" else [.025,.975]
            low,high = np.quantile(groups(boots)[:,cats], q, axis=0).mean(axis=1)
            effects.append(dict(scope=scope,group=label,baseline=estimate(baseline),restored=estimate(target),
                                placebo=estimate(control),paired_effect_pp=100*estimate(outcome),
                                lo95_pp=100*low,hi95_pp=100*high,eligible_fraction=estimate(eligible)))
    csv_write(out/"restoration_effects.csv", effects)


def stage_rates_keys(row):
    return [k for k in row if k not in ("category","seed","population","group")]


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    summarize(args.root, args.out)
