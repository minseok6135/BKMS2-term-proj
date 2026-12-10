"""Summarize paired path counts, frozen latency choices and measured test curves."""
import csv
from pathlib import Path
from statistics import NormalDist

import numpy as np
from search import CATEGORIES, SEEDS, check, csv_write

ROOT = Path("runs/fixed-reference-20261207")
OUT = Path("data/hybrid_path_latency")
ROUTES = ("base","shuffle","text")
ARMS = ("base","review","text","both")

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def path_summary():
    rows, transitions, intervals = [], [], []
    for cat in CATEGORIES:
        case_users, denom_panel, per_user = None, [], []
        for seed in SEEDS:
            folder = ROOT/cat/"runs/hybrid_path_latency"/cat/str(seed)
            with np.load(folder/"stages.npz") as z:
                rare, users = z["rare"], z["users"]
                if case_users is None:
                    case_users = users
                np.testing.assert_array_equal(case_users,users)
                stages = {arm:z[arm] for arm in ROUTES}
            denom_panel.append(rare.sum(1))
            per_user.append([v[:,:,[0,1,3]].sum(1) for v in stages.values()])
            for arm,v in stages.items():
                check(not v[~rare].any(), "Non-rare targets in summary")
                f,o,s,h,e = v.sum((0,1))
                rows.append(dict(category=cat,seed=seed,arm=arm,slots=rare.sum(),found=f,opened=o,
                                 scored=s,returned=h,entry=e))
            for arm in ("shuffle","text"):
                base = stages["base"]
                other = stages[arm]
                gain = ~base[:,:,3] & other[:,:,3]
                lost = base[:,:,3] & ~other[:,:,3]
                bfound,bopen,bscored = (base[:,:,k] for k in (0,1,2))
                no_source = gain & ~bfound & ~bscored
                unopened = gain & bfound & ~bopen & ~bscored
                only_scored = gain & bscored
                check(np.array_equal(gain,no_source|unopened|only_scored),"Incomplete gain stages")
                transitions.append(dict(category=cat,seed=seed,arm=arm,slots=rare.sum(),gained=gain.sum(),
                                        lost=lost.sum(),no_source=no_source.sum(),unopened=unopened.sum(),
                                        scored_before=only_scored.sum()))
        den = np.sum(denom_panel,0)
        base,shuffle,actual = np.sum(per_user,0)
        for control, comp in (("base",base),("shuffle",shuffle)):
            for j,stage in enumerate(("found","opened","returned")):
                diff = actual[:,j]-comp[:,j]
                rate = diff.sum()/den.sum()
                margin = NormalDist().inv_cdf(.975)*(diff-rate*den).std(ddof=1)*np.sqrt(len(den))/den.sum()
                intervals.append(dict(category=cat,control=control,stage=stage,change_pp=100*rate,
                                      low_pp=100*(rate-margin),high_pp=100*(rate+margin)))
    csv_write(OUT/"paths_by_seed.csv",rows)
    csv_write(OUT/"paired_transitions.csv",transitions)
    csv_write(OUT/"paired_intervals.csv",intervals)
    for arm in ROUTES:
        ratio = [[sum(r[k] for r in rows if r["arm"]==arm and r["category"]==cat)/
                  sum(r["slots"] for r in rows if r["arm"]==arm and r["category"]==cat)
                  for k in ("found","opened","scored","returned","entry")] for cat in CATEGORIES]
        print("path macro",arm,np.mean(ratio,axis=0)*100)
    for arm in ("shuffle","text"):
        print("transitions",arm,{k:sum(r[k] for r in transitions if r["arm"]==arm)
              for k in ("slots","gained","lost","no_source","unopened","scored_before")})

def time_summary():
    selected,curves,equal = [],[],[]
    for cat in CATEGORIES:
        for seed in SEEDS:
            folder = ROOT/cat/"runs/hybrid_path_latency"/cat/str(seed)
            rows = read(folder/"latency.csv")
            for rec in rows:
                rec.update(category=cat,seed=seed)
                (selected if rec["phase"]=="selected" else curves).append(rec)
            for arm in ARMS:
                pts = [r for r in rows if r["phase"]=="curve" and r["arm"]==arm]
                pts.sort(key=lambda r:float(r["p50_ms"]))
                t = np.array([float(r["p50_ms"]) for r in pts])
                budget = float(pts[0]["budget_ms"])
                check(t[0] <= budget <= t[-1], "Budget outside measured test curve")
                def interp(group):
                    ratios = [int(r[group+"_count"])/int(r[group+"_slots"]) for r in pts]
                    return np.interp(budget,t,ratios)*100
                equal.append(dict(category=cat,seed=seed,arm=arm,budget_ms=budget,
                                  rare_pct=interp("rare"),common_pct=interp("common")))
    csv_write(OUT/"selected_test.csv",selected)
    csv_write(OUT/"test_curves.csv",curves)
    csv_write(OUT/"equal_time_interpolation.csv",equal)
    for arm in ARMS:
        part=[r for r in selected if r["arm"]==arm]
        ratios = [float(r["p50_ms"])/float(r["budget_ms"]) for r in part]
        metrics = [np.mean([sum(int(r[g+"_count"]) for r in part if r["category"]==c)/
                            sum(int(r[g+"_slots"]) for r in part if r["category"]==c) for c in CATEGORIES])*100
                   for g in ("rare","common")]
        panel = [r for r in equal if r["arm"]==arm]
        print("selected",arm,"rare/common",metrics,"hits",sum(int(r["hits"]) for r in part)/3,
              "p50 median",np.median([float(r["p50_ms"]) for r in part]),"budget ratio median/range",
              np.median(ratios),min(ratios),max(ratios),"within",sum(x<=1 for x in ratios))
        print("interpolated",arm,np.mean([r["rare_pct"] for r in panel]),np.mean([r["common_pct"] for r in panel]))
    base = [r["rare_pct"] for r in equal if r["arm"]=="base"]
    txt = [r["rare_pct"] for r in equal if r["arm"]=="text"]
    print("equal time text minus base cases",np.subtract(txt,base))
    print("range budgets",min(r["budget_ms"] for r in equal),max(r["budget_ms"] for r in equal))

if __name__ == "__main__":
    import sys
    if sys.argv[1]=="path": path_summary()
    else: time_summary()
