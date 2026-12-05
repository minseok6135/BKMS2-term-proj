"""Summarize filtered efSearch=160 Exact-slot recovery by training reviewer count.

Aggregate from the fitted models and the fixed-breadth search outputs.
"""
import csv
import hashlib
import json
from pathlib import Path


CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
SEEDS = (42,43,44)
BINS = ((1,1), (2,2), (3,3), (4,5), (6,10), (11,20), (21,None))
THRESHOLDS = (1,3,5,10)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def valid_lists(arr, catalog):
    import numpy as np
    return (arr.shape==(8000,10) and np.issubdtype(arr.dtype,np.integer)
            and arr.min()>=0 and arr.max()<catalog and np.all(np.diff(np.sort(arr,axis=-1),axis=-1)>0))


def category_data(cat, work, search):
    import numpy as np
    folder=work/cat
    meta=json.loads((folder/"split.json").read_text())
    ipath=folder/"items.i32"
    assert meta["category"]==cat and meta["history_policy"]=="all" and meta["test"]["users"]==8000
    assert sha(ipath)==meta["split_sha256"]["items.i32"]
    training=np.memmap(ipath,mode="r",dtype="int32")
    assert len(training)==meta["train_interactions"]
    degrees=np.bincount(training,minlength=meta["train_items"])
    assert len(degrees)==meta["train_items"] and degrees.min()>=1
    exact_ids, recovered=[],[]
    for seed in SEEDS:
        case=search/cat/str(seed)
        bm=json.loads((case/"benchmark.json").read_text())
        assert bm["category"]==cat and bm["seed"]==seed and bm["cohort_sha256"]==meta["split_sha256"]["cohort.npz"]
        with np.load(case/"test_rankings.npz",allow_pickle=False) as arr:
            ex=arr["filtered_exact"]
            ann=arr["filtered_160"]
        assert valid_lists(ex,len(degrees)) and valid_lists(ann,len(degrees))
        found=(ex[:,:,None]==ann[:,None,:]).any(axis=2)
        with (case/"test.csv").open() as f:
            row=next(r for r in csv.DictReader(f) if int(r["efSearch"])==160)
        assert np.isclose(found.mean(),float(row["test_filtered_overlap"]),atol=1e-10)
        exact_ids.append(ex); recovered.append(found)
    return degrees,np.stack(exact_ids),np.stack(recovered)


def summarize(cat, degree, ex, found):
    import numpy as np
    names=[*SEEDS,"pooled"]
    detail=[]
    sensitivity=[]
    ranks=[]
    for i,seed in enumerate(names):
        ids=ex if seed=="pooled" else ex[i:i+1]
        hit=found if seed=="pooled" else found[i:i+1]
        d=degree[ids]
        k=d.shape[-1]
        for lo,hi in BINS:
            label=str(lo)+"+" if hi is None else str(lo) if hi==lo else f"{lo}-{hi}"
            mask=(d>=lo) if hi is None else (d>=lo)&(d<=hi)
            catalog=(degree>=lo) if hi is None else (degree>=lo)&(degree<=hi)
            denom,numer=mask.sum(axis=(0,1)),(mask&hit).sum(axis=(0,1))
            assert denom.sum()>0
            detail.append(dict(category=cat,seed=seed,reviewers=label,catalog_items=int(catalog.sum()),
                exact_slots=int(denom.sum()),recovered_slots=int(numer.sum()),recovery=float(numer.sum()/denom.sum()),
                distinct_exact_items=int(np.unique(ids[mask]).size),
                equal_rank_recovery=float(np.mean(numer/denom)) if denom.min()>0 else None))
            if seed=="pooled":
                for r in range(k):
                    ranks.append(dict(category=cat,seed=seed,reviewers=label,exact_rank=r+1,exact_slots=int(denom[r]),
                                      recovered_slots=int(numer[r]),recovery=float(numer[r]/denom[r]) if denom[r] else None))
        for t in THRESHOLDS:
            rows={}
            contrasts=[]
            standardized=[]
            for label,mask in (("lower",d<=t),("higher",d>t)):
                hits=(mask&hit).sum(axis=(0,2))
                slots=mask.sum(axis=(0,2))
                rate=hits.sum()/slots.sum()
                rank_hits=(mask&hit).sum(axis=(0,1))
                rank_slots=mask.sum(axis=(0,1))
                assert rank_slots.min()>0
                standardized.append(float(np.mean(rank_hits/rank_slots)))
                # A single influence vector per test user combines all selected model seeds.
                contrasts.append((hits-rate*slots)/slots.mean())
                rows.update({f"{label}_slots":int(slots.sum()),f"{label}_recovered":int(hits.sum()),
                             f"{label}_recovery":float(rate),f"{label}_equal_rank_recovery":standardized[-1]})
            diff=rows["lower_recovery"]-rows["higher_recovery"]
            se=float((contrasts[0]-contrasts[1]).std(ddof=1)/np.sqrt(ids.shape[1]))
            sensitivity.append(dict(category=cat,seed=seed,cutoff=t,**rows,lower_minus_higher=diff,
                equal_rank_lower_minus_higher=standardized[0]-standardized[1],
                user_cluster_se=se,ci95_low=diff-1.959963984540054*se,ci95_high=diff+1.959963984540054*se))
    return detail,sensitivity,ranks


def run(work, search, out):
    tables = {"detail": [], "thresholds": [], "rank": []}
    for category in CATEGORIES:
        rows = summarize(category, *category_data(category, work, search))
        for key, data in zip(tables, rows, strict=True):
            tables[key].extend(data)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        path = out / f"reviewer_degree_{name}.csv"
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
        tmp.replace(path)
