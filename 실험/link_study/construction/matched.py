"""Compare groups at a common Exact rank, insertion-time band and top-layer status."""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np

from run import CATEGORIES, SEEDS, STATS, check, csv_write


def one(work, root, cat, seed):
    folder = work/cat
    path = root/cat/str(seed)
    meta = json.loads((path/"build.json").read_text())
    split = json.loads((folder/"split.json").read_text())
    n = meta["ntotal"]
    degree = np.bincount(np.memmap(folder/"items.i32",np.int32,"r"), minlength=n)
    archive = folder/str(seed)/"hnsw.faiss"
    graph = faiss.read_index(str(archive if meta["matching_archived_adjacency"] else path/"rebuilt.faiss"))
    levels = faiss.vector_to_array(graph.hnsw.levels)
    with np.load(folder/str(seed)/"rankings.npz") as f:
        exact = f["exact"][split["validation"]["users"]:]
    stats = np.memmap(path/"stages.bin",dtype=STATS,mode="r")
    # A 5%-wide insertion band, rank 1..10, and base-only vs. multi-level.
    bins = (np.minimum(19, (stats["born"][exact].astype(np.int64)-1)*20//n)*2 + (levels[exact]>1))*10+np.arange(10)
    groups = [degree[exact]<=5, degree[exact]>5]
    keys = [bins[g] for g in groups]
    counts = np.array([np.bincount(k,minlength=400) for k in keys])
    shared = np.all(counts>0,axis=0)
    mass = (counts/counts.sum(axis=1,keepdims=True)).mean(axis=0)*shared
    mass /= mass.sum()
    rows = []
    for label, group, key, count in zip(("1-5","6+"),groups,keys,counts,strict=True):
        weights = mass[key]/count[key]
        target = exact[group]
        def mean(field):
            return weights @ stats[field][target]
        proposed = mean("forward")+mean("reverse")
        taken = mean("adopted_f")+mean("adopted_r")
        check(np.isclose(weights.sum(),1), "Standardization weights must sum to one")
        rows.append(dict(category=cat,seed=seed,group=label,overlap_fraction=count[shared].sum()/count.sum(),
                         proposals_per_item=proposed,forward_proposals_per_item=mean("forward"),
                         reverse_proposals_per_item=mean("reverse"),overall_adoption=taken/proposed,
                         survival_50k=1-mean("lost_by_horizon")/mean("eligible"),
                         final_incoming_per_item=taken-mean("evicted")))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    rows=[]
    for cat in CATEGORIES:
        for seed in SEEDS:
            rows.extend(one(args.work,args.root,cat,seed))
    csv_write(args.output,rows)
