"""Audit incoming base-layer HNSW links on the original filtered efSearch=160 Exact slots.

Run under the archived Faiss/NumPy environment, saving stdout as hnsw_indegree.csv.
Incoming counts are distinct other source vertices whose level-0 neighbor list contains
the item. Slots repeat when the same recommended item occurs across users. Source
artifacts are read only. The CSV enumerates no users or product IDs.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import faiss
import numpy as np


CATEGORIES = ("Health_and_Household","Toys_and_Games","Patio_Lawn_and_Garden","Arts_Crafts_and_Sewing")
SEEDS = (42,43,44)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(2**20),b""):
            h.update(data)
    return h.hexdigest()


def incoming(index):
    graph = index.hnsw
    n = index.ntotal
    levels = faiss.vector_to_array(graph.levels)
    offsets = faiss.vector_to_array(graph.offsets).astype(np.int64)
    cumulative = faiss.vector_to_array(graph.cum_nneighbor_per_level)
    stored = faiss.vector_to_array(graph.neighbors)
    assert levels.shape==(n,) and offsets.shape==(n+1,) and offsets[0]==0 and offsets[-1]==len(stored)
    assert levels.min()>=1 and levels.max()<len(cumulative) and cumulative[0]==0
    assert np.array_equal(np.diff(offsets),cumulative[levels]) and graph.nb_neighbors(0)==64
    width = int(cumulative[1])
    assert width==graph.nb_neighbors(0)
    positions = np.arange(width)
    degree = np.zeros(n,dtype=np.int64)
    total = self_links = repeated = outdegree_sum = padded = 0
    for start in range(0,n,8192):
        end = min(n,start+8192)
        neighbors = stored[offsets[start:end,None]+positions]
        assert np.all((neighbors>=-1)&(neighbors<n))
        valid = neighbors>=0
        # Faiss ends at the first sentinel within a neighbor list.
        assert not np.any((~valid[:,:-1])&valid[:,1:]), "Noncontiguous sentinel padding"
        total += int(valid.sum())
        padded += int((~valid).sum())
        self_mask = neighbors==np.arange(start,end)[:,None]
        self_links += int(self_mask.sum())
        neighbors[self_mask]=-1
        neighbors.sort(axis=1)
        keep=neighbors>=0
        duplicate=(neighbors[:,1:]==neighbors[:,:-1])&keep[:,1:]
        repeated += int(duplicate.sum())
        keep[:,1:] &= ~duplicate
        endpoints=neighbors[keep]
        outdegree_sum+=int(keep.sum(axis=1).sum())
        degree+=np.bincount(endpoints,minlength=n)
    assert total+padded==n*width
    assert int(degree.sum())==outdegree_sum==total-self_links-repeated
    return degree,dict(catalog_vertices=n,level0_capacity_per_vertex=width,stored_links=total,
                       self_links=self_links,duplicate_nonself_links=repeated,distinct_directed_links=outdegree_sum,
                       sentinel_slots=padded)


def measure(work,search):
    faiss.omp_set_num_threads(1)
    all_rows=[]
    for cat in CATEGORIES:
        src=work/cat
        split=json.loads((src/"split.json").read_text())
        assert split["category"]==cat and split["history_policy"]=="all"
        catalog=split["train_items"]
        assert digest(src/"items.i32")==split["split_sha256"]["items.i32"]
        freq=np.bincount(np.memmap(src/"items.i32",dtype=np.int32,mode="r"),minlength=catalog)
        assert len(freq)==catalog and freq.min()>=1 and freq.sum()==split["train_interactions"]
        for seed in SEEDS:
            folder=search/cat/str(seed)
            build=json.loads((folder/"legacy.json").read_text())
            bench=json.loads((folder/"benchmark.json").read_text())
            assert bench["category"]==build["category"]==cat and bench["seed"]==build["seed"]==seed
            assert bench["cohort_sha256"]==build["cohort_sha256"]==split["split_sha256"]["cohort.npz"]
            assert build["M"]==32 and build["efConstruction"]==40 and build["efSearch"]==160
            file=folder/"hnsw.faiss"
            assert digest(file)==build["graph_sha256"]
            index=faiss.read_index(str(file))
            assert index.ntotal==catalog and index.metric_type==faiss.METRIC_INNER_PRODUCT
            deg,stats=incoming(index)
            del index
            with np.load(folder/"test_rankings.npz") as arr:
                exact,ann=arr["filtered_exact"],arr["filtered_160"]
            for x in (exact,ann):
                assert (x.shape==(8000,10) and x.min()>=0 and x.max()<catalog and
                        not np.any(np.diff(np.sort(x,axis=1),axis=1)==0))
            found=(exact[:,:,None]==ann[:,None,:]).any(axis=2)
            with (folder/"test.csv").open() as f:
                benchrow=next(r for r in csv.DictReader(f) if int(r["efSearch"])==160)
            assert np.isclose(float(benchrow["test_filtered_overlap"]),found.mean(),rtol=1e-12)
            for group,in_group in (("1-5",freq<=5),("6+",freq>=6)):
                slots=in_group[exact]
                links=deg[exact]
                row=dict(category=cat,seed=seed,reviewers=group,efSearch=160,protocol="filtered",
                         group_catalog_n=int(in_group.sum()),group_catalog_mean_in=float(np.mean(deg[in_group])),
                         exact_unique_items=int(np.unique(exact[slots]).size))
                for name,mask in (("all",slots),("recovered",slots&found),("missed",slots&~found)):
                    count=int(mask.sum())
                    row[name+"_slots"]=count
                    row[name+"_incoming_sum"]=int(links[mask].sum())
                    row[name+"_mean_in"]=float(links[mask].mean()) if count else None
                assert row["all_slots"]==row["recovered_slots"]+row["missed_slots"]
                assert row["all_incoming_sum"]==row["recovered_incoming_sum"]+row["missed_incoming_sum"]
                all_rows.append(dict(**row,**stats,faiss_version=faiss.__version__,graph_sha256=build["graph_sha256"]))
            print(cat,seed,stats["distinct_directed_links"],file=sys.stderr,flush=True)
    return all_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--search",type=Path,required=True)
    args=parser.parse_args()
    rows=measure(args.work,args.search)
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__=="__main__":
    main()
