"""Compare native HNSW top 10 under original and hybrid scores on the same index.

Requires the profiles and native library from hnsw_hybrid_search. Run from repo
root with the four category names in turn, then with 'summarize'. The original
and hybrid searches both filter seen IDs inside the native result heap.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import faiss
import numpy as np

from hnsw_hybrid_search import OUT, WORK, Search
from improve_hits import counts, read_csv
from search import CATEGORIES, SEEDS, K, NVALID, check, csv_write, get_inputs, save_arrays
from similar_reviewers import bootstrap

DEST = OUT/"direct"
ARMS = ("original", "hybrid")
FIELDS = ("rare_hits", "common_hits", "rare_slots")


def direct_search(signals):
    seen_mask = np.zeros(len(signals.rare), np.uint8)
    ids = np.empty(K, np.int64)
    scores = np.empty(K, np.float32)
    lookup = signals.lib.direct_hnsw_topk
    ptr = ct.c_void_p
    lookup.argtypes = [ptr, ptr, ct.c_int, *([ptr]*6), ct.c_float, ptr, ct.c_int, ptr, ptr]
    lookup.restype = ct.c_int

    def search(graph, query, hybrid, text_weight):
        size = lookup(int(graph.this),query.ctypes.data,int(hybrid),*signals.inputs,text_weight,
                      seen_mask.ctypes.data,K,ids.ctypes.data,scores.ctypes.data)
        check(size==K and ids.min()>=0 and ids.max()<len(signals.rare)
              and np.all(scores[:-1]>=scores[1:]), "Invalid native top ten")

    return search, seen_mask, ids, scores


def evaluate(cat):
    faiss.omp_set_num_threads(1)
    folder = WORK/cat
    _, degree = counts(folder, json.loads((folder/"split.json").read_text()))
    signals = Search(cat,degree)
    with np.load(folder/"cohort.npz") as cohort:
        np.testing.assert_array_equal(signals.users,cohort["users"])
    weight = float(read_csv(OUT/"selected.csv")[0]["weight"])
    search, seen_mask, ids, scores = direct_search(signals)

    rows = []
    for seed in SEEDS:
        _,_,vectors,queries,seen,truth,_ = get_inputs(WORK, cat, seed)
        graph = faiss.read_index(str(folder/str(seed)/"hnsw.faiss"))
        graph.hnsw.efSearch = 160
        arrays = {arm:np.zeros((len(queries)-NVALID,len(FIELDS)),np.int32) for arm in ARMS}
        for j,i in enumerate(range(NVALID,len(queries))):
            q, history = queries[i], seen[i]
            seen_mask[history] = 1
            if j % 1000 == 0:
                # With neutral signals, native heap, tie order, and scores must
                # reproduce the original Faiss search, including its unseen filter.
                search(graph,q,False,0.)
                raw_ids,raw_scores = ids.copy(),scores.copy()
                search(graph,q,True,0.)
                np.testing.assert_array_equal(ids,raw_ids)
                np.testing.assert_array_equal(scores,raw_scores)
            signals.set_profile(i)
            for arm in ARMS:
                search(graph,q,arm=="hybrid",weight)
                check(np.unique(ids).size==K and not seen_mask[ids].any(),"Invalid recommendation")
                rare = degree[ids]<=5
                hits = np.isin(ids, truth[i])
                arrays[arm][j] = ((hits & rare).sum(),(hits & ~rare).sum(),rare.sum())
                if arm=="hybrid" and j % 1000 == 0:
                    expected = vectors[ids] @ q + 32*signals.peer[ids]
                    for p,idx in enumerate(ids):
                        if rare[p]:
                            sl = slice(signals.ip[idx],signals.ip[idx+1])
                            cosine = signals.iv[sl] @ signals.profile[signals.ii[sl]]
                            expected[p] += weight*cosine
                    np.testing.assert_allclose(scores,expected,rtol=1e-5,atol=1e-5)
            signals.clear_profile(i)
            seen_mask[history] = 0
        for arm,arr in arrays.items():
            rows.append(dict(category=cat,seed=seed,arm=arm,users=len(arr),
                             **dict(zip(FIELDS,arr.sum(0).tolist(),strict=True))))
        save_arrays(DEST/f"paired_{cat}_{seed}.npz",users=signals.users[NVALID:],**arrays)
        print(cat,seed,flush=True)
    csv_write(DEST/f"test_{cat}.csv",rows)


def summarize():
    rows=[r for cat in CATEGORIES for r in read_csv(DEST/f"test_{cat}.csv")]
    output=[]
    for scope in (*CATEGORIES,"All"):
        for arm in ARMS:
            sub=[r for r in rows if r["arm"]==arm and (scope=="All" or r["category"]==scope)]
            check(len(sub)==len(SEEDS)*(len(CATEGORIES) if scope=="All" else 1),"Missing runs")
            stats={key:sum(int(r[key]) for r in sub)/len(SEEDS) for key in ("users",*FIELDS)}
            slots = stats["users"]*K
            hits = stats["rare_hits"]+stats["common_hits"]
            output.append(dict(scope=scope,arm=arm,**stats,total_hits=hits,precision10=hits/slots,
                               rare_share=stats["rare_slots"]/slots))
    csv_write(Path("data/hnsw_direct_top10.csv"),output)
    differences=[]
    for cat in CATEGORIES:
        parts=[]
        for seed in SEEDS:
            with np.load(DEST/f"paired_{cat}_{seed}.npz") as f:
                parts.append(f["hybrid"]-f["original"])
        differences.append(np.mean(parts,axis=0))
    rng=np.random.default_rng(20261207)
    intervals=[]
    for metric,columns in (("rare_hits",[0]),("common_hits",[1]),("total_hits",[0,1])):
        diffs=[d[:,columns].sum(1) for d in differences]
        lo,hi=bootstrap(diffs,rng)
        intervals.append(dict(metric=metric,change=sum(d.sum() for d in diffs),ci95_low=lo,ci95_high=hi))
    csv_write(DEST/"intervals.csv",intervals)
    print(output[-2:], intervals,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=(*CATEGORIES,"summarize"))
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    if args.stage=="summarize":
        summarize()
    else:
        evaluate(args.stage)
