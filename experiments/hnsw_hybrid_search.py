"""Compare routing by BPR versus routing by BPR + reviewer votes + rare product text.

Both arms recommend exclusively from level-zero graph candidates. They apply the same
hybrid final score, seen filter and previously frozen rare quota per user. Text is the
cosine of the full training TF-IDF item vector and past-product profile (rare items only).
From the repository root, run 'python experiments/native/build_hnsw.py FAISS_SOURCE'
with the Faiss v1.15.1 source tree to build the extensions. Run 'prepare' per
category, 'validation' per category, 'select', 'test' per category, then 'summarize'.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import faiss
import numpy as np

from dual_group_reviewers import read_candidates
from improve_hits import counts, read_csv
from rare_product_text import WORK, PEERS, DUAL, product_text_profiles
from search import CATEGORIES, SEEDS, K, NVALID, check, csv_write, get_inputs, save_arrays
from similar_reviewers import bootstrap

OUT = Path("runs/hnsw_hybrid_search")
WEIGHTS = (4., 16., 32.)
METRICS = ("rare_hits","common_hits","rare_targets_visited","common_targets_visited","visited","budget_widened")
ARMS = ("rerank", "during")


def prepare(cat):
    product,profile,users,*_ = product_text_profiles(cat)
    folder = OUT/cat
    folder.mkdir(exist_ok=True,parents=True)
    for name,matrix in (("items",product),("profiles",profile)):
        matrix.sort_indices()
        for field,values in (("ptr",matrix.indptr),("terms",matrix.indices),("values",matrix.data)):
            np.save(folder/f"{name}_{field}.npy",values)
    np.save(folder/"users.npy",users)


class Search:
    def __init__(self,cat,degree):
        folder = OUT/cat
        def mapped(name):
            return np.load(folder/f"{name}.npy",mmap_mode="r")
        self.users = mapped("users")
        self.rp,self.ri,self.rv = read_candidates(PEERS/f"candidates_{cat}.npz",self.users)
        self.cp,self.ci,votes = read_candidates(DUAL/f"{cat}_common.npz",self.users)
        self.cv = votes[:,1]
        self.pp,self.pi,self.pv = (mapped("profiles_"+k) for k in ("ptr","terms","values"))
        self.ip,self.ii,self.iv = (mapped("items_"+k) for k in ("ptr","terms","values"))
        self.profile = np.zeros(int(self.ii.max())+1,np.float32)
        self.peer = np.zeros(len(degree),np.float32)
        self.rare = np.asarray(degree<=5,np.uint8)
        self.ids = np.empty(len(degree),np.int32)
        self.scores = np.empty(len(degree),np.float32)
        self.cosines = np.empty_like(self.scores)
        check(faiss.__version__=="1.15.1" and self.ip.size==len(degree)+1,"Wrong catalog or Faiss")
        check(self.rare[self.ri].all() and not self.rare[self.ci].any(), "Wrong peer groups")
        self.lib = ct.CDLL(str((OUT/"route.so").resolve()))
        self.run = self.lib.hybrid_search
        ptr = ct.c_void_p
        self.run.argtypes = [ptr,ptr,ct.c_int,*([ptr]*6),ct.c_float,ptr,ptr,ptr,ct.c_int]
        self.run.restype = ct.c_int
        self.inputs = [a.ctypes.data for a in (self.ip,self.ii,self.iv,self.profile,self.rare,self.peer)]
        self.outputs = [a.ctypes.data for a in (self.ids,self.scores,self.cosines)]

    def user_slices(self,i):
        return tuple(slice(p[i],p[i+1]) for p in (self.pp,self.rp,self.cp))

    def set_profile(self,i):
        p,r,c = self.user_slices(i)
        self.profile[self.pi[p]] = self.pv[p]
        self.peer[self.ri[r]] = self.rv[r]
        self.peer[self.ci[c]] = self.cv[c]

    def clear_profile(self,i):
        p,r,c = self.user_slices(i)
        self.profile[self.pi[p]] = 0
        self.peer[self.ri[r]] = 0
        self.peer[self.ci[c]] = 0

    def search(self,graph,q,routing,w):
        n = self.run(int(graph.this),q.ctypes.data,int(routing),*self.inputs,w,*self.outputs,len(self.ids))
        check(0<n<=len(self.ids),"Invalid search trace")
        return self.ids[:n],self.scores[:n],self.cosines[:n]


def top(ids,scores,n):
    if n==0:
        return ids[:0]
    check(len(ids)>=n,"Cannot fill a group quota from searched products")
    cutoff = np.partition(scores,len(scores)-n)[len(scores)-n]
    better = ids[scores>cutoff]
    tied = np.sort(ids[scores==cutoff])
    return np.r_[better,tied[:n-len(better)]]


def evaluate(cat,stage):
    faiss.omp_set_num_threads(1)
    folder = WORK/cat
    _,degree = counts(folder,json.loads((folder/"split.json").read_text()))
    runner = Search(cat,degree)
    test = stage=="test"
    weights = [float(read_csv(OUT/"selected.csv")[0]["weight"])] if test else WEIGHTS
    with np.load(folder/"cohort.npz") as c:
        np.testing.assert_array_equal(runner.users,c["users"])
    rows = []
    for seed in SEEDS:
        _,_,_,q,seen,truth,_ = get_inputs(WORK,cat,seed)
        graph = faiss.read_index(str(folder/str(seed)/"hnsw.faiss"))
        graph.hnsw.efSearch=160
        path = f"test_{cat}_{seed}.npz" if test else f"allocation_validation_{cat}_{seed}.npz"
        with np.load(DUAL/path) as f:
            quota = f["quota"]
            if test:
                np.testing.assert_array_equal(f["users"],runner.users[NVALID:])
        part = range(NVALID,len(q)) if test else range(NVALID)
        assert len(part)==len(quota)
        results = {(arm,w):np.zeros((len(part),len(METRICS)),np.int32)
                   for arm in (ARMS if test else ARMS[:1]) for w in weights}
        for j,i in enumerate(part):
            graph.hnsw.efSearch = 160
            # Check native baseline equivalence including upper levels, queue and distance arithmetic.
            if j%1000==0:
                ids,raw,_ = runner.search(graph,q[i],False,0.)
                ref_ids = ids.copy()
                ref_score = raw.copy()
                assert len(ref_ids)==len(np.unique(ref_ids))
                expected = graph.search(q[i:i+1],K)[1][0]
                np.testing.assert_array_equal(np.sort(top(ids,raw,K)),np.sort(expected))
                ids,raw,_ = runner.search(graph,q[i],True,0.)
                np.testing.assert_array_equal(ids,ref_ids)
                np.testing.assert_array_equal(raw,ref_score)
            runner.set_profile(i)
            future = truth[i][truth[i]>=0]
            future_rare = degree[future]<=5
            # Some original queries only reach a few rare products. If either arm
            # cannot fill its frozen quota, widen *both* routes equally for this user.
            ef = 160
            while True:
                pools = {}
                for arm in (ARMS if test else ARMS[:1]):
                    during = arm=="during"
                    graph.hnsw.efSearch = ef
                    ids,scores,cosines = runner.search(graph,q[i],during,weights[0])
                    visited = len(ids)
                    covered = np.isin(future,ids)
                    keep = ~np.isin(ids,seen[i])
                    ids,score = ids[keep],scores[keep]
                    rare = degree[ids]<=5
                    nr = np.count_nonzero(rare)
                    if nr<quota[j] or len(ids)-nr<K-quota[j]:
                        break
                    cos = None
                    if not during:
                        score += 32*runner.peer[ids]
                        cos = cosines[keep]
                    pools[arm] = (ids,score,cos,rare,covered,visited)
                if len(pools)==(len(ARMS) if test else 1):
                    break
                check(ef<32768,"Cannot fill original quota within maximum search breadth")
                ef *= 2
            for arm,(ids,score,cos,rare,covered,visited) in pools.items():
                for w in weights:
                    final = score if arm=="during" else score+w*cos
                    r = top(ids[rare],final[rare],quota[j])
                    c = top(ids[~rare],final[~rare],K-quota[j])
                    results[arm,w][j] = (np.isin(r,future).sum(),np.isin(c,future).sum(),
                            covered[future_rare].sum(),covered[~future_rare].sum(),visited,int(ef>160))
            runner.clear_profile(i)
        for (arm,w),arr in results.items():
            rows.append(dict(category=cat,seed=seed,arm=arm,weight=w,users=len(part),
                        **dict(zip(METRICS,arr.sum(0).tolist(),strict=True))))
        if test:
            save_arrays(OUT/f"paired_{cat}_{seed}.npz",users=runner.users[part],quota=quota,
                        **{arm:results[arm,weights[0]] for arm in ARMS})
        print(cat,stage,seed,flush=True)
    csv_write(OUT/f"{stage}_{cat}.csv",rows)


def select():
    rows = [r for cat in CATEGORIES for r in read_csv(OUT/f"validation_{cat}.csv")]
    scores = {w:sum(int(r["rare_hits"]) for r in rows if float(r["weight"])==w) for w in WEIGHTS}
    assert len(rows)==len(CATEGORIES)*len(SEEDS)*len(WEIGHTS)
    chosen = max(WEIGHTS,key=scores.get)
    csv_write(OUT/"selected.csv",[dict(weight=chosen,validation_rerank_rare_hits=scores[chosen])])
    print("Validation rare hits, rerank-only control:",scores,"chosen",chosen,flush=True)


def summarize():
    rows = [r for cat in CATEGORIES for r in read_csv(OUT/f"test_{cat}.csv")]
    output=[]
    for scope in (*CATEGORIES,"All"):
        for arm in ARMS:
            sub=[r for r in rows if r["arm"]==arm and (scope=="All" or r["category"]==scope)]
            assert len(sub)==len(SEEDS)*(len(CATEGORIES) if scope=="All" else 1)
            means={m:sum(int(r[m]) for r in sub)/len(SEEDS) for m in ("users",*METRICS)}
            users=means["users"]
            visits=means.pop("visited")/users
            hits=means["rare_hits"]+means["common_hits"]
            output.append(dict(scope=scope,arm=arm,**means,total_hits=hits,precision10=hits/(K*users),
                               candidates_per_user=visits,text_weight=sub[0]["weight"]))
    csv_write(Path("data/hnsw_hybrid_search.csv"),output)
    deltas=[]
    for cat in CATEGORIES:
        paired=[]
        for seed in SEEDS:
            with np.load(OUT/f"paired_{cat}_{seed}.npz") as f:
                paired.append(f["during"]-f["rerank"])
        deltas.append(np.mean(paired,axis=0))
    rng=np.random.default_rng(20261207)
    intervals=[]
    for name,cols in (("rare_hits",[0]),("common_hits",[1]),("total_hits",[0,1])):
        diffs=[d[:,cols].sum(1) for d in deltas]
        lo,hi=bootstrap(diffs,rng)
        intervals.append(dict(metric=name,change=sum(d.sum() for d in diffs),ci95_low=lo,ci95_high=hi))
    csv_write(OUT/"paired_intervals.csv",intervals)
    print(output[-2:], intervals,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","validation","select","test","summarize"))
    parser.add_argument("category",nargs="?",choices=CATEGORIES)
    args=parser.parse_args()
    if args.stage in ("prepare","validation","test") and args.category is None:
        parser.error("category is required")
    if args.stage=="prepare":
        prepare(args.category)
    elif args.stage=="select":
        select()
    elif args.stage=="summarize":
        summarize()
    else:
        evaluate(args.category,args.stage)
