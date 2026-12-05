"""Relate incoming level-0 HNSW links to recovery of filtered Exact top-10 slots at efSearch=160.

Rates are fractions; gaps, standard errors, and intervals are percentage points (6+ minus 1–5).
Common-support weights pool slots of both groups in each category × seed × Exact rank.
Rank standardization gives each supported seed × rank equal weight and categories equal weight overall.
The companion rank-only-on-support estimate uses the very same slots as the joint adjustment.
Uncertainty within each category clusters all slots and seeds of a test user, includes estimated
pooled bin weights, and conditions on the trained models and selected support. Overall intervals
are omitted because person identity across categories cannot be established from these artifacts.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import faiss


CATEGORIES = ("Health_and_Household","Toys_and_Games","Patio_Lawn_and_Garden","Arts_Crafts_and_Sewing")
SEEDS = (42,43,44)
LOWER = np.array([0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384])
GROUPS = ("1-5","6+")
Z95 = 1.959963984540054


def check(ok, message):
    if not ok:
        raise ValueError(message)


def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(out, name, rows):
    dst = out/(name+".csv")
    tmp = dst.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dst)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def incoming(index):
    graph=index.hnsw
    levels=faiss.vector_to_array(graph.levels)
    offsets=faiss.vector_to_array(graph.offsets).astype(np.int64)
    cum=faiss.vector_to_array(graph.cum_nneighbor_per_level)
    stored=faiss.vector_to_array(graph.neighbors)
    n=index.ntotal
    check(len(offsets)==n+1 and offsets[0]==0 and offsets[-1]==len(stored) and len(levels)==n
          and levels.min()>=1 and levels.max()<len(cum) and np.array_equal(np.diff(offsets),cum[levels])
          and cum[1]==graph.nb_neighbors(0)==64, "Invalid base layer offsets or width")
    links=np.zeros(n,dtype=np.int64)
    for start in range(0,n,8192):
        stop=min(start+8192,n)
        neighbors=stored[offsets[start:stop,None]+np.arange(int(cum[1]))]
        check(np.all((neighbors>=-1)&(neighbors<n)) and not np.any((neighbors[:,:-1]<0)&(neighbors[:,1:]>=0)),
              "Invalid neighbors or padding")
        neighbors[neighbors==np.arange(start,stop)[:,None]]=-1
        neighbors.sort(axis=1)
        unique=neighbors>=0
        unique[:,1:] &= neighbors[:,1:]!=neighbors[:,:-1]
        links += np.bincount(neighbors[unique],minlength=n)
    return links


def label(b):
    if b==len(LOWER)-1:
        return f"{LOWER[b]}+"
    lo,hi=LOWER[b],LOWER[b+1]-1
    return str(lo) if lo==hi else f"{lo}-{hi}"


def load(cat, work, search, reference):
    root=work/cat
    meta=json.loads((root/"split.json").read_text())
    check(meta["category"]==cat and meta["history_policy"]=="all" and meta["test"]["users"]==8000,"Unexpected test cohort")
    for name in ("items.i32","cohort.npz"):
        check(digest(root/name)==meta["split_sha256"][name],f"Split file differs: {cat}/{name}")
    size=meta["train_items"]
    freq=np.bincount(np.memmap(root/"items.i32",mode="r",dtype="int32"),minlength=size)
    check(len(freq)==size and freq.min()>=1 and freq.sum()==meta["train_interactions"],"Invalid training reviews")
    sample=[]
    checks=[]
    for seed in SEEDS:
        case=search/cat/str(seed)
        bench=json.loads((case/"benchmark.json").read_text())
        build=json.loads((case/"legacy.json").read_text())
        check(bench["category"]==build["category"]==cat and bench["seed"]==build["seed"]==seed and
              bench["cohort_sha256"]==build["cohort_sha256"]==meta["split_sha256"]["cohort.npz"] and
              bench["model_sha256"]==build["model_sha256"],"Unmatched category, seed, cohort or model")
        check((build["M"],build["efConstruction"],build["efSearch"])==(32,40,160),"Changed HNSW parameters")
        file=case/"hnsw.faiss"
        check(digest(file)==build["graph_sha256"],"Graph checksum differs")
        index=faiss.read_index(str(file))
        check(index.ntotal==size and index.metric_type==faiss.METRIC_INNER_PRODUCT,"Graph differs from catalog")
        indegree=incoming(index)
        del index
        with np.load(case/"test_rankings.npz",allow_pickle=False) as data:
            exact,ann=data["filtered_exact"],data["filtered_160"]
        for arr in (exact,ann):
            check(arr.shape==(8000,10) and np.issubdtype(arr.dtype,np.integer) and arr.min()>=0 and arr.max()<size
                  and np.all(np.diff(np.sort(arr,axis=1),axis=1)>0),"Invalid recommendation lists")
        hit=(exact[:,:,None]==ann[:,None,:]).any(axis=2)
        recorded=[r for r in csvrows(case/"test.csv") if int(r["efSearch"])==160]
        check(len(recorded)==1 and np.isclose(hit.mean(),float(recorded[0]["test_filtered_overlap"]),rtol=0,atol=1e-10),
              "Filtered baseline overlap differs")
        links=indegree[exact]
        group=(freq[exact]>5).astype("uint8")
        bins=(np.searchsorted(LOWER,links,side="right")-1).astype("uint8")
        sample.append((group,bins,hit))
        for g,name in enumerate(GROUPS):
            mask=group==g
            catalog=(freq>5)==bool(g)
            record=dict(category=cat,seed=seed,reviewers=name,group_catalog_n=int(catalog.sum()),
                        group_catalog_mean_in=float(indegree[catalog].mean()),all_slots=int(mask.sum()),
                        all_incoming_sum=int(links[mask].sum()),recovered_slots=int((mask&hit).sum()),
                        recovered_incoming_sum=int(links[mask&hit].sum()),missed_slots=int((mask&~hit).sum()),
                        missed_incoming_sum=int(links[mask&~hit].sum()))
            if reference is not None:
                base=reference[cat,str(seed),name]
                for k in tuple(record)[3:]:
                    if k=="group_catalog_mean_in":
                        check(np.isclose(record[k],float(base[k]),rtol=0,atol=1e-9),f"Reference {cat}/{seed}/{name}/{k}")
                    else:
                        check(record[k]==int(base[k]),f"Reference {cat}/{seed}/{name}/{k}")
            checks.append(record)
        print(f"{cat}/{seed}: {int(hit.sum())}/{hit.size} recovered",flush=True)
    return [np.stack(v) for v in zip(*sample)],checks


def analyze(cat, seed_names, grp, bins, hit):
    # Input arrays have dimensions [seed, user, Exact rank].
    ns,nu,nr=grp.shape
    nb=len(LOWER)
    check(hit.shape==bins.shape==grp.shape and ns==len(seed_names),"Unaligned slot arrays")
    sr=np.arange(ns)[:,None,None]*nr+np.arange(nr)[None,None,:]
    code=(sr*2+grp)*nb+bins
    shape=(ns,nr,2,nb)
    n=np.bincount(code.ravel(),minlength=np.prod(shape)).reshape(shape)
    y=np.bincount(code[hit],minlength=np.prod(shape)).reshape(shape)
    check(np.all(n.sum(axis=(2,3))==nu) and np.array_equal(y.sum(axis=(2,3)),hit.sum(axis=1)),"Lost slots")
    cell=[]
    for s,seed in enumerate(seed_names):
        for r in range(nr):
            for g,name in enumerate(GROUPS):
                for b in range(nb):
                    count=int(n[s,r,g,b]); hits=int(y[s,r,g,b])
                    cell.append(dict(category=cat,seed=seed,exact_rank=r+1,reviewers=name,incoming_links=label(b),
                                     slots=count,recovered=hits,recovery=hits/count if count else None))
    summary=[]
    def estimate(method,minimum,support,match_bins):
        counts=n*support[:,:,None,:]
        hits=y*support[:,:,None,:]
        n_group=counts.sum(axis=3)
        valid=(n_group>0).all(axis=2)
        rows=int(valid.sum())
        cn=counts*valid[:,:,None,None]
        ng=cn.sum(axis=(0,1,3))
        all_ng=n.sum(axis=(0,1,3))
        info=dict(category=cat,seeds="/".join(map(str,seed_names)),method=method,min_slots_each_group=minimum,
                  supported_seed_rank_cells=rows,total_seed_rank_cells=ns*nr,
                  used_common_link_cells=int((support&valid[:,:,None]).sum()) if minimum else None,
                  rare_slots=int(ng[0]),nonrare_slots=int(ng[1]),rare_slot_coverage=float(ng[0]/all_ng[0]) if all_ng[0] else None,
                  nonrare_slot_coverage=float(ng[1]/all_ng[1]) if all_ng[1] else None,
                  rare_rate=None,nonrare_rate=None,gap_pp=None,user_cluster_se_pp=None,ci95_low_pp=None,ci95_high_pp=None,
                  category_count=1)
        if not rows:
            return info,None
        def div(a,d):
            result=np.zeros(np.broadcast_shapes(np.shape(a),np.shape(d)),dtype=float)
            return np.divide(a,d,out=result,where=d!=0)
        sign=np.array([-1.,1.])[None,None,:,None]
        if match_bins:
            p=div(hits,counts)
            both=counts.sum(axis=2)
            total=both.sum(axis=2,keepdims=True)
            w=div(both,total)
            rates=(w[:,:,None,:]*p).sum(axis=3)
            bin_diff=p[:,:,1]-p[:,:,0]
            target_adjustment=div(bin_diff-(rates[:,:,1]-rates[:,:,0])[:,:,None],total)
            coef=sign*div(w[:,:,None,:],counts)
            const=-coef*p+target_adjustment[:,:,None,:]
        else:
            rates=div(hits.sum(axis=3),n_group)
            coef=np.broadcast_to(sign*div(1,n_group[:,:,:,None]),shape)
            const=-coef*rates[:,:,:,None]
        allmask=valid[:,:,None,None]*support[:,:,None,:]
        weights=(coef*allmask).ravel()[code]
        offsets=(const*allmask).ravel()[code]
        infl=(weights*hit+offsets).sum(axis=(0,2))*(100/rows)
        check(abs(infl.sum())<1e-8,"Non-centered cluster contributions")
        rare,nonrare=rates[valid].mean(axis=0)
        gap=100*(nonrare-rare)
        se=np.std(infl,ddof=1)*np.sqrt(nu)
        info.update(rare_rate=rare,nonrare_rate=nonrare,gap_pp=gap,user_cluster_se_pp=se,
                    ci95_low_pp=gap-Z95*se,ci95_high_pp=gap+Z95*se)
        return info,infl

    alls=np.ones((ns,nr,nb),dtype=bool)
    summary.append(estimate("rank_only_all",0,alls,False)[0])
    for minimum in (1,10):
        support=(n>=minimum).all(axis=2)
        unadjusted,raw_if=estimate("rank_only_on_link_support",minimum,support,False)
        adjusted,adjusted_if=estimate("rank_and_links",minimum,support,True)
        summary.extend((unadjusted,adjusted))
        reduction=unadjusted.copy()
        reduction.update(method="gap_reduction_after_link_adjustment",rare_rate=None,nonrare_rate=None)
        if raw_if is not None:
            delta=unadjusted["gap_pp"]-adjusted["gap_pp"]
            se=np.std(raw_if-adjusted_if,ddof=1)*np.sqrt(nu)
            reduction.update(gap_pp=delta,user_cluster_se_pp=se,ci95_low_pp=delta-Z95*se,ci95_high_pp=delta+Z95*se)
        summary.append(reduction)
    curve=[]
    for b in range(nb):
        nums=y[:,:,:,b]; den=n[:,:,:,b]
        ok=(den>0).all(axis=2)
        for g,group in enumerate(GROUPS):
            tot=int(den[:,:,g].sum()); hits=int(nums[:,:,g].sum())
            curve.append(dict(category=cat,reviewers=group,incoming_links=label(b),all_slots=tot,
                              all_recovered=hits,raw_recovery=hits/tot if tot else None,
                              shared_seed_rank_cells=int(ok.sum()),total_seed_rank_cells=ns*nr,
                              slots_on_shared_cells=int(den[:,:,g][ok].sum()),
                              equal_seed_rank_recovery=float((nums[:,:,g][ok]/den[:,:,g][ok]).mean()) if ok.any() else None))
    return cell,summary,curve


def equal_categories(summary):
    rows=[]
    for method,minimum in dict.fromkeys((r["method"],r["min_slots_each_group"]) for r in summary):
        group=[r for r in summary if r["method"]==method and r["min_slots_each_group"]==minimum]
        check(all(r["gap_pp"] is not None for r in group),"A category has no support; interpret individual category results")
        row=group[0].copy()
        row.update(category="Equal_category_mean",category_count=len(group),user_cluster_se_pp=None,ci95_low_pp=None,ci95_high_pp=None)
        for field in ("supported_seed_rank_cells","total_seed_rank_cells","used_common_link_cells","rare_slots","nonrare_slots"):
            row[field]=sum(r[field] for r in group) if row[field] is not None else None
        for field in ("rare_slot_coverage","nonrare_slot_coverage","rare_rate","nonrare_rate","gap_pp"):
            row[field]=np.mean([r[field] for r in group]) if row[field] is not None else None
        rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("work","search","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--reference",type=Path,help="Original hnsw_indegree.csv for per-seed baseline verification")
    ap.add_argument("--category",choices=CATEGORIES,action="append",help="Process one category; repeatable")
    a=ap.parse_args()
    cats=list(dict.fromkeys(a.category or CATEGORIES))
    a.out.mkdir(parents=True,exist_ok=True)
    faiss.omp_set_num_threads(1)
    ref=None if a.reference is None else {(r["category"],r["seed"],r["reviewers"]):r for r in csvrows(a.reference)}
    cells,summary,curve,checks=[],[],[],[]
    for cat in cats:
        arrays,baseline=load(cat,a.work,a.search,ref)
        c,s,b=analyze(cat,SEEDS,*arrays)
        cells.extend(c); summary.extend(s); curve.extend(b); checks.extend(baseline)
    overall=equal_categories(summary) if len(cats)>1 else []
    for name,rows in (("baseline",checks),("strata",cells),("link_bins",curve),("standardized",summary+overall)):
        write(a.out,name,rows)


if __name__=="__main__":
    main()
