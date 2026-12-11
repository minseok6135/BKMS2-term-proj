"""Paired randomized base-layer link removal on a frozen Faiss HNSW graph.

Only in-memory adjacency lists are modified. Per-slot output contains internal
user and item identifiers and is intended to remain on the experiment host.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
GROUPS = ("1-5", "6+")
ARMS = ("baseline", "control", "treatment")
TRACE_FIELDS = ("visited_base", "visited_upper", "visited_any", "n_base_nodes", "n_upper_nodes", "n_scored_nodes", "native_ndis")


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(8 << 20), b""):
            result.update(buf)
    return result.hexdigest()


def sample_slots(exact, degree, per_group, category, model_seed, sample_seed):
    """Sample before inspecting the graph/ANN, uniformly within group x Exact rank."""
    check(exact.ndim == 2 and exact.shape[1] == 10 and per_group >= 10, "Invalid rank strata or sample size")
    result = []
    for group_index, group in enumerate(GROUPS):
        group_at_slot = (degree[exact] <= 5) == (group_index == 0)
        for j in range(10):
            rng = np.random.default_rng([sample_seed, CATEGORIES.index(category), model_seed, group_index, j])
            pool = np.flatnonzero(group_at_slot[:, j])
            take = min(len(pool), per_group//10 + int(j < per_group % 10))
            for u in rng.choice(pool, take, replace=False):
                result.append(dict(test_row=int(u), target=int(exact[u,j]), rank=j+1, group=group,
                                   stratum_total=len(pool), stratum_sample=take, weight=len(pool)/take))
    return result


def writable_graph(faiss, index):
    graph = index.hnsw
    offsets = faiss.vector_to_array(graph.offsets).astype(np.int64)
    widths = faiss.vector_to_array(graph.cum_nneighbor_per_level)
    neighbor_vector = graph.neighbors
    neighbors = faiss.rev_swig_ptr(neighbor_vector.data(), neighbor_vector.size())
    width = int(graph.nb_neighbors(0))
    check(neighbors.dtype == np.int32 and neighbors.flags.writeable and len(offsets) == index.ntotal+1
          and offsets[0] == 0 and offsets[-1] == len(neighbors) and np.all(np.diff(offsets) >= width)
          and width == widths[1] == 64, "Unexpected or read-only HNSW adjacency layout")
    return neighbors, offsets[:-1], width


def incoming_sources(neighbors, starts, width, selected):
    """Scan level 0 once and retain only edges ending at sampled items."""
    n = len(starts)
    wanted = np.zeros(n+1, dtype=bool)
    wanted[list(selected)] = True
    columns = np.arange(width)
    collected = []
    for a in range(0, n, 8192):
        block = neighbors[starts[a:a+8192,None] + columns]
        check(block.min() >= -1 and block.max() < n, "Out-of-range base neighbor")
        check(not np.any((block[:,:-1] == -1) & (block[:,1:] >= 0)), "Noncontiguous sentinel padding")
        rr, cc = np.nonzero(wanted[block])  # wanted[-1] is always False.
        dst = block[rr,cc]
        check(not np.any(dst == a+rr), "Self-link among selected target edges")
        collected.append(np.column_stack((dst, a+rr, cc)).astype(np.int32))
    all_edges = np.concatenate(collected)
    by_target = {}
    if len(all_edges):
        order = np.argsort(all_edges[:,0], kind="stable")
        sorted_edges = all_edges[order]
        for section in np.split(sorted_edges, 1 + np.flatnonzero(np.diff(sorted_edges[:,0]))):
            check(not np.any(np.diff(section[:,1]) <= 0), "Repeated incoming source for the same target")
            by_target[int(section[0,0])] = section[:,1:]
    return by_target


def match_edges(target, incoming, items, starts, neighbors, width, fraction, caliper, rng):
    """Draw first, then retain identical source rows in both removal arms."""
    n = len(incoming)
    n_drawn = int(np.floor(fraction*n + 0.5))
    drawn = incoming[rng.choice(n,n_drawn,replace=False)]
    matches, gaps, relative = [], [], []
    for i in range(0,n_drawn,192):
        source, active = drawn[i:i+192].T
        lists = neighbors[starts[source,None] + np.arange(width)]
        valid = lists >= 0
        vectors = items[np.maximum(lists,0)]
        sims = np.einsum("ijk,ik->ij", vectors, items[source])
        ri = np.arange(len(source))
        check(np.all(lists[ri,active] == target), "Incoming map no longer agrees with live graph")
        span = np.where(valid,sims,-np.inf).max(axis=1) - np.where(valid,sims,np.inf).min(axis=1)
        diff = np.abs(sims - sims[ri,active,None])
        diff[~valid | (lists == target) | (lists == source[:,None])] = np.inf
        alternative = np.argmin(diff, axis=1)
        gap = diff[ri,alternative]
        keep = np.isfinite(gap) & (gap <= caliper * span)
        if np.any(keep):
            matches.append(np.column_stack((source[keep],active[keep],alternative[keep])))
            gaps.extend(gap[keep].tolist())
            relative.extend(np.divide(gap[keep], span[keep], out=np.zeros_like(gap[keep]), where=span[keep]>0).tolist())
    matched = np.concatenate(matches) if matches else np.empty((0,3),dtype=int)
    meta = dict(n_incoming=n, n_drawn=n_drawn, n_matched=len(matched),
                mean_abs_similarity_gap=float(np.mean(gaps)) if gaps else None,
                mean_relative_similarity_gap=float(np.mean(relative)) if relative else None,
                mean_neighbor_position_gap=float(np.mean(np.abs(matched[:,1]-matched[:,2]))) if gaps else None)
    return matched, meta


def packed_removal(original, positions):
    columns = np.arange(original.shape[1])
    after = np.broadcast_to(columns, original.shape) + (columns >= positions[:,None])
    result = np.take_along_axis(original,np.minimum(after,original.shape[1]-1),axis=1)
    result[:,-1] = -1
    return result


def query_arm(index, q, past, target, trace_search):
    n = min(index.ntotal,10+len(past))
    if trace_search is None:
        raw = index.search(q,n)[1].reshape(-1)
        info = {key:None for key in TRACE_FIELDS}
    else:
        traced = trace_search(index,q,n,target)
        raw = np.asarray(traced["ids"]).reshape(-1)
        info = {key:int(traced[key]) for key in TRACE_FIELDS}
    check(len(raw) == n and len(np.unique(raw[raw >= 0])) == (raw >= 0).sum(), "Malformed native search result")
    found = raw[(raw>=0) & ~np.isin(raw,past)][:10]
    # A masked graph may return fewer valid results; do not hide an affected slot.
    ranks = np.flatnonzero(found == target)
    raw_ranks = np.flatnonzero(raw == target)
    info.update(recovered=int(len(ranks)>0), filtered_rank=int(ranks[0]+1) if len(ranks) else 0,
                raw_rank=int(raw_ranks[0]+1) if len(raw_ranks) else 0)
    if trace_search is not None:
        check(info["raw_rank"] == traced["raw_rank"], "Trace target rank mismatch")
    return found, info


def group_summary(rows):
    result = {}
    for g in GROUPS:
        sub = [r for r in rows if r["group"] == g]
        w = np.array([r["weight"] for r in sub])
        summary = dict(sampled_slots=len(sub), unique_users=len({r["test_row"] for r in sub}),
                       unique_targets=len({r["target"] for r in sub}), weighted_population_slots=float(w.sum()))
        if not sub:
            result[g] = summary
            continue
        for metric in ("recovered","visited_base","visited_upper","visited_any"):
            if sub[0]["baseline_"+metric] is None:
                continue
            x = {arm:np.array([r[arm+"_"+metric] for r in sub],dtype=int) for arm in ARMS}
            diff = x["treatment"]-x["control"]
            summary[metric] = dict(
                counts={arm:int(value.sum()) for arm,value in x.items()},
                weighted_rates={arm:float(np.average(value,weights=w)) for arm,value in x.items()},
                treatment_minus_control=float(diff.mean()), weighted_treatment_minus_control=float(np.average(diff,weights=w)),
                both=int((x["treatment"] & x["control"]).sum()), neither=int(((1-x["treatment"]) & (1-x["control"])).sum()),
                treatment_only=int((diff>0).sum()), control_only=int((diff<0).sum()))
        result[g]=summary
    return result


def run(args):
    import faiss
    if args.trace:
        from trace_visits import trace_search
    else:
        trace_search = None
    faiss.omp_set_num_threads(1)
    start = perf_counter()
    splitdir = args.work/args.category
    graphdir = args.search/args.category/str(args.seed)
    model = splitdir/str(args.seed)/"adam"
    meta = json.loads((splitdir/"split.json").read_text())
    audit = json.loads((graphdir/"legacy.json").read_text())
    bench = json.loads((graphdir/"benchmark.json").read_text())
    check(audit["category"] == bench["category"] == meta["category"] == args.category
          and audit["seed"] == bench["seed"] == args.seed and audit["model_sha256"] == bench["model_sha256"]
          and audit["cohort_sha256"] == bench["cohort_sha256"] == meta["split_sha256"]["cohort.npz"],
          "Graph, model and cohort provenance mismatch")
    hashes = {}
    paths = {"items.f32":model/"items.f32","users.f32":model/"users.f32","hnsw.faiss":graphdir/"hnsw.faiss",
             "items.i32":splitdir/"items.i32","cohort.npz":splitdir/"cohort.npz","test_rankings.npz":graphdir/"test_rankings.npz"}
    expected = {**audit["model_sha256"],"hnsw.faiss":audit["graph_sha256"],"items.i32":meta["split_sha256"]["items.i32"],
                "cohort.npz":audit["cohort_sha256"]}
    for name, path in paths.items():
        hashes[name] = digest(path)
        if name in expected:
            check(hashes[name] == expected[name],"Changed input "+name)
    with np.load(paths["test_rankings.npz"],allow_pickle=False) as ranked:
        exact = ranked["filtered_exact"]
        ref = ranked["filtered_160"]
    items = np.memmap(paths["items.f32"],"float32","r").reshape(meta["train_items"],65)
    uservec = np.memmap(paths["users.f32"],"float32","r").reshape(meta["train_users"],64)
    degrees = np.bincount(np.memmap(paths["items.i32"],"int32","r"),minlength=len(items))
    check(len(degrees) == len(items) and np.all(degrees > 0), "Invalid training degree vector")
    with np.load(paths["cohort.npz"],allow_pickle=False) as a:
        nval = int(meta["validation"]["users"])
        users = a["users"][nval:]
        hist = np.split(a["seen_items"],a["seen_offsets"][1:-1])[nval:]
    check(exact.shape == ref.shape == (len(users),10) and len(users) == meta["test"]["users"], "Test panel does not match")
    for top in (exact,ref):
        check(top.min()>=0 and top.max()<len(items) and np.all(np.diff(np.sort(top,axis=1),axis=1)>0), "Invalid saved top ten")
    selected = sample_slots(exact,degrees,args.per_group,args.category,args.seed,args.sample_seed)
    by_target = defaultdict(list)
    for row in selected:
        i,u=row["target"],row["test_row"]
        row.update(category=args.category,seed=args.seed,user_id=int(users[u]),train_reviewers=int(degrees[i]))
        by_target[i].append(row)
    index = faiss.read_index(str(paths["hnsw.faiss"]))
    check(index.ntotal == len(items) and index.d == 65 and index.metric_type == faiss.METRIC_INNER_PRODUCT
          and audit["efSearch"] == 160 and index.hnsw.efConstruction == 40, "Unexpected HNSW configuration")
    index.hnsw.efSearch = 160
    neighbors, starts, width = writable_graph(faiss,index)
    original_hash = hashlib.sha256(neighbors).hexdigest()
    source_map = incoming_sources(neighbors,starts,width,by_target)
    ready = perf_counter()
    qs = np.column_stack((uservec[users],np.ones(len(users),dtype=np.float32)))
    def measure(row,arm):
        u=row["test_row"]
        found,info = query_arm(index,qs[u:u+1],hist[u],row["target"],trace_search)
        if arm == "baseline":
            check(np.array_equal(found,ref[u]), f"Baseline top ten differs at test row {u}")
        row.update({arm+"_"+key:value for key,value in info.items()})
    for row in selected:
        measure(row,"baseline")
    baseline_done=perf_counter()
    elapsed = {a:0.0 for a in ("control","treatment")}
    for count,(target,rows) in enumerate(by_target.items(),1):
        rng = np.random.default_rng([args.edge_seed,CATEGORIES.index(args.category),args.seed,target])
        inc = source_map.get(target,np.empty((0,2),dtype=int))
        pairs,metadata = match_edges(target,inc,items,starts,neighbors,width,args.fraction,args.caliper,rng)
        loc = starts[pairs[:,0],None] + np.arange(width)
        original = neighbors[loc]
        for row in rows:
            row.update(metadata)
        for arm in rng.permutation(("control","treatment")):
            t0 = perf_counter()
            column = 1 if arm=="treatment" else 2
            try:
                neighbors[loc] = packed_removal(original,pairs[:,column])
                for row in rows:
                    measure(row,arm)
            finally:
                neighbors[loc] = original
            elapsed[arm] += perf_counter()-t0
        if count % 100 == 0:
            print(f"{args.category}/{args.seed} targets {count}/{len(by_target)} ({perf_counter()-start:.1f}s)",flush=True)
    check(hashlib.sha256(neighbors).hexdigest() == original_hash, "Graph not restored exactly")
    summary=dict(category=args.category,seed=args.seed,faiss_version=faiss.__version__,sample_seed=args.sample_seed,
                 edge_seed=args.edge_seed,fraction=args.fraction,caliper=args.caliper,per_group=args.per_group,trace=args.trace,
                 filter="min(catalog, 10+user history); remove seen, keep first 10",efSearch=160,layer=0,
                 sampling="uniform without replacement in reviewer group x Exact rank, capped at availability; Exact slots before outcome",
                 masking="round-half-up fraction of ALL incoming edges without replacement per target; keep only matched source rows in both masks",
                 matching="closest other nonself neighbor by absolute item-item IP difference, <= caliper times source full base-neighbor IP range; storage order breaks ties",
                 higher_layers_unchanged=True,restored=True,hashes=hashes,groups=group_summary(selected),
                 seconds=dict(load_and_incoming=ready-start,baseline=baseline_done-ready,arm_runs=elapsed,total=perf_counter()-start))
    args.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        tmp=Path(tmp)
        with (tmp/"slots.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
        (tmp/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        (tmp/"slots.csv").replace(args.out/"slots.csv")
        (tmp/"summary.json").replace(args.out/"summary.json")
    print(f"{args.category}/{args.seed} COMPLETE {len(selected)} slots, {len(by_target)} targets, {summary['seconds']['total']:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("work","search","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--category",choices=CATEGORIES,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--per-group",type=int,default=400)
    parser.add_argument("--fraction",type=float,default=.5)
    parser.add_argument("--caliper",type=float,default=.10)
    parser.add_argument("--sample-seed",type=int,default=20261206)
    parser.add_argument("--edge-seed",type=int,default=20261207)
    parser.add_argument("--trace",action="store_true")
    args=parser.parse_args()
    if not 0 < args.fraction <= 1 or not 0 <= args.caliper <= 1 or args.per_group < 10:
        parser.error("Require fraction in (0,1], caliper in [0,1], per-group >= 10")
    run(args)


if __name__=="__main__":
    main()
