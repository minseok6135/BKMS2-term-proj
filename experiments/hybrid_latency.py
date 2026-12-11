"""Compare four HNSW builds on a common validation-set median latency budget."""
import os
import socket
import sys
import time
from pathlib import Path

import faiss
import numpy as np

from hnsw_direct_top10 import direct_search
from hnsw_hybrid_search import WORK, Search
from hybrid_path_graphs import directory
from improve_hits import counts
from search import CATEGORIES, NVALID, NTEST, check, csv_write, get_inputs, save_arrays, valid

ARMS = ("base", "review", "text", "both")
GRID = (20, 40, 80, 120, 160, 220, 320, 480, 640)

def run(cat, seed):
    out = directory(cat, seed)
    faiss.omp_set_num_threads(1)
    # Some Slurm configurations bind a core including two SMT siblings.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    cpu = next(iter(os.sched_getaffinity(0)))
    split, _, _, queries, seen, truth, _ = get_inputs(WORK, cat, seed)
    signals = Search(cat, counts(WORK/cat, split)[1])
    fixed = Path("runs/fixed_score")/cat/str(seed)
    graphs = [faiss.read_index(str(fixed/"hybrid_graph.faiss" if a=="both" else out/(a+".faiss"))) for a in ARMS]
    with np.load(fixed/"paired.npz") as data:
        exact, rare = data["exact"], data["exact_rare"]
        np.testing.assert_array_equal(data["users"], signals.users[NVALID:])
    lookup, mask, ids, _ = direct_search(signals)
    rng = np.random.default_rng([20261208,CATEGORIES.index(cat),seed])
    val = rng.permutation(NVALID)
    curve_users = rng.choice(NTEST, 480, replace=False) + NVALID
    curves = []

    def bench(users, widths, collect=False):
        times = np.empty((len(users),4),np.int64)
        rankings = np.empty((len(users),4,10),np.int32) if collect else None
        for graph, ef in zip(graphs,widths,strict=True):
            graph.hnsw.efSearch = int(ef)
        for r, i in enumerate(users):
            signals.set_profile(i)
            mask[seen[i]] = 1
            for a in rng.permutation(4):
                start = time.perf_counter_ns()
                lookup(graphs[a], queries[i], True, 32.)
                times[r,a] = time.perf_counter_ns()-start
                if collect:
                    check(not mask[ids].any(), "Seen item returned")
                    rankings[r,a] = ids
            mask[seen[i]] = 0
            signals.clear_profile(i)
        if collect:
            valid(rankings.reshape(-1,10),len(signals.rare))
        return np.median(times,axis=0)/1e6, times, rankings

    def compare(users, ranks):
        j = users-NVALID
        overlap = (exact[j,None,:,None] == ranks[:,:,None,:]).any(3)
        rare_count = (overlap & rare[j,None,:]).sum(2)
        common_count = (overlap & ~rare[j,None,:]).sum(2)
        return rare_count, common_count

    bench(val[:100], [160]*4)
    coarse = np.empty((len(GRID),4))
    for g in rng.permutation(len(GRID)):
        coarse[g] = bench(rng.permutation(val[100:500]), [GRID[g]]*4)[0]
    nominal = coarse[GRID.index(160),0]
    # Interpolate validation latency only; the final choice is benchmarked below.
    guess = np.array([np.interp(nominal, np.maximum.accumulate(coarse[:,a]), GRID) for a in range(4)])
    guess[0] = 160
    factors = (.82, .90, .96, 1., 1.04, 1.10, 1.20)
    options = np.maximum(10,np.rint(np.asarray(factors)[:,None]*guess).astype(int))
    refined = np.empty(options.shape)
    for r in rng.permutation(len(factors)):
        refined[r] = bench(rng.permutation(val[500:1300]), options[r])[0]
    budget = refined[factors.index(1.),0]
    selected = []
    for a in range(4):
        feasible = options[refined[:,a] <= budget,a]
        if not feasible.size:
            for ef in (int(min(options[:,a])*.70), 10):
                widths = [160]*4
                widths[a] = ef
                if bench(rng.permutation(val[1300:]), widths)[0][a] <= budget:
                    feasible = np.array([ef])
                    break
        check(feasible.size > 0, "No setting meets the validation budget")
        selected.append(int(feasible.max()))
    selected[0] = 160  # The reference defines the budget.
    print(cat,seed,"budget",budget,"widths",selected,flush=True)

    test_users = rng.permutation(NTEST) + NVALID
    p50, times, ranks = bench(test_users, selected, True)
    rare_y, common_y = compare(test_users, ranks)
    hits = np.array([np.isin(r, truth[i]).sum(1) for i,r in zip(test_users,ranks,strict=True)])
    save_arrays(out/"latency_panel.npz", users=signals.users[test_users], rare_slots=rare[test_users-NVALID].sum(1),
                rare_found=rare_y, common_found=common_y, hits=hits, times_ns=times, widths=np.array(selected))
    for a,arm in enumerate(ARMS):
        curves.append(dict(phase="selected",arm=arm,ef=selected[a],budget_ms=budget,p50_ms=p50[a],
                           p95_ms=np.quantile(times[:,a],.95)/1e6,rare_count=rare_y[:,a].sum(),
                           rare_slots=rare.sum(),common_count=common_y[:,a].sum(),common_slots=(~rare).sum(),
                           hits=hits[:,a].sum(),users=NTEST,host=socket.gethostname(),cpu=cpu))
    for g in rng.permutation(len(GRID)):
        users = rng.permutation(curve_users)
        med, t, ranks = bench(users,[GRID[g]]*4,True)
        ry,cy = compare(users,ranks)
        for a,arm in enumerate(ARMS):
            curves.append(dict(phase="curve",arm=arm,ef=GRID[g],budget_ms=budget,p50_ms=med[a],
                               p95_ms=np.quantile(t[:,a],.95)/1e6,rare_count=ry[:,a].sum(),
                               rare_slots=rare[users-NVALID].sum(),common_count=cy[:,a].sum(),
                               common_slots=(~rare[users-NVALID]).sum(),hits="",users=len(users),
                               host=socket.gethostname(),cpu=cpu))
    csv_write(out/"latency.csv",curves)
    csv_write(out/"validation.csv",[dict(phase=phase,arm=name,ef=ef[i,a],p50_ms=ts[i,a],budget_ms=budget)
              for phase,ef,ts in (("coarse", np.tile(np.array(GRID)[:,None],(1,4)),coarse),
                                  ("refined",options,refined))
              for i in range(len(ef)) for a,name in enumerate(ARMS)])

if __name__ == "__main__":
    run(sys.argv[1],int(sys.argv[2]))
