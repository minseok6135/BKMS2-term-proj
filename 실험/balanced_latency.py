"""Single-core, nine-arm filtered retrieval benchmark on balanced 288-user panels."""
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np


CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
SEEDS = (42,43,44)
ARMS = ("Exact","Popularity","10","20","40","80","160","320","480")
DESIGN_SEED = 20261205
NVALID, NTEST, PANEL, WARM, PASSES = 2000,8000,288,200,3


def verify_order(orders, repeats):
    n = len(ARMS)
    assert orders.shape == (len(ARMS)*2*repeats,n)
    assert np.all(np.sort(orders,axis=1)==np.arange(n))
    positions = np.stack([np.bincount(col,minlength=n) for col in orders.T])
    transitions = np.zeros((n,n),dtype=int)
    np.add.at(transitions,(orders[:,:-1],orders[:,1:]),1)
    assert np.all(positions == repeats*2)
    assert np.all(transitions == (np.ones((n,n),dtype=int)-np.eye(n,dtype=int))*repeats*2)


def draw_schedule(category_index):
    rng = np.random.default_rng([DESIGN_SEED,category_index])
    panel = rng.choice(NTEST,PANEL,replace=False)
    warm = rng.choice(NVALID,WARM,replace=False)
    # Each shifted row relabels every arm, keeping the cyclic rank distances.
    base = np.array([0,1,8,2,7,3,6,4,5])
    shifts = (np.arange(9)[:,None]+base)%9
    sequences = np.concatenate([shifts,shifts[:,::-1]])
    verify_order(sequences,1)
    assignment = rng.permutation(np.tile(np.arange(18),PANEL//18))
    all_orders = []
    for rep in range(PASSES):
        seq = (assignment//9)*9+(assignment%9+rep)%9
        orders = sequences[seq]
        verify_order(orders,PANEL//18)
        all_orders.append(orders)
    all_orders = np.array(all_orders)
    for i in range(PASSES):
        for j in range(i):
            assert not np.any(all_orders[i] == all_orders[j])
    visiting = np.array([rng.permutation(PANEL) for rep in range(PASSES)])
    return panel,warm,all_orders,visiting


def hash_file(path):
    from search import sha256
    return sha256(path)


def top(index, query, past):
    count = min(index.ntotal,10+len(past))
    ids = index.search(query,count)[1][0]
    prefix = ids[:10+len(past)]
    return prefix[(prefix >= 0) & ~(prefix[:,None]==past).any(axis=1)][:10]


def popularity(order,past):
    prefix = order[:len(past)+10]
    return prefix[~np.isin(prefix,past)][:10]


def trial(arm, flat, graph, q, past, pop_order):
    if arm == 1:
        start = time.perf_counter_ns()
        result = popularity(pop_order,past)
    else:
        index = flat if arm == 0 else graph
        if arm:
            graph.hnsw.efSearch = int(ARMS[arm])
        start = time.perf_counter_ns()
        result = top(index,q,past)
    return time.perf_counter_ns()-start,result


def write_csv(path,rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def add_stats(rows, category, seed, repeat, ns):
    # One column per arm. Percentiles always use individual query times.
    for arm in range(len(ARMS)):
        sample = ns[...,arm].ravel()
        stats = np.percentile(sample,[50,95])/1e6
        rows.append(dict(category=category, seed=seed, timed_pass=repeat, arm=ARMS[arm], users_in_panel=PANEL,
                         query_timings=len(sample),p50_ms=float(stats[0]),p95_ms=float(stats[1])))


def case_run(faiss, work, followup, seed, split_info, users, histories, pop_order,
             popular_reference, panel, warm, orders, visiting):
    case = work / str(seed)
    search = followup / "search" / work.name / str(seed)
    info = json.loads((search / "benchmark.json").read_text())
    build = json.loads((search / "legacy.json").read_text())
    source = json.loads((case / "evaluation.json").read_text())
    assert info["cohort_sha256"] == split_info["split_sha256"]["cohort.npz"] == source["cohort_sha256"]
    assert info["model_sha256"] == source["model_sha256"] == build["model_sha256"]
    assert info["category"] == work.name and info["seed"] == seed
    # Verify the graph and model before warming all nine arms on separate validation users.
    assert hash_file(search / "hnsw.faiss")==build["graph_sha256"]
    for name,digest in source["model_sha256"].items():
        assert hash_file(case / "adam" / name)==digest
    v = np.memmap(case / "adam/items.f32",mode="r",dtype=np.float32).reshape(split_info["train_items"],65)
    u = np.memmap(case / "adam/users.f32",mode="r",dtype=np.float32).reshape(split_info["train_users"],64)
    queries = np.column_stack((u[users],np.ones(len(users),dtype="float32")))
    flat = faiss.IndexFlatIP(65)
    flat.add(v)
    graph = faiss.read_index(str(search / "hnsw.faiss"))
    assert graph.ntotal==len(v) and graph.metric_type==faiss.METRIC_INNER_PRODUCT
    with np.load(search / "test_rankings.npz",allow_pickle=False) as saved:
        refs = {0:saved["filtered_exact"][panel], 1:popular_reference[panel]}
        for ef in info["settings"]:
            refs[ARMS.index(str(ef))] = saved[f"filtered_{ef}"][panel]
    assert 160 in info["settings"]
    for i,user in enumerate(warm):
        for arm in orders[0,i%PANEL]:
            trial(arm,flat,graph,queries[user:user+1],histories[user],pop_order)
    elapsed = np.zeros((PASSES,PANEL,len(ARMS)),dtype=np.int64)
    found = np.empty((PANEL,len(ARMS),10),dtype=np.int32)
    for rep in range(PASSES):
        for local in visiting[rep]:
            user = int(panel[local])+NVALID
            q,past = queries[user:user+1],histories[user]
            for arm in orders[rep,local]:
                duration, ids = trial(arm,flat,graph,q,past,pop_order)
                elapsed[rep,local,arm]=duration
                if rep==0:
                    found[local,arm]=ids
                else:
                    assert np.array_equal(found[local,arm],ids)
    for arm,ref in refs.items():
        assert np.array_equal(found[:,arm],ref), f"Archived top ten mismatch in {work.name}/{seed}/{ARMS[arm]}"
    assert np.all(elapsed>0)
    return elapsed, sorted(ARMS[a] for a in refs)


def run(work_root, followup, out):
    import faiss
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("Single-core timing requires OS CPU affinity support (Linux)")
    allowed=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(allowed)})
    faiss.omp_set_num_threads(1)
    assert len(os.sched_getaffinity(0))==1 and faiss.omp_get_max_threads()==1
    assert faiss.__version__=="1.15.1"
    run = {"host":socket.gethostname(),"pinned_logical_cpu":min(allowed),
           "numpy":np.__version__,"faiss":faiss.__version__,"design_seed":DESIGN_SEED,
           "panel":PANEL,"warmup_distinct_validation_users":WARM,"passes":PASSES,"arms":ARMS,
           "schedule":"18 nine-arm Williams sequences. Each arm occurs 32 times per position and each directed "
           "pair 32 times per pass. Users retain orientation and receive distinct arm positions across passes.",
           "notes":"Single-host sensitivity panel. Each category's same 288 test query positions and "
           "same three orders are used for all three model seeds; full-cohort estimates remain separate.",
           "category_panel_position_sha256":{},"cases":{}}
    rows=[]
    for ci,category in enumerate(CATEGORIES):
        work=work_root / category
        meta=json.loads((work / "split.json").read_text())
        assert hash_file(work / "cohort.npz")==meta["split_sha256"]["cohort.npz"]
        assert hash_file(work / "items.i32")==meta["split_sha256"]["items.i32"]
        with np.load(work / "cohort.npz",allow_pickle=False) as c:
            users=c["users"]
            histories=np.split(c["seen_items"],c["seen_offsets"][1:-1])
        assert len(users)==NVALID+NTEST
        degree=np.bincount(np.memmap(work / "items.i32",mode="r",dtype=np.int32))
        pop_order=np.lexsort((np.arange(len(degree)),-degree)).astype(np.int32)
        with np.load(followup / "ranking" / category / "42/ranks.npz",allow_pickle=False) as r:
            ref_pop=r["popularity_top10"]
        panel,warm,orders,visiting=draw_schedule(ci)
        run["category_panel_position_sha256"][category]=hashlib.sha256(panel.astype("<i4").tobytes()).hexdigest()
        cat_times=[]
        for seed in SEEDS:
            elapsed,checks=case_run(faiss,work,followup,seed,meta,users,histories,pop_order,
                                    ref_pop,panel,warm,orders,visiting)
            run["cases"][f"{category}/{seed}"]={"exact_archive_matches":checks,"elapsed_cumulative_s":time.monotonic()-start}
            np.savez_compressed(out/f"{category}_{seed}.npz",timings_ns=elapsed,arm_order=orders,
                                visit_order=visiting,panel_positions=panel,warmup_positions=warm)
            for rep,ns in enumerate(elapsed,1):
                add_stats(rows,category,seed,rep,ns)
            add_stats(rows,category,seed,"all",elapsed)
            cat_times.append(elapsed)
            print(category,seed,"verified",round(time.monotonic()-start,1),"s",flush=True)
        add_stats(rows,category,"all","all",np.stack(cat_times))
    assert len(os.sched_getaffinity(0))==1
    write_csv(out / "balanced_latency.csv",rows)
    run["wall_seconds"]=time.monotonic()-start
    run["csv_sha256"]=hash_file(out / "balanced_latency.csv")
    (out / "balanced_latency.json").write_text(json.dumps(run,indent=2)+"\n")
