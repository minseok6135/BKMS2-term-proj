"""One-thread Exact/HNSW benchmark for the original all-history RQ1 cohort."""
import csv
import hashlib
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np

CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
SEEDS = (42, 43, 44)
GRID = (10, 20, 40, 80, 160, 320, 480)
K, NVALID, NTEST, REPEATS, NWARM = 10, 2000, 8000, 3, 200
def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        if path.suffix == ".npy":
            np.save(f, next(iter(arrays.values())), allow_pickle=False)
        else:
            np.savez_compressed(f, **arrays)
    tmp.replace(path)


def csv_write(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def get_inputs(work, category, seed):
    folder = work / category
    case = folder / str(seed)
    split_path = folder / "split.json"
    split = json.loads(split_path.read_text())
    ev = json.loads((case / "evaluation.json").read_text())
    check(split["category"] == category and split["history_policy"] == "all", "Unexpected split")
    check(split["split_sha256"]["cohort.npz"] == ev["cohort_sha256"] == sha256(folder / "cohort.npz"), "Cohort differs")
    check(ev["split_sha256"] == sha256(split_path) and ev["seed"] == seed and ev["category"] == category, "Evaluation does not match split")
    check(ev["rankings_sha256"] == sha256(case / "rankings.npz"), "Exact rankings changed")
    with np.load(folder / "cohort.npz", allow_pickle=False) as cohort:
        ids = cohort["users"]
        seen = np.split(cohort["seen_items"], cohort["seen_offsets"][1:-1])
        truth = np.split(cohort["targets"], cohort["future_offsets"][1:-1])
    check((len(ids), len(seen), len(truth)) == (NVALID+NTEST,)*3, "Unexpected cohort size")
    model = case / "adam"
    for name in ("items.f32", "users.f32"):
        check(sha256(model / name) == ev["model_sha256"][name], f"Model changed: {name}")
    items = np.memmap(model / "items.f32", dtype="float32", mode="r").reshape(split["train_items"], 65)
    users = np.memmap(model / "users.f32", dtype="float32", mode="r").reshape(split["train_users"], 64)
    queries = np.column_stack((users[ids], np.ones(len(ids), dtype="float32")))
    with np.load(case / "rankings.npz", allow_pickle=False) as data:
        exact = data["exact"]
    check(exact.shape == (len(ids), K), "Original Exact top ten has wrong shape")
    return split, ev, items, queries, seen, truth, exact


def top_for_user(index, query, past=None, count=None):
    if count is None:
        count = K if past is None else min(index.ntotal, K + len(past))
    ids = index.search(query, count)[1][0]
    if past is None:
        return ids[:K]
    prefix = ids[:K + len(past)]
    return prefix[(prefix >= 0) & ~(prefix[:, None] == past).any(axis=1)][:K]


def valid(top, catalog):
    check(top.ndim == 2 and top.shape[1] == K and np.all((top >= 0) & (top < catalog))
          and np.all(np.diff(np.sort(top, axis=1), axis=1) != 0), "Invalid top ten")


def overlap(a, b):
    return float(np.mean((a[:, :, None] == b[:, None, :]).any(axis=2)))


def quality(top, truth):
    n = np.array([len(t) for t in truth])
    warm = np.array([(t >= 0).sum() for t in truth])
    h = np.array([np.isin(t, r).sum() for t, r in zip(truth, top, strict=True)])
    ok = warm != 0
    check(np.all(h <= warm) and n.min() > 0, "Invalid hit count")
    return {"hits": int(h.sum()), "targets": int(n.sum()), "warm_targets": int(warm.sum()),
            "users": len(n), "warm_users": int(ok.sum()), "precision10": float(h.mean()/K),
            "recall10_macro_all": float(np.mean(h/n)),
            "recall10_macro_available": float(np.mean(h[ok]/warm[ok])) if ok.any() else None,
            "recall10_micro_all": float(h.sum()/n.sum()),
            "recall10_micro_available": float(h.sum()/warm.sum()) if ok.any() else None}


def batch_raw_exact(flat, queries):
    # Preserve the reference implementation's 2,000-query BLAS arithmetic and k=20.
    return np.concatenate([flat.search(queries[i:i+2000], min(2*K, flat.ntotal))[1][:, :K]
                           for i in range(0, len(queries), 2000)]).astype("int32")


def build(faiss, args):
    split, ev, items, queries, seen, truth, exact = get_inputs(args.work, args.category, args.seed)
    dest = args.out / args.category / str(args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    graph = faiss.IndexHNSWFlat(items.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 40
    started = time.perf_counter()
    graph.add(items)
    build_seconds = time.perf_counter() - started
    graph_filename = dest / "hnsw.faiss"
    tmp = graph_filename.with_suffix(".tmp")
    faiss.write_index(graph, str(tmp))
    tmp.replace(graph_filename)
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    raw_exact = batch_raw_exact(flat, queries)
    graph.hnsw.efSearch = 160
    raw160 = np.stack([top_for_user(graph, queries[i:i+1]) for i in range(len(queries))]).astype("int32")
    global_count = min(len(items), K + split["max_train_history"])
    legacy = np.stack([top_for_user(graph, queries[i:i+1], seen[i], global_count)
                       for i in range(len(queries))]).astype("int32")
    for arr in (raw_exact, raw160, legacy):
        valid(arr, len(items))
    check(all(not np.isin(r, h).any() for r, h in zip(legacy, seen, strict=True)), "Seen item in legacy list")
    save_arrays(dest / "legacy.npz", ef_160=legacy, raw_160=raw160, raw_exact=raw_exact)
    save_arrays(dest / "legacy_filtered.npy", filtered=legacy[NVALID:])
    legacy_audit = {"category": args.category, "seed": args.seed, "faiss": faiss.__version__,
                    "source_mode": ev.get("mode","archived"), "cohort_sha256": ev["cohort_sha256"],
                    "model_sha256": ev["model_sha256"], "split_sha256": ev["split_sha256"],
                    "M": 32, "efConstruction": 40, "efSearch": 160, "build_seconds": build_seconds,
                    "graph_sha256": sha256(graph_filename), "legacy_npz_sha256": sha256(dest / "legacy.npz"),
                    "legacy_test_npy_sha256": sha256(dest / "legacy_filtered.npy"), "requested_candidates": global_count,
                    "test_raw_overlap": overlap(raw160[NVALID:],raw_exact[NVALID:]),
                    "test_filtered_overlap": overlap(legacy[NVALID:],exact[NVALID:]),
                    "test_filtered_quality": quality(legacy[NVALID:],truth[NVALID:])}
    dump(dest / "legacy.json", legacy_audit)
    val = []
    raw_grid = []
    for ef in GRID:
        graph.hnsw.efSearch = ef
        predicted = raw160 if ef == 160 else np.stack(
            [top_for_user(graph, queries[i:i+1]) for i in range(len(queries))])
        valid(predicted, len(items))
        val.append({"category": args.category, "seed": args.seed, "efSearch": ef,
                    "validation_users": NVALID, "raw_overlap": overlap(predicted[:NVALID],raw_exact[:NVALID])})
        raw_grid.append(dict(category=args.category,seed=args.seed,efSearch=ef,validation_users=NVALID,test_users=NTEST,
                             validation_ann_recall=val[-1]["raw_overlap"],
                             test_ann_recall=overlap(predicted[NVALID:],raw_exact[NVALID:])))
    csv_write(dest / "raw_overlap.csv", raw_grid)
    csv_write(dest / "validation.csv", val)
    print(args.category, args.seed, "build/validation complete", flush=True)


def hardware_info(faiss):
    cpu_info = Path("/proc/cpuinfo")
    models = [line.split(":",1)[1].strip() for line in (cpu_info.read_text().splitlines() if cpu_info.is_file() else [])
              if line.startswith("model name")]
    return {"host": socket.gethostname(), "cpu": models[0] if models else platform.processor(),
            "affinity": (sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None), "python":platform.python_version(),
            "numpy":np.__version__, "faiss":faiss.__version__, "faiss_compile_options":faiss.get_compile_options(),
            "faiss_threads":faiss.omp_get_max_threads(),
            "threads_env":{key:os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}


def measure(flat, graph, queries, seen, settings):
    # Each configuration gets exactly one search per user, repeat, and protocol.
    # Reuse one Exact sample for every paired HNSW configuration.
    configs = ("exact", *settings)
    protocols = ("raw", "filtered")
    draws = np.random.default_rng(20261203)
    warmup_users = draws.choice(NVALID, size=NWARM, replace=False)
    for i in warmup_users:
        for protocol in protocols:
            for config in configs:
                index = flat if config == "exact" else graph
                if index is graph:
                    graph.hnsw.efSearch = config
                top_for_user(index, queries[i:i+1], seen[i] if protocol == "filtered" else None)
    elapsed = {(p,c):np.empty((REPEATS,NTEST),dtype="int64") for p in protocols for c in configs}
    rankings = {(p,c):np.empty((NTEST,K),dtype="int32") for p in protocols for c in configs}
    for repeat in range(REPEATS):
        for pos, row in enumerate(draws.permutation(NTEST)):
            i = row + NVALID
            query = queries[i:i+1]
            for protocol in (protocols if (pos+repeat)%2 == 0 else protocols[::-1]):
                # Counterbalance method order separately within each protocol.
                methods = configs if (pos+repeat+(protocol == "filtered"))%2 == 0 else configs[::-1]
                past = seen[i] if protocol == "filtered" else None
                for config in methods:
                    index = flat if config == "exact" else graph
                    if index is graph:
                        graph.hnsw.efSearch = config
                    start = time.perf_counter_ns()
                    result = top_for_user(index, query, past)
                    elapsed[protocol,config][repeat,row] = time.perf_counter_ns() - start
                    if repeat == 0:
                        rankings[protocol,config][row] = result
                    elif not np.array_equal(rankings[protocol,config][row], result):
                        raise ValueError("Repeated query changed ranking")
        print("timed test pass", repeat+1, "/", REPEATS, flush=True)
    for (p,_),r in rankings.items():
        valid(r,flat.ntotal)
        if p == "filtered":
            check(all(not np.isin(row,prior).any() for row,prior in zip(r, seen[NVALID:], strict=True)),
                  "Previously reviewed item in timed output")
    return rankings, elapsed


def quantiles(samples):
    return np.percentile(samples, [50,95])/1e6


def add_latency(row, samples, ef):
    for protocol in ("raw", "filtered"):
        exact = quantiles(samples[f"{protocol}_exact"])
        ann = quantiles(samples[f"{protocol}_{ef}"])
        for j,q in enumerate(("p50","p95")):
            row[f"{protocol}_exact_{q}_ms"] = float(exact[j])
            row[f"{protocol}_hnsw_{q}_ms"] = float(ann[j])
            row[f"{protocol}_{q}_speedup"] = float(exact[j]/ann[j])


def benchmark_seed(faiss, args, seed, settings):
    split, ev, items, queries, seen, truth, exact_reference = get_inputs(args.work, args.category, seed)
    dest = args.out / args.category / str(seed)
    build_info = json.loads((dest / "legacy.json").read_text())
    check(build_info["cohort_sha256"] == ev["cohort_sha256"] and build_info["model_sha256"] == ev["model_sha256"],
          "Mismatched build and test data")
    check(build_info["graph_sha256"] == sha256(dest/"hnsw.faiss") and
          build_info["legacy_npz_sha256"] == sha256(dest/"legacy.npz"), "Search artifacts changed")
    with np.load(dest / "legacy.npz", allow_pickle=False) as arrays:
        raw_reference = arrays["raw_exact"][NVALID:]
    graph = faiss.read_index(str(dest / "hnsw.faiss"))
    check(graph.ntotal == len(items) and graph.metric_type == faiss.METRIC_INNER_PRODUCT
          and graph.hnsw.efConstruction == 40, "Unexpected HNSW index")
    flat = faiss.IndexFlatIP(items.shape[1])
    started = time.perf_counter()
    flat.add(items)
    flat_seconds = time.perf_counter()-started
    print(args.category, seed, "starting three test repetitions", flush=True)
    rankings, elapsed = measure(flat, graph, queries, seen, settings)
    times = {f"{p}_{c}":v for (p,c),v in elapsed.items()}
    save_arrays(dest/"test_timings_ns.npz", **times)
    save_arrays(dest/"test_rankings.npz", **{f"{p}_{c}":v for (p,c),v in rankings.items()})
    candidate_counts = np.array([min(len(items), K+len(past)) for past in seen[NVALID:]])
    metadata = {**hardware_info(faiss), "category":args.category,"seed":seed,
                "cohort_sha256": ev["cohort_sha256"],"model_sha256":ev["model_sha256"],
                "nvalid":NVALID,"ntest":NTEST,"settings":list(settings),
                "seed_for_order":20261203,"warmup_validation_queries_per_method_and_protocol":NWARM,
                "timed_repeats":REPEATS,"batch_size":1,"latency_unit":"nanoseconds",
                "hnsw_build_seconds":build_info["build_seconds"],"flat_add_seconds":flat_seconds,
                "training_timing":"Models reused. Training is excluded; source epoch log does not record durations.",
                "raw_candidates":K,"filtered_candidates_policy":"min(catalog, 10 + user train history)",
                "filtered_test_candidates":{"min":int(candidate_counts.min()),"median":float(np.median(candidate_counts)),
                                            "mean":float(candidate_counts.mean()),"max":int(candidate_counts.max())},
                "timed_raw_exact_vs_legacy_raw_exact":overlap(rankings["raw","exact"], raw_reference),
                "timed_filtered_exact_vs_source_exact":overlap(rankings["filtered","exact"],exact_reference[NVALID:])}
    dump(dest/"benchmark.json", metadata)
    future = truth[NVALID:]
    reference_quality = quality(rankings["filtered","exact"],future)
    rows=[]
    for ef in settings:
        raw = rankings["raw",ef]
        filtered = rankings["filtered",ef]
        row = {"category": args.category,"seed":seed,"efSearch":ef,
               "rare_train_catalog_share":split["train_item_degree_le5_ratio"],
               "test_raw_overlap":overlap(raw,raw_reference),
               "test_raw_overlap_timed_exact":overlap(raw,rankings["raw","exact"]),
               "test_filtered_overlap":overlap(filtered,rankings["filtered","exact"])}
        for prefix,metrics in (("exact",reference_quality),("hnsw",quality(filtered,future))):
            row.update({f"{prefix}_{key}":value for key,value in metrics.items()})
        add_latency(row, times, ef)
        rows.append(row)
    csv_write(dest/"test.csv", rows)
    return rows
