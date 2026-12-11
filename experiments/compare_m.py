"""Compare HNSW neighbor limits on the original four-category, three-seed cohort."""
import argparse
import csv
from pathlib import Path

import faiss
import numpy as np

from search import CATEGORIES, SEEDS, NVALID, NTEST, check, csv_write, get_inputs, sha256, top_for_user, valid

EF_SEARCH = 160
EF_CONSTRUCTION = 40


def graph_stats(index, rare_exact, exact):
    offsets = faiss.vector_to_array(index.hnsw.offsets).astype(np.int64, copy=False)
    neighbors = faiss.rev_swig_ptr(index.hnsw.neighbors.data(), index.hnsw.neighbors.size())
    check(len(offsets) == index.ntotal + 1 and offsets[-1] == len(neighbors), "Invalid HNSW offsets")
    starts = offsets[:-1]
    width = index.hnsw.nb_neighbors(0)
    indegree = np.zeros(index.ntotal, dtype=np.int64)
    for i in range(0, index.ntotal, 4096):
        rows = neighbors[starts[i:i+4096, None] + np.arange(width)]
        arcs = rows[rows >= 0]
        np.add.at(indegree, arcs, 1)
    exact_incoming = indegree[exact]
    return dict(catalog_items=index.ntotal, base_edges=int(indegree.sum()),
                rare_slot_incoming_sum=int(exact_incoming[rare_exact].sum()),
                other_slot_incoming_sum=int(exact_incoming[~rare_exact].sum()))


def run(work, out, category, seed, m_values=(32, 64)):
    split, ev, items, queries, seen, truth, exact = get_inputs(work, category, seed)
    folder = work/category
    archive = folder/str(seed)/"hnsw.faiss"
    check(sha256(archive) == ev["index_sha256"], "M=32 index does not match archived model")
    check(sha256(folder/"items.i32") == split["split_sha256"]["items.i32"], "Reviewer counts changed")
    degree = np.bincount(np.memmap(folder/"items.i32", dtype=np.int32, mode="r"), minlength=len(items))
    check(len(degree) == len(items) and degree.min() > 0, "Invalid reviewer counts")
    graphs = {}
    for m in m_values:
        if m == 32:
            graph = faiss.read_index(str(archive))
        else:
            graph = faiss.IndexHNSWFlat(items.shape[1], m, faiss.METRIC_INNER_PRODUCT)
            graph.hnsw.efConstruction = EF_CONSTRUCTION
            graph.add(items)
        graphs[m] = graph
        print(f"{category}/{seed}: M={m} graph ready", flush=True)
    exact = exact[NVALID:]
    rare = degree[exact] <= 5
    assert len(exact) == NTEST and split['validation']['users'] == NVALID
    tops = {}
    counts = {}
    for m, graph in graphs.items():
        check(graph.ntotal == len(items) and graph.metric_type == faiss.METRIC_INNER_PRODUCT and
              graph.hnsw.efConstruction == EF_CONSTRUCTION and graph.hnsw.nb_neighbors(0) == 2*m and
              graph.hnsw.nb_neighbors(1) == m, "Unexpected index configuration")
        graph.hnsw.efSearch = EF_SEARCH
        tops[m] = np.empty_like(exact)
        counts[m] = graph_stats(graph, rare, exact)
        counts[m]["distance_evaluations"] = 0
    for u in range(NTEST):
        j = NVALID+u
        for m in m_values:
            before = faiss.cvar.hnsw_stats.ndis
            tops[m][u] = top_for_user(graphs[m], queries[j:j+1], seen[j])
            counts[m]["distance_evaluations"] += faiss.cvar.hnsw_stats.ndis - before
    rows = []
    for m, top in tops.items():
        valid(top, len(items))
        matched = (exact[:,:,None] == top[:,None,:]).any(axis=2)
        shared = int(np.count_nonzero(matched & rare))
        other = int(np.count_nonzero(matched & ~rare))
        hits = sum(int(np.isin(t, prediction).sum()) for t,prediction in zip(truth[NVALID:],top,strict=True))
        rows.append(dict(category=category, seed=seed, M=m, efSearch=EF_SEARCH, efConstruction=EF_CONSTRUCTION,
                         test_users=NTEST, rare_slots=int(rare.sum()), rare_recovered=shared,
                         other_slots=int((~rare).sum()), other_recovered=other, future_hits=hits,
                         **counts[m]))
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out/f"{category}_{seed}.csv", rows)
    print(f"{category}/{seed}: evaluation complete", flush=True)


def summarize(root, m_values=(32, 64), previous=None):
    rows = []
    for category in CATEGORIES:
        for seed in SEEDS:
            case = []
            for folder in (root, previous) if previous else (root,):
                with (folder/f"{category}_{seed}.csv").open() as f:
                    case.extend(csv.DictReader(f))
            check(sorted(int(r["M"]) for r in case) == sorted(m_values), "Missing or repeated M value")
            for row in case:
                check(row["category"] == category and int(row["seed"]) == seed and
                      int(row["efSearch"]) == EF_SEARCH and int(row["efConstruction"]) == EF_CONSTRUCTION and
                      int(row["test_users"]) == NTEST and int(row["rare_slots"]) + int(row["other_slots"]) == 10*NTEST,
                      "Incompatible run settings")
            for key in ("catalog_items", "rare_slots", "other_slots"):
                check(len({r[key] for r in case}) == 1, f"Unpaired inputs: {key}")
            rows.extend(case)
    summary = []
    for category in CATEGORIES:
        for m in m_values:
            arm = [r for r in rows if r["category"] == category and int(r["M"]) == m]
            check(sorted(int(r['seed']) for r in arm)==list(SEEDS), "Incomplete models")
            def count(key):
                return sum(int(r[key]) for r in arm)

            summary.append(dict(category=category,M=m,rare_recovery=count("rare_recovered")/count("rare_slots"),
                      other_recovery=count("other_recovered")/count("other_slots"),
                      overall_overlap=(count("rare_recovered")+count("other_recovered"))/(10*count("test_users")),
                      mean_base_edges_per_item=count("base_edges")/count("catalog_items"),
                      mean_incoming_per_rare_slot=count("rare_slot_incoming_sum")/count("rare_slots"),
                      mean_incoming_per_other_slot=count("other_slot_incoming_sum")/count("other_slots"),
                      mean_distance_evaluations=count("distance_evaluations")/count("test_users"),
                      future_hits=count("future_hits")))
    for m in m_values:
        arm = [r for r in summary if r["M"]==m and r["category"] in CATEGORIES]
        avg = {k:np.mean([r[k] for r in arm]) for k in arm[0] if k not in ("category","M","future_hits")}
        summary.append(dict(category="All (equal category means; hits summed)",M=m,**avg,
                            future_hits=sum(r["future_hits"] for r in arm)))
    csv_write(root/"summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work/rq1-all-history"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--m-values", nargs="+", type=int, choices=(32,64,128), default=[32,64])
    parser.add_argument("--previous", type=Path, help="Also read earlier per-seed arms when summarizing")
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if len(set(args.m_values)) != len(args.m_values):
        parser.error("M values must be distinct")
    if args.previous and not args.summarize:
        parser.error("--previous is only used with --summarize")
    if args.out is None:
        args.out = Path("runs") / "_".join(f"m{m}" for m in args.m_values)
    if args.summarize:
        summarize(args.out, args.m_values, args.previous)
    elif args.category and args.seed:
        check(faiss.__version__ == "1.15.1", "Use the archived Faiss 1.15.1 environment")
        faiss.omp_set_num_threads(1)
        run(args.work, args.out, args.category, args.seed, args.m_values)
    else:
        parser.error("Supply --category and --seed, or --summarize")
