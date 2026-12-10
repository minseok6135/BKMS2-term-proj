"""Paired graph-construction experiment with one exhaustive hybrid reference per query."""
import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np

from exact import reconstruct
from hnsw_direct_top10 import direct_search
from hnsw_exact_reference import exact_batches, hybrid_text_matrices
from hnsw_hybrid_build import WEIGHT, make_graph, training_features
from hnsw_hybrid_search import WORK, Search
from improve_hits import counts
from search import CATEGORIES, K, NTEST, NVALID, SEEDS, check, get_inputs, save_arrays, valid


def evaluate(category, seed):
    folder = WORK / category
    reconstruct(category, seed, WORK)
    split, _, vectors, queries, seen, truth, _ = get_inputs(WORK, category, seed)
    degree = counts(folder, split)[1]
    signals = Search(category, degree)
    with np.load(folder / "cohort.npz") as cohort:
        np.testing.assert_array_equal(signals.users, cohort["users"])
    text = hybrid_text_matrices(signals)
    features = training_features(category, folder, split)
    dest = Path("runs/fixed_score") / category / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    graphs = {}
    faiss.omp_set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    for arm in ("original_graph", "hybrid_graph"):
        path = dest / (arm + ".faiss")
        if path.exists():
            graph = faiss.read_index(str(path))
        else:
            if arm == "original_graph":
                graph = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
                graph.hnsw.efConstruction = 40
                graph.add(vectors)
            else:
                graph = make_graph(vectors, features, WEIGHT)
            tmp = path.with_suffix(".tmp")
            faiss.write_index(graph, str(tmp))
            tmp.replace(path)
        check(graph.ntotal == len(vectors) and graph.hnsw.efConstruction == 40 and
              graph.hnsw.nb_neighbors(0) == 64, "Unexpected graph configuration")
        graph.hnsw.efSearch = 160
        graphs[arm] = graph
        print(category, seed, arm, "ready", flush=True)
    original, hybrid = graphs.values()
    np.testing.assert_array_equal(faiss.vector_to_array(original.hnsw.levels),
                                  faiss.vector_to_array(hybrid.hnsw.levels))
    check(original.hnsw.entry_point == hybrid.hnsw.entry_point, "Different entry points")
    check(not np.array_equal(faiss.vector_to_array(original.hnsw.neighbors),
                             faiss.vector_to_array(hybrid.hnsw.neighbors)), "Same graph edges")
    faiss.omp_set_num_threads(1)
    lookup, mask, ids, native_scores = direct_search(signals)
    lists = {arm: np.empty((NTEST, K), np.int32) for arm in ("exact", *graphs)}
    for start, stop, scores, top_scores, top_ids in exact_batches(signals, text, vectors, queries, seen):
        lists["exact"][start-NVALID:stop-NVALID] = top_ids
        for j, i in enumerate(range(start, stop)):
            signals.set_profile(i)
            mask[seen[i]] = 1
            for arm, graph in graphs.items():
                lookup(graph, queries[i], True, WEIGHT)
                np.testing.assert_allclose(native_scores, scores[j, ids], atol=2e-5, rtol=1e-5)
                check(not mask[ids].any() and native_scores[-1] <= top_scores[j, -1] + 2e-5,
                      "Invalid unseen top ten or inconsistent cutoff")
                lists[arm][i-NVALID] = ids
            mask[seen[i]] = 0
            signals.clear_profile(i)
    for top in lists.values():
        valid(top, len(degree))
    exact_rare = degree[lists["exact"]] <= 5
    hits = {arm + "_hits": np.stack([np.isin(ids, future) for ids, future in
                                      zip(top, truth[NVALID:], strict=True)])
            for arm, top in lists.items()}
    rare_hits = {arm + "_rare_hit_counts": ((degree[top] <= 5) & hits[arm + "_hits"]).sum(axis=1)
                 for arm, top in lists.items()}
    save_arrays(dest / "paired.npz", users=signals.users[NVALID:], exact_rare=exact_rare,
                **lists, **hits, **rare_hits)
    print(category, seed, "paired test queries", NTEST, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    evaluate(args.category, args.seed)
