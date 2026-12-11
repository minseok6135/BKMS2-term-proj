"""Measure the two construction signals holding hybrid query scores and Exact top tens fixed."""
import argparse
import os
from pathlib import Path

import faiss
import numpy as np

from hnsw_direct_top10 import direct_search
from hnsw_hybrid_build import WEIGHT, make_graph, training_features
from hnsw_hybrid_search import WORK, Search
from improve_hits import counts
from search import CATEGORIES, K, NTEST, NVALID, SEEDS, check, get_inputs, save_arrays, valid


def evaluate(category, seed):
    folder = WORK / category
    previous = Path("runs/fixed_score") / category / str(seed)
    out = Path("runs/build_signal_ablation") / category / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    split, _, vectors, queries, seen, truth, _ = get_inputs(WORK, category, seed)
    degree = counts(folder, split)[1]
    signals = Search(category, degree)
    features = training_features(category, folder, split)
    # Zero overlap masks force reviewer cosine to zero and preserve the degree-based text gate.
    no_review = (*features[:3], np.zeros_like(features[3]), *features[4:])
    with np.load(previous / "paired.npz") as data:
        np.testing.assert_array_equal(data["users"], signals.users[NVALID:])
        np.testing.assert_array_equal(data["exact_rare"], degree[data["exact"]] <= 5)
        stock_lists = data["original_graph"]
        both_lists = data["hybrid_graph"]
    both = faiss.read_index(str(previous / "hybrid_graph.faiss"))
    stock = faiss.read_index(str(previous / "original_graph.faiss"))
    both.hnsw.efSearch = 160
    faiss.omp_set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    graphs, lists = {}, {}
    for name, inputs, weight in (("neither", no_review, 0.), ("review", features, 0.),
                                 ("text", no_review, WEIGHT)):
        graph = make_graph(vectors, inputs, weight)
        graph.hnsw.efSearch = 160
        np.testing.assert_array_equal(faiss.vector_to_array(graph.hnsw.levels),
                                      faiss.vector_to_array(both.hnsw.levels))
        check(graph.hnsw.entry_point == both.hnsw.entry_point and graph.ntotal == len(degree)
              and graph.hnsw.efConstruction == 40 and graph.hnsw.nb_neighbors(0) == 64,
              "Graph configuration changed")
        if name == "neither":
            stock_equal = np.array_equal(faiss.vector_to_array(graph.hnsw.neighbors),
                                         faiss.vector_to_array(stock.hnsw.neighbors))
            if stock_equal:
                lists[name] = stock_lists
                continue
        graphs[name] = graph
        lists[name] = np.empty((NTEST, K), dtype=np.int32)
        print(category, seed, name, "built", flush=True)

    faiss.omp_set_num_threads(1)
    search, mask, ids, _ = direct_search(signals)
    for row, i in enumerate(range(NVALID, len(queries))):
        signals.set_profile(i)
        mask[seen[i]] = 1
        if row % 500 == 0:
            search(both, queries[i], True, WEIGHT)
            np.testing.assert_array_equal(ids, both_lists[row])
        for name, graph in graphs.items():
            search(graph, queries[i], True, WEIGHT)
            check(not mask[ids].any(), "Seen item returned")
            lists[name][row] = ids
        mask[seen[i]] = 0
        signals.clear_profile(i)
    arrays = {}
    for name, result in lists.items():
        valid(result, len(degree))
        hits = np.stack([np.isin(items, future) for items, future in
                         zip(result, truth[NVALID:], strict=True)])
        arrays[name + "_hits"] = hits
        arrays[name + "_rare_hit_counts"] = (hits & (degree[result] <= 5)).sum(1)
    save_arrays(out / "paired.npz", users=signals.users[NVALID:], stock_equal=stock_equal,
                **lists, **arrays)
    print(category, seed, "stock graph identical:", stock_equal, "finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    evaluate(args.category, args.seed)
