"""Build the missing graphs for the paired path and latency experiments."""
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from scipy.sparse import csr_matrix

from hnsw_hybrid_build import WEIGHT, make_graph, training_features
from hnsw_hybrid_search import WORK
from search import check, get_inputs, csv_write

def directory(category, seed):
    return Path("runs/hybrid_path_latency") / category / str(seed)

def shuffled_features(features, seed):
    ptr, reviewers, norm, mask, textptr, terms, weights = features
    degree = np.diff(ptr)
    lengths = np.diff(textptr)
    degree_bin = np.where(degree <= 5, degree, 6 + np.floor(np.log2(degree)).astype(int))
    length_bin = np.floor(np.log2(lengths + 1)).astype(int)
    order = np.lexsort((np.random.default_rng(seed).random(len(degree)), length_bin, degree_bin))
    boundaries = np.flatnonzero((np.diff(degree_bin[order]) != 0) | (np.diff(length_bin[order]) != 0)) + 1
    perm = np.arange(len(order))
    for group in np.split(order, boundaries):
        perm[group] = np.roll(group, 1)
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(order)))
    np.testing.assert_array_equal(degree_bin, degree_bin[perm])
    np.testing.assert_array_equal(length_bin, length_bin[perm])
    matrix = csr_matrix((weights, terms, textptr), shape=(len(order), int(terms.max())+1))[perm]
    return (ptr, reviewers, norm, mask, matrix.indptr, matrix.indices, matrix.data), perm

def main(category, seed):
    out = directory(category, seed)
    out.mkdir(parents=True, exist_ok=True)
    split, _, vectors, *_ = get_inputs(WORK, category, seed)
    features = training_features(category, WORK/category, split)
    muted = (*features[:3], np.zeros_like(features[3]), *features[4:])
    shuffle, perm = shuffled_features(muted, seed)
    csv_write(out/"shuffle.csv", [dict(items=len(perm), moved=int((perm!=np.arange(len(perm))).sum()))])
    faiss.omp_set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    for arm, data, weight in (("base", muted, 0.), ("text", muted, WEIGHT),
                              ("shuffle", shuffle, WEIGHT), ("review", features, 0.)):
        path = out / (arm+".faiss")
        if not path.exists():
            graph = make_graph(vectors, data, weight)
            check(graph.ntotal == len(vectors), "incomplete graph")
            faiss.write_index(graph, str(path.with_suffix(".tmp")))
            path.with_suffix(".tmp").replace(path)
        print(category, seed, arm, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
