"""Score every held-out rare Exact slot and record its base-layer predecessor stages."""
import ctypes as ct
import sys
from pathlib import Path

import faiss
import numpy as np
from scipy.sparse import csr_matrix

from check_hybrid_path import check_hybrid_path
from hnsw_direct_top10 import direct_search
from hnsw_hybrid_search import Search, WORK
from hybrid_path_graphs import directory
from improve_hits import counts
from search import NVALID, check, get_inputs, save_arrays


def incoming(graph):
    h = graph.hnsw
    width = h.nb_neighbors(0)
    offsets = faiss.vector_to_array(h.offsets)[:-1].astype(np.int64)
    edges = faiss.vector_to_array(h.neighbors)[offsets[:, None] + np.arange(width)]
    used = edges >= 0
    ptr = np.r_[0, used.sum(1).cumsum()].astype(np.int32)
    cols = edges[used]
    mat = csr_matrix((np.ones(len(cols), np.uint8), cols, ptr), shape=(len(ptr)-1,)*2)
    return mat.tocsc()


def evaluate(cat, seed):
    faiss.omp_set_num_threads(1)
    out = directory(cat, seed)
    split, _, _, queries, seen, _, _ = get_inputs(WORK, cat, seed)
    degree = counts(WORK/cat, split)[1]
    signals = Search(cat, degree)
    native, mask, ids, scores = direct_search(signals)
    lib = ct.CDLL(str(Path(__file__).resolve().parents[1]/"runs/hybrid-path-latency/path.so"))
    signals.lib = lib
    trace, trace_mask, trace_ids, trace_scores = direct_search(signals)
    lib.path_reset.argtypes = []
    lib.path_reset.restype = None
    lib.path_read.argtypes = [ct.c_int, ct.c_void_p, ct.c_int]
    buffers = np.empty((2, len(degree)), np.int32)
    with np.load(Path("runs/fixed_score")/cat/str(seed)/"paired.npz") as ref:
        exact, rare = ref["exact"], ref["exact_rare"]
        np.testing.assert_array_equal(ref["users"], signals.users[NVALID:])
    np.testing.assert_array_equal(rare, degree[exact] <= 5)
    results = {}
    for arm, previous in (("base","neither"), ("text","text"), ("shuffle",None)):
        graph = faiss.read_index(str(out/(arm+".faiss")))
        graph.hnsw.efSearch = 160
        predecessors = incoming(graph)
        stages = np.zeros((*rare.shape, 5), bool)
        staged = np.zeros((2,len(degree)), np.int32)
        same_archive, compared = 0, 0
        if previous:
            with np.load(Path("runs/build_signal_ablation")/cat/str(seed)/"paired.npz") as old:
                archived = old[previous]
        for row in np.flatnonzero(rare.any(1)):
            i = row + NVALID
            signals.set_profile(i)
            trace_mask[seen[i]] = mask[seen[i]] = 1
            native(graph, queries[i], True, 32.)
            lib.path_reset()
            trace(graph, queries[i], True, 32.)
            np.testing.assert_array_equal(trace_ids, ids)
            np.testing.assert_array_equal(trace_scores.view(np.uint32), scores.view(np.uint32))
            logged = []
            for level, buffer in enumerate(buffers):
                n = lib.path_read(level, buffer.ctypes.data, len(buffer))
                check(n > 0, "Empty or overflowing path")
                logged.append(buffer[:n])
                staged[level, buffer[:n]] = row+1
            targets = exact[row,rare[row]]
            found, opened = [], []
            for target in targets:
                sources = predecessors.indices[predecessors.indptr[target]:predecessors.indptr[target+1]]
                touched = (staged[:,sources] == row+1).any(1)
                found.append(touched[0])
                opened.append(touched[1])
            found, opened = np.array(found), np.array(opened)
            scored = staged[0,targets] == row+1
            entry = targets == logged[0][0]
            returned = np.isin(targets, ids)
            check(np.all(scored == (opened | entry)) and np.all(~returned | scored)
                  and np.all(~opened | found), "Invalid path stages")
            if compared % 500 == 0:
                check_hybrid_path(graph, targets, *logged, ids, found, opened)
            if previous:
                same_archive += np.array_equal(archived[row], ids)
            compared += 1
            stages[row,rare[row]] = np.column_stack((found,opened,scored,returned,entry))
            trace_mask[seen[i]] = mask[seen[i]] = 0
            signals.clear_profile(i)
        print(cat, seed, arm, "users with rare slots", compared, "exact archive lists", same_archive, flush=True)
        results[arm] = stages
    save_arrays(out/"stages.npz", users=signals.users[NVALID:], exact=exact, rare=rare, **results)

if __name__ == "__main__":
    evaluate(sys.argv[1], int(sys.argv[2]))
