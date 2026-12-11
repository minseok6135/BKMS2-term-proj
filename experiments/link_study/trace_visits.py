"""Trace one CPU Faiss 1.15.1 bounded IndexHNSWFlat IP search, single-threaded.

In faiss/impl/HNSW.cpp at tag v1.15.1, search_from_candidates_fixVT calls the
ID selector at the base entry and for every newly scored base neighbor before
testing the result threshold. An always-true selector therefore observes the
base candidates while preserving the native heap and stopping rule. For the
upper levels, replay greedy_update_nearest_impl with the native scalar and
four-at-a-time distance kernels and the stored neighbor order. The base entry,
total counted distances, and native output are checked for every query.
"""
import faiss
import numpy as np


def _upper_path(index, query):
    graph = index.hnsw
    offsets = faiss.rev_swig_ptr(graph.offsets.data(), graph.offsets.size())
    neighbors = faiss.rev_swig_ptr(graph.neighbors.data(), graph.neighbors.size())
    distance = index.storage.get_distance_computer()
    distance.set_query(faiss.swig_ptr(query))
    nearest = int(graph.entry_point)
    best = distance(nearest)
    upper = {nearest}
    calls = 0  # Faiss omits its initial scalar score at the global entry.
    scores = np.empty(4, dtype=np.float32)
    ptrs = tuple(faiss.swig_ptr(scores[i:]) for i in range(4))
    for level in range(graph.max_level, 0, -1):
        start = graph.cum_nb_neighbors(level)
        stop = graph.cum_nb_neighbors(level + 1)
        while True:
            previous = nearest
            offset = int(offsets[nearest])
            ids = neighbors[offset + start:offset + stop]
            end = np.flatnonzero(ids < 0)
            if end.size:
                ids = ids[:int(end[0])]
            ids = ids.tolist()
            calls += len(ids)
            upper.update(ids)
            whole = len(ids) // 4 * 4
            for i in range(0, whole, 4):
                block = ids[i:i+4]
                distance.distances_batch_4(*block, *ptrs)
                for candidate, score in zip(block, scores):
                    if score > best:
                        nearest, best = candidate, score
            for candidate in ids[whole:]:
                score = distance(candidate)
                if score > best:
                    nearest, best = candidate, score
            if nearest == previous:
                break
    return nearest, upper, calls


def trace_search(index, query, k, target):
    """Return native results and membership for one target, process-isolated."""
    if (faiss.__version__ != '1.15.1' or type(index) is not faiss.IndexHNSWFlat
            or index.metric_type != faiss.METRIC_INNER_PRODUCT
            or index.hnsw.search_method != faiss.HNSW.SM_DEFAULT
            or not index.hnsw.search_bounded_queue or faiss.omp_get_max_threads() != 1):
        raise ValueError('Trace requires Faiss 1.15.1, one thread and bounded default IndexHNSWFlat inner product')
    query = np.ascontiguousarray(query, dtype=np.float32)
    if query.ndim == 1:
        query = query[None, :]
    if query.shape != (1, index.d) or not 0 <= target < index.ntotal or not 0 < k <= index.ntotal:
        raise ValueError('Expected one query, a catalog target, and a valid k')
    k, target = int(k), int(target)
    before = faiss.cvar.hnsw_stats.ndis
    native_scores, native_ids = index.search(query, k)
    middle = faiss.cvar.hnsw_stats.ndis
    base = []

    def accept(item):
        base.append(item)
        return True

    selector = faiss.PyCallbackIDSelector(accept)
    params = faiss.SearchParametersHNSW()
    params.sel = selector
    params.efSearch = index.hnsw.efSearch
    params.check_relative_distance = index.hnsw.check_relative_distance
    params.bounded_queue = index.hnsw.search_bounded_queue
    scores, ids = index.search(query, k, params=params)
    native_ndis = int(middle - before)
    if (int(faiss.cvar.hnsw_stats.ndis - middle) != native_ndis
            or not np.array_equal(scores.view(np.uint32), native_scores.view(np.uint32))
            or not np.array_equal(ids, native_ids)):
        raise RuntimeError('Instrumented search differs from the native scores, IDs or distance count')
    entry, upper, upper_calls = _upper_path(index, query)
    base_nodes = set(base)
    if (not base or base[0] != entry or len(base) != len(base_nodes)
            or upper_calls + len(base) - 1 != native_ndis
            or any(i >= 0 and i not in base_nodes for i in ids[0])):
        raise RuntimeError('Traversal failed the native entry, visit count, or returned-item checks')
    rank = np.flatnonzero(ids[0] == target)
    in_base, in_upper = target in base_nodes, target in upper
    return dict(visited_base=in_base, visited_upper=in_upper, visited_any=in_base or in_upper,
                n_base_nodes=len(base_nodes), n_upper_nodes=len(upper), n_scored_nodes=len(base_nodes | upper),
                native_ndis=native_ndis, base_entry=entry, ids=ids[0], scores=scores[0],
                raw_rank=int(rank[0] + 1) if rank.size else 0)
