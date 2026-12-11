"""Independently check incoming-route flags by reading forward HNSW layer-zero lists."""
import faiss
import numpy as np


def check_hybrid_path(graph, exact_target_ids, scored_level0_ids, expanded_level0_ids,
                      top10_returned, discovered_flags, expanded_flags):
    """scored_level0_ids includes the level-zero entry; arrays use catalog integer IDs."""
    targets, scored, expanded, returned = (np.asarray(x, dtype=np.intp) for x in
                                           (exact_target_ids, scored_level0_ids,
                                            expanded_level0_ids, top10_returned))
    hnsw = graph.hnsw
    starts = faiss.rev_swig_ptr(hnsw.offsets.data(), hnsw.offsets.size())
    edges = faiss.rev_swig_ptr(hnsw.neighbors.data(), hnsw.neighbors.size())
    width = np.arange(hnsw.nb_neighbors(0), dtype=np.intp)
    for ids in (targets, scored, expanded, returned):
        if ids.ndim != 1 or np.any((ids < 0) | (ids >= graph.ntotal)):
            raise AssertionError("Invalid catalog ID in trace")
    if not np.isin(expanded, scored).all() or not np.isin(returned, scored).all():
        raise AssertionError("Returned or expanded item absent from level-zero scores")
    for sources, flags in ((scored, discovered_flags), (expanded, expanded_flags)):
        neighbors = edges[starts[sources].astype(np.intp)[:, None] + width]
        np.testing.assert_array_equal(np.isin(targets, neighbors), flags)
    # Single-entry search can score its level-zero entry without opening an incoming edge.
    no_incoming = np.setdiff1d(scored, neighbors)
    if no_incoming.size > 1:
        raise AssertionError("Multiple scored items without an expanded predecessor")


def self_check():
    index = faiss.IndexHNSWFlat(2, 2)
    index.add(np.arange(12, dtype=np.float32).reshape(6, 2))
    hnsw = index.hnsw
    starts = faiss.vector_to_array(hnsw.offsets)
    edges = np.full(hnsw.neighbors.size(), -1, dtype=np.int32)
    # 0 is the level-zero entry, 1 was found and expanded, 2 was found but not opened.
    for item, neighbors in ((0, [1, 2]), (1, [3]), (2, [4]), (3, [3])):
        start = int(starts[item])
        edges[start:start + len(neighbors)] = neighbors
    faiss.copy_array_to_vector(edges, hnsw.neighbors)
    args = (index, [0, 2, 3, 4, 5], [0, 1, 2, 3], [0, 1], [0, 2, 3])
    found, opened = [False, True, True, True, False], [False, True, True, False, False]
    check_hybrid_path(*args, found, opened)
    # A traversed self-loop should count when it exists.
    check_hybrid_path(index, [3], [3], [3], [3], [True], [True])
    for flag_set, position in ((0, 0), (1, 3)):
        bad = [found.copy(), opened.copy()]
        bad[flag_set][position] = not bad[flag_set][position]
        try:
            check_hybrid_path(*args, *bad)
        except AssertionError:
            continue
        raise AssertionError("Deliberately incorrect route flag passed")
    print("Path oracle passed the entry, directed-edge and false-flag checks.")


if __name__ == "__main__":
    self_check()
