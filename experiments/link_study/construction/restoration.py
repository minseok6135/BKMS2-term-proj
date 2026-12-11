"""Paired interventions on level-zero routes, with a stock-search identity check."""
import hashlib
import json
from collections import defaultdict

import faiss
import numpy as np

from run import CATEGORIES, check, csv_write, get_inputs, library
from intervention import incoming_sources, sample_slots, writable_graph

SAMPLE_SEED = 20261208


def dropped_by_source_and_target(path, n, targets):
    log = np.fromfile(path, np.int32).reshape(-1, 2)
    # Keep all historical alternatives at sources that once led to a sampled target.
    wanted = np.zeros(n, dtype=bool)
    wanted[list(targets)] = True
    relevant = log[wanted[log[:, 1]]]
    by_target = defaultdict(list)
    for source, target in relevant:
        by_target[int(target)].append(int(source))
    wanted.fill(False)
    wanted[relevant[:, 0]] = True
    kept = log[wanted[log[:, 0]]]
    order = np.argsort(kept[:, 0], kind="stable")
    ordered = kept[order]
    counts = np.bincount(ordered[:, 0], minlength=n)
    offsets = np.r_[0, counts.cumsum()]
    return by_target, ordered[:, 1], offsets


def restoration_plan(target, by_target, historical, offsets, items, starts, neighbors, width, rng):
    """Up to 32 randomly ordered eligible sources, before examining any test query."""
    plan = []
    for src in rng.permutation(by_target[target]):
        past = historical[offsets[src]:offsets[src+1]]
        adj = neighbors[starts[src]:starts[src]+width]
        live = adj[adj >= 0]
        check(target not in live, "Previously evicted target is already live")
        if not len(live) or len(past) < 2:
            continue
        options = past[past != target]
        if not len(options):
            continue
        score = items[src] @ items[target]
        scores = items[options] @ items[src]
        best = np.argmin(np.abs(scores-score))
        control = options[best]
        check(control not in live and control != src, "Invalid natural restoration control")
        live_scores = items[live] @ items[src]
        span = float(np.ptp(live_scores))
        if abs(scores[best]-score) > 0.10 * span:
            continue
        # Both arms replace the same live edge in the same original position.
        removed = np.argmin(np.abs(live_scores - (score+scores[best])/2))
        plan.append((starts[src]+removed, control))
        if len(plan) == 32:
            break
    p = np.asarray(plan, dtype=np.int64).reshape(-1, 2)
    check(len(np.unique(p[:, 0])) == len(p), "Duplicate restoration source")
    return p[:, 0], p[:, 1]


def route_swap(entry, target, incoming, items, starts, neighbors, width, rng, query):
    """Move an existing arrow to an expanded source, fixing every degree."""
    entry_row = neighbors[starts[entry]:starts[entry]+width]
    first = entry_row[entry_row>=0]
    check(target not in first and target != entry, "Target was already reachable at the base entry")
    for j in rng.permutation(len(incoming)):
        source, target_col = incoming[j]
        other = neighbors[starts[source]:starts[source]+width]
        other = other[other>=0]
        check(other[target_col] == target and source != entry, "Inconsistent predecessor")
        xcols = np.flatnonzero(~np.isin(first, np.r_[other,source]))
        ccols = np.flatnonzero(~np.isin(other, np.r_[first,entry,target]))
        if not len(xcols) or not len(ccols):
            continue
        # A->X, B->T becomes A->T, B->X. The placebo swaps X with C, another B neighbor.
        xcol = rng.choice(xcols)
        ccol = ccols[np.argmin(np.abs(items[other[ccols]] @ items[entry] - items[target] @ items[entry]))]
        a = starts[entry]+xcol
        b = starts[source]
        x, c = int(first[xcol]), int(other[ccol])
        try:
            neighbors[a], neighbors[b+target_col] = target, x
            treated = query()[2]
            neighbors[b+target_col] = target
            neighbors[a], neighbors[b+ccol] = c, x
            control = query()[2]
        finally:
            neighbors[a], neighbors[b+target_col], neighbors[b+ccol] = x, target, c
        return treated, control
    return -1, -1


def measure(args, path):
    split, _, items, queries, seen, _, exact = get_inputs(args.work, args.category, args.seed)
    nval = split["validation"]["users"]
    queries, seen, exact = queries[nval:], seen[nval:], exact[nval:]
    with open(path/"build.json") as f:
        build = json.load(f)
    source_graph = (args.work/args.category/str(args.seed)/"hnsw.faiss" if build["matching_archived_adjacency"]
                    else path/"rebuilt.faiss")
    graph = faiss.read_index(str(source_graph))
    graph.hnsw.efSearch = 160
    deg = np.bincount(np.memmap(args.work/args.category/"items.i32", np.int32, "r"), minlength=len(items))
    rows = sample_slots(exact, deg, 400, args.category, args.seed, SAMPLE_SEED)
    targets = {row["target"] for row in rows}
    nb, starts, width = writable_graph(faiss, graph)
    columns = np.arange(width)
    initial = hashlib.sha256(nb).digest()
    live_by_target = incoming_sources(nb, starts, width, targets)
    past_src, history, offsets = dropped_by_source_and_target(path/"evictions.bin", len(items), targets)
    plans = {}
    cat = CATEGORIES.index(args.category)
    for target in sorted(targets):
        rng = np.random.default_rng([SAMPLE_SEED, 1, cat, args.seed, target])
        plans[target] = restoration_plan(target, past_src, history, offsets, items, starts, nb, width, rng)
    native = library(args.lib)
    expansions = np.empty(len(items), dtype="int32")
    for row in rows:
        user, target = row["test_row"], row["target"]
        q, prior = queries[user:user+1], seen[user]
        k = min(len(items), 10+len(prior))
        def query():
            ds, ids = graph.search(q, k)
            top = ids[0][(ids[0] >= 0) & ~np.isin(ids[0], prior)][:10]
            return ds[0], ids[0], int(target in top)
        ds, ids, hit = query()
        traced_scores = np.empty(k, np.float32)
        traced_ids = np.empty(k, np.int64)
        nstep = native.study_path(int(graph.this), q.ctypes.data, k, traced_scores.ctypes.data,
                                  traced_ids.ctypes.data, expansions.ctypes.data, len(expansions))
        check(nstep > 0 and np.array_equal(traced_ids, ids) and
              np.array_equal(traced_scores.view(np.uint32), ds.view(np.uint32)), "Native trace changed output")
        expanded = expansions[:nstep]
        entry = expanded[0]
        incoming = live_by_target.get(target, np.empty((0, 2), dtype=int))
        sources = incoming[:, 0]
        base = nb[starts[expanded, None] + columns]
        near = np.intersect1d(sources, base[base >= 0])
        expanded_preds = np.intersect1d(sources, expanded)
        scored = int(target == entry or target in base)
        check(scored == int(target == entry or len(expanded_preds)>0) and scored >= hit, "Route invariant failed")
        # An entry source might itself have no incoming route from the other expansions.
        seen_sources = len(near) + int(entry in sources and entry not in near)
        route = ("scored" if scored else "no_incoming" if not len(sources) else
                 "predecessor_scored_unexpanded" if seen_sources else "no_predecessor_scored")
        row.update(category=args.category, seed=args.seed, baseline=hit, scored=scored, route=route,
                   incoming=len(sources), scored_predecessors=seen_sources, expanded_predecessors=len(expanded_preds))
        if not hit:
            graph.hnsw.efSearch = 480
            row["wide"] = query()[2]
            graph.hnsw.efSearch = 160
        else:
            row["wide"] = -1
        row["degree_swap_target"] = row["degree_swap_control"] = -1
        if not scored:
            rng = np.random.default_rng([SAMPLE_SEED, 2, cat, args.seed, user, target])
            row["degree_swap_target"], row["degree_swap_control"] = route_swap(
                entry, target, incoming, items, starts, nb, width, rng, query)
        positions, controls = plans[target]
        row["restored_edges"] = len(positions)
        original = nb[positions].copy()
        try:
            nb[positions] = target
            row["restore_target"] = query()[2]
            nb[positions] = controls
            row["restore_control"] = query()[2]
        finally:
            nb[positions] = original
    check(hashlib.sha256(nb).digest() == initial, "Modified graph was not restored")
    csv_write(path/"queries.csv", rows)
    print(args.category, args.seed, "search verified", len(rows), flush=True)
