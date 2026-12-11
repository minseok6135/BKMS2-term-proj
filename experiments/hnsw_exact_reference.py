"""Exhaustive full-catalog reference for the final HNSW recommendation score.

Run each category, then 'report', from the repository root in the experiment
environment. Each query scores every training item before removing seen items.
"""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from hnsw_direct_top10 import direct_search
from hnsw_hybrid_build import DEST as BUILT
from hnsw_hybrid_build import WEIGHT
from hnsw_hybrid_search import WORK, Search
from improve_hits import counts, read_csv
from scipy.sparse import csr_matrix
from search import CATEGORIES, NTEST, NVALID, SEEDS, K, check, csv_write, get_inputs

OUT = Path("runs/hnsw_exact_reference")
ARMS = ("original_exact", "hybrid_exact", "hybrid_hnsw")
BLOCK = 64


def hybrid_text_matrices(signals):
    rare_ids = np.flatnonzero(signals.rare)
    width = len(signals.profile)
    products = csr_matrix((signals.iv, signals.ii, signals.ip), shape=(len(signals.rare), width))
    term_items = products[rare_ids].T.tocsr()
    profiles = csr_matrix((signals.pv, signals.pi, signals.pp), shape=(len(signals.users), width))
    return rare_ids, term_items, profiles


def exact_batches(signals, text, vectors, queries, seen):
    """Yield exhaustive hybrid scores with seen items excluded and the shared top ten."""
    rare_ids, term_items, profiles = text
    for start in range(NVALID, len(queries), BLOCK):
        stop = min(start + BLOCK, len(queries))
        scores = queries[start:stop] @ vectors.T
        cosines = profiles[start:stop] @ term_items
        for j, i in enumerate(range(start, stop)):
            # Use the identical reviewer bonuses, rare-only TF-IDF, and seen filter.
            _, rare_peers, common_peers = signals.user_slices(i)
            scores[j, signals.ri[rare_peers]] += 32 * signals.rv[rare_peers]
            scores[j, signals.ci[common_peers]] += 32 * signals.cv[common_peers]
            part = slice(cosines.indptr[j], cosines.indptr[j + 1])
            scores[j, rare_ids[cosines.indices[part]]] += WEIGHT * cosines.data[part]
            scores[j, seen[i]] = -np.inf

        exact_scores, exact_ids = faiss.kmax(scores, K)
        yield start, stop, scores, exact_scores, exact_ids


def evaluate(cat):
    faiss.omp_set_num_threads(1)
    folder = WORK / cat
    degree = counts(folder, json.loads((folder / "split.json").read_text()))[1]
    signals = Search(cat, degree)
    text = hybrid_text_matrices(signals)
    with np.load(folder / "cohort.npz") as cohort:
        np.testing.assert_array_equal(cohort["users"], signals.users)
    lookup, mask, hnsw_ids, hnsw_scores = direct_search(signals)
    rows = []
    for seed in SEEDS:
        _, _, vectors, queries, seen, truth, original = get_inputs(WORK, cat, seed)
        graph = faiss.read_index(str(BUILT / cat / f"{seed}.faiss"))
        graph.hnsw.efSearch = 160
        measured = np.zeros((NTEST, len(ARMS), 2), np.int32)
        rare_exact_slots = rare_recovered = common_recovered = 0
        for start, stop, scores, exact_scores, exact_ids in exact_batches(signals, text, vectors, queries, seen):
            for j, i in enumerate(range(start, stop)):
                signals.set_profile(i)
                mask[seen[i]] = 1
                lookup(graph, queries[i], True, WEIGHT)
                np.testing.assert_allclose(scores[j, hnsw_ids], hnsw_scores, atol=2e-5, rtol=1e-5)
                check(exact_scores[j, -1] + 2e-5 >= hnsw_scores[-1], "Invalid exhaustive cutoff")
                check(
                    np.unique(exact_ids[j]).size == K and not mask[exact_ids[j]].any(),
                    "Invalid exhaustive top ten",
                )
                signals.clear_profile(i)
                mask[seen[i]] = 0
                exact_rare = degree[exact_ids[j]] <= 5
                recovered = np.isin(exact_ids[j], hnsw_ids)
                rare_exact_slots += np.count_nonzero(exact_rare)
                rare_recovered += np.count_nonzero(recovered & exact_rare)
                common_recovered += np.count_nonzero(recovered & ~exact_rare)
                for arm, ids in enumerate((original[i], exact_ids[j], hnsw_ids)):
                    hit = np.isin(ids, truth[i])
                    rare = degree[ids] <= 5
                    measured[i - NVALID, arm] = ((hit & rare).sum(), (hit & ~rare).sum())
        with np.load(BUILT / cat / f"test_{seed}.npz") as archive:
            np.testing.assert_array_equal(archive["users"], signals.users[NVALID:])
            np.testing.assert_array_equal(measured[:, 2], archive["build_and_search"][:, :2])
        for arm, (rare, common) in zip(ARMS, measured.sum(axis=0), strict=True):
            rows.append(
                {
                    "category": cat,
                    "seed": seed,
                    "arm": arm,
                    "users": NTEST,
                    "rare_hits": rare,
                    "common_hits": common,
                    "hybrid_overlap_slots": rare_recovered + common_recovered
                    if arm == "hybrid_hnsw"
                    else "",
                    "exact_rare_slots": rare_exact_slots if arm == "hybrid_hnsw" else "",
                    "exact_common_slots": NTEST * K - rare_exact_slots
                    if arm == "hybrid_hnsw"
                    else "",
                    "recovered_rare_slots": rare_recovered if arm == "hybrid_hnsw" else "",
                    "recovered_common_slots": common_recovered if arm == "hybrid_hnsw" else "",
                }
            )
        print(cat, seed, measured.sum(axis=0).tolist(), flush=True)
    csv_write(OUT / f"{cat}.csv", rows)


def report():
    cases = [r for cat in CATEGORIES for r in read_csv(OUT / f"{cat}.csv")]
    check(
        {(r["category"], int(r["seed"]), r["arm"]) for r in cases}
        == {(c, s, a) for c in CATEGORIES for s in SEEDS for a in ARMS}
        and len(cases) == len(CATEGORIES) * len(SEEDS) * len(ARMS),
        "Incomplete experiment",
    )
    summary = []
    for scope in (*CATEGORIES, "All"):
        for arm in ARMS:
            part = [
                r for r in cases if r["arm"] == arm and (scope == "All" or r["category"] == scope)
            ]
            users, rare, common = (
                sum(int(r[k]) for r in part) / len(SEEDS)
                for k in ("users", "rare_hits", "common_hits")
            )
            overlap = (
                sum(int(r["hybrid_overlap_slots"]) for r in part) / (len(SEEDS) * users * K)
                if arm == "hybrid_hnsw"
                else ""
            )
            recovery = {}
            for group in ("rare", "common"):
                # As on page 4, pool all three seeds within each category,
                # then give each category equal weight in the overall result.
                ratios = []
                if arm == "hybrid_hnsw":
                    for category in sorted({r["category"] for r in part}):
                        category_rows = [r for r in part if r["category"] == category]
                        denominator = sum(int(r[f"exact_{group}_slots"]) for r in category_rows)
                        numerator = sum(int(r[f"recovered_{group}_slots"]) for r in category_rows)
                        check(
                            0 <= numerator <= denominator and denominator > 0,
                            f"Invalid {group} recovery counts for {category}",
                        )
                        ratios.append(numerator / denominator)
                recovery[f"hybrid_exact_{group}_recovery"] = np.mean(ratios) if ratios else ""
            summary.append(
                {
                    "scope": scope,
                    "arm": arm,
                    "users": int(users),
                    "rare_hits": rare,
                    "common_hits": common,
                    "total_hits": rare + common,
                    "precision10": (rare + common) / (users * K),
                    "hybrid_exact_overlap": overlap,
                    **recovery,
                }
            )
    csv_write(Path("data/hnsw_exact_reference_by_seed.csv"), cases)
    csv_write(Path("data/hnsw_exact_reference.csv"), summary)
    print(summary[-3:])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*CATEGORIES, "report"))
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report()
    else:
        evaluate(args.stage)
