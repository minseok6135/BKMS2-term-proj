"""Matched test sensitivity sweep. Reuse the archived graph, vectors, and filtered Exact lists."""
import csv
import json
import os
from pathlib import Path

import faiss
import numpy as np


CATEGORIES = ("Health_and_Household","Toys_and_Games","Patio_Lawn_and_Garden","Arts_Crafts_and_Sewing")
GRID = (10,20,40,80,160,320,480)


def run(split, search_root, category, seed):
    from search import NVALID, get_inputs, sha256, top_for_user, valid
    case = search_root / category / str(seed)
    _, ev, _, vectors, seen, truth, _ = get_inputs(split, category, seed)
    vectors, seen, truth = vectors[NVALID:], seen[NVALID:], truth[NVALID:]
    build = json.loads((case/"legacy.json").read_text())
    assert ev["cohort_sha256"] == build["cohort_sha256"]
    assert sha256(case/"hnsw.faiss") == build["graph_sha256"]
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(str(case/"hnsw.faiss"))
    lengths = np.array([len(a) for a in truth])
    target_row = np.repeat(np.arange(len(lengths)), lengths)
    positives = np.concatenate(truth)
    rows = []
    with np.load(case/"test_rankings.npz", allow_pickle=False) as prior:
        exact = prior["filtered_exact"]
        exact_hit = (exact[target_row] == positives[:,None]).any(axis=1)
        for ef in GRID:
            index.hnsw.efSearch = ef
            predicted = np.stack([top_for_user(index, vectors[i:i+1], seen[i]) for i in range(len(seen))])
            valid(predicted, index.ntotal)
            assert all(not np.isin(a,h).any() for a,h in zip(predicted,seen))
            key=f"filtered_{ef}"
            if key in prior:
                assert np.array_equal(prior[key],predicted), f"Archived endpoint mismatch: {category}/{seed}/{ef}"
            common=(exact[:,:,None]==predicted[:,None,:]).any(axis=2)
            hit=(predicted[target_row]==positives[:,None]).any(axis=1)
            recall=(np.bincount(target_row,weights=hit,minlength=len(lengths))/lengths).mean()
            rows.append(dict(category=category,seed=seed,efSearch=ef,users=len(seen),
                             exact_slots=exact.size,overlap_slots=int(common.sum()),overlap=common.mean(),
                             exact_hits=int(exact_hit.sum()),hnsw_hits=int(hit.sum()),
                             only_hnsw=int((hit & ~exact_hit).sum()),only_exact=int((~hit & exact_hit).sum()),
                             hnsw_macro_recall=recall,archived_list_verified=key in prior.files))
            print(category, seed, ef, int(common.sum()), int(hit.sum()),flush=True)
    from search import csv_write
    csv_write(case / 'sweep.csv', rows)
