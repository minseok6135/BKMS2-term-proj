"""Replay sampled test queries with the search and evaluation functions from the supplied notebook."""

import argparse
import ast
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
from prepare import CATEGORIES, N_VALID, SEEDS, save_json
from tutorial import RESULTS, RUN, SEARCH_EF, load_inputs


def notebook_functions(path):
    cells = json.loads(path.read_text())["cells"]
    names = {"evaluate", "search_one_by_one", "ann_recall", "make_recommender"}
    found = {}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or not any(
            "def " + name + "(" in source for name in names
        ):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                found[node.name] = node
    if set(found) != names:
        raise ValueError("Missing tutorial functions")
    scope = {"np": np, "time": time}
    exec(  # noqa: S102 - replay only the four definitions in the supplied notebook.
        compile(
            ast.Module(body=list(found.values()), type_ignores=[]), str(path), "exec"
        ),
        scope,
    )
    return scope


def replay(nb, category, seed):
    case = RUN / category / str(seed)
    items, queries, seen, target, count = load_inputs(category, seed)
    exact_data = np.load(case / "exact.npz")
    sample = np.linspace(N_VALID, len(queries) - 1, 32, dtype=int)
    # Exercise the hit/rank branches even when few users have a retrieved test item.
    hits = (exact_data["quality"][N_VALID:] == target[N_VALID:, None]).any(axis=1)
    sample = np.unique(np.r_[sample, N_VALID + np.flatnonzero(hits)[:8]])
    ids = np.arange(len(sample))
    nb.update(
        U=queries[sample],
        max_seen=count - 10,
        X_train=[SimpleNamespace(indices=seen[i][seen[i] >= 0]) for i in sample],
        test=SimpleNamespace(
            u=SimpleNamespace(values=ids), i=SimpleNamespace(values=target[sample])
        ),
    )
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    graph = faiss.read_index(str(case / "hnsw.faiss"))
    checked = []
    for ef in (None, *SEARCH_EF):
        if ef is None:
            index, saved = flat, exact_data
        else:
            index = graph
            index.hnsw.efSearch = ef
            saved = np.load(case / f"ef{ef}.npz")
        raw, _ = nb["search_one_by_one"](index, nb["U"], 10)
        np.testing.assert_array_equal(raw, saved["raw"][sample])
        if ef is None:
            raw_reference = raw
        overlap = nb["ann_recall"](raw, raw_reference)
        rec = nb["make_recommender"](index)
        recs = np.array([rec(i, 10) for i in ids])
        np.testing.assert_array_equal(recs, saved["quality"][sample])
        hr, ndcg = nb["evaluate"](rec, 10)
        ranks = np.where(recs == target[sample, None], np.arange(1, 11), 11).min(axis=1)
        np.testing.assert_allclose(
            (hr, ndcg),
            (
                (ranks <= 10).mean(),
                np.where(ranks <= 10, 1 / np.log2(1 + ranks), 0).mean(),
            ),
        )
        checked.append(
            {
                "method": "Exact" if ef is None else f"HNSW ef={ef}",
                "raw_ann_recall": float(overlap),
                "quality_hits": int((ranks <= 10).sum()),
                "ndcg": float(ndcg),
            }
        )
        if ef is not None:
            saved.close()
    exact_data.close()
    return {
        "category": category,
        "seed": seed,
        "test_users": len(sample),
        "checks": checked,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    notebook = parser.parse_args().notebook
    faiss.omp_set_num_threads(1)
    nb = notebook_functions(notebook)
    rows = [replay(nb, category, seed) for category in CATEGORIES for seed in SEEDS]
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_json(
        RESULTS / "notebook_parity.json",
        {
            "notebook_sha256": hashlib.sha256(notebook.read_bytes()).hexdigest(),
            "numpy": np.__version__,
            "faiss": faiss.__version__,
            "models": rows,
        },
    )
    print("Notebook replay matched every sampled query and search setting.", flush=True)
