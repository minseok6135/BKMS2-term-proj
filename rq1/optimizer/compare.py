"""Evaluate the frozen optimizer comparison with full-catalog Exact top-10."""

import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import THREADS, K, fingerprint, quality, top_ten, verify_flat
from prepare import CATEGORIES, N_TEST, N_VALID, SEEDS, WORK, read_csv, save_json
from summarize import write_csv

MODELS = ("popularity", "online_sgd", "batch_sgd", "adam")
RUN = Path(os.environ.get("RQ1_OPT_WORK", WORK.parent / "rq1-optimizer")).resolve()
RESULT = Path(os.environ.get("RQ1_OPT_RESULTS", HERE / "results")).resolve()


def popularity_top(degree, seen):
    # Stable lexical ID breaks ties. Filter the same seen list used by FlatIP.
    ids = np.argsort(-degree, kind="stable")[: K + seen.shape[1]]
    keep = ~(ids[None, :, None] == seen[:, None, :]).any(axis=2)
    rank = np.cumsum(keep, axis=1)
    return np.broadcast_to(ids, keep.shape)[keep & (rank <= K)].reshape(-1, K).astype(np.int32)


def measure(top, targets, seen, freq, is_head):
    if top.shape != (len(targets), K) or np.any((top < 0) | (top >= len(freq))):
        raise ValueError("Invalid top-ten IDs")
    if (np.diff(np.sort(top, axis=1), axis=1) == 0).any() or (
        top[:, :, None] == seen[:, None, :]
    ).any():
        raise ValueError("Duplicate or seen item")
    hits, ndcg = quality(top, targets)
    warm = targets >= 0
    return {
        "n": len(targets),
        "warm_n": int(warm.sum()),
        "hits": int(hits.sum()),
        "recall": float(hits.mean()),
        "ndcg": float(ndcg.mean()),
        "warm_recall": float(hits[warm].mean()),
        "warm_ndcg": float(ndcg[warm].mean()),
        "distinct_items": len(np.unique(top)),
        "top_one_pct_slot_share": float(is_head[top].mean()),
    }


def evaluate(category, seed):
    faiss.omp_set_num_threads(THREADS)
    split = WORK / category
    output = RUN / category / str(seed)
    output.mkdir(exist_ok=True, parents=True)
    census = json.loads((split / "split.json").read_text())
    freq = np.bincount(np.memmap(split / "items.i32", mode="r", dtype="int32"))
    if len(freq) != census["train_items"] or int(freq.sum()) != census["train_interactions"]:
        raise ValueError("Training catalog mismatch")
    is_head = np.zeros(len(freq), dtype=bool)
    is_head[np.argsort(-freq, kind="stable")[: len(freq) // 100]] = True
    with np.load(split / "queries.npz") as f:
        ids, seen, val, test = [f[key] for key in ("users", "train_seen", "val", "test")]
    if len(np.unique(ids)) != N_VALID + N_TEST or seen.shape != (N_VALID + N_TEST, 5):
        raise ValueError("Frozen cohort mismatch")
    cohorts = {
        "validation": (slice(0, N_VALID), seen[:N_VALID], val[:N_VALID]),
        "test": (
            slice(N_VALID, None),
            np.column_stack((seen[N_VALID:], val[N_VALID:])),
            test[N_VALID:],
        ),
    }
    audit = {
        "category": category,
        "seed": seed,
        "cohort_file_sha256": fingerprint(split / "queries.npz"),
        "split_sha256": fingerprint(split / "split.json"),
        "models": {},
    }
    rows = []
    for mode in MODELS:
        flat = None
        checks = audit["models"][mode] = {}
        if mode != "popularity":
            d = split / str(seed) if mode == "online_sgd" else output / mode
            if mode == "online_sgd" and not (d / "training.csv").is_file():
                d = output / mode
            losses = read_csv(d / "training.csv")
            if len(losses) != 50 or int(losses[-1]["epoch"]) != 50:
                raise ValueError(f"Incomplete {mode} training")
            checks["last_pairwise_loss"] = float(losses[-1]["mean_pairwise_log_loss"])
            p = np.memmap(d / "users.f32", mode="r", dtype=np.float32).reshape(-1, 64)
            v = np.memmap(d / "items.f32", mode="r", dtype=np.float32).reshape(-1, 65)
            if (
                len(p) != census["retained_users"]
                or len(v) != len(freq)
                or not np.isfinite(v).all()
                or not np.isfinite(p).all()
            ):
                raise ValueError("Invalid embedding dimensions or values")
            checks["users_sha256"], checks["items_sha256"] = (
                fingerprint(d / "users.f32"),
                fingerprint(d / "items.f32"),
            )
            if mode == "online_sgd" and (d / "audit.json").is_file():
                original = json.loads((d / "audit.json").read_text())
                if (checks["users_sha256"], checks["items_sha256"]) != (
                    original["user_vector_sha256"],
                    original["item_vector_sha256"],
                ):
                    raise ValueError("Original RQ1 model fingerprint mismatch")
            queries = np.column_stack((p[ids], np.ones(len(ids), dtype=np.float32)))
            flat = faiss.IndexFlatIP(65)
            flat.add(v)
        for stage, (sl, excluded, targets) in cohorts.items():
            if flat is None:
                top = popularity_top(freq, excluded)
            else:
                top = top_ten(flat, queries[sl], excluded)
                checks[stage + "_reference_identical_sets_of_16"] = verify_flat(
                    v, queries[sl], excluded, top
                )
                stored = d / f"{stage}_exact.npy"
                if mode == "online_sgd" and stored.exists():
                    if not np.array_equal(top, np.load(stored)):
                        raise ValueError("Existing SGD recommendations did not reproduce")
                    checks[stage + "_original_lists_reproduced"] = True
            score = measure(top, targets, excluded, freq, is_head)
            rows.append({"category": category, "seed": seed, "split": stage, "model": mode, **score})
            np.save(output / f"{mode}_{stage}.npy", top)
        del flat
    write_csv(output / "comparison.csv", rows)
    save_json(output / "evaluation.json", audit)
    print(category, seed, "evaluated", flush=True)


def summarize():
    from comparison_report import write_report

    RESULT.mkdir(exist_ok=True, parents=True)
    all_rows, summary, paired, audits = [], [], [], []
    for cat in CATEGORIES:
        inputs = WORK / cat
        with np.load(inputs / "queries.npz") as f:
            targets = {"validation": f["val"][:N_VALID], "test": f["test"][N_VALID:]}
        profiles = {}
        for seed in SEEDS:
            d = RUN / cat / str(seed)
            rows = read_csv(d / "comparison.csv")
            if len(rows) != 8 or {(r["split"], r["model"]) for r in rows} != {
                (s, m) for s in targets for m in MODELS
            }:
                raise ValueError("Incomplete comparison")
            evidence = json.loads((d / "evaluation.json").read_text())
            if evidence["cohort_file_sha256"] != fingerprint(inputs / "queries.npz"):
                raise ValueError("Different evaluation users")
            audits.append(evidence)
            for r in rows:
                stage, mode = r["split"], r["model"]
                if r["category"] != cat or int(r["seed"]) != seed:
                    raise ValueError("Mislabeled metrics")
                rec = np.load(d / f"{mode}_{stage}.npy")
                # Independent rank calculation from returned integer IDs.
                target = targets[stage]
                ranks = np.where(rec == target[:, None], np.arange(1, K + 1), K + 1).min(axis=1)
                hit = (ranks <= K).astype(float)
                ndcg = np.where(ranks <= K, 1 / np.log2(1 + ranks), 0.0)
                if hit.sum() != int(r["hits"]) or abs(ndcg.mean() - float(r["ndcg"])) > 1e-12:
                    raise ValueError("Recount mismatch")
                profiles[seed, stage, mode] = (hit, ndcg)
                all_rows.append(r)
        for stage in targets:
            for mode in MODELS:
                rows = [
                    r for r in all_rows if (r["category"], r["split"], r["model"]) == (cat, stage, mode)
                ]
                s = {
                    "category": cat,
                    "split": stage,
                    "model": mode,
                    "users": int(rows[0]["n"]),
                    "warm_users": int(rows[0]["warm_n"]),
                }
                for key in (
                    "hits",
                    "recall",
                    "ndcg",
                    "warm_recall",
                    "warm_ndcg",
                    "distinct_items",
                    "top_one_pct_slot_share",
                ):
                    vals = np.array([float(r[key]) for r in rows])
                    s[key] = float(vals.mean())
                    if key in ("recall", "ndcg"):
                        s[key + "_seed_sd"] = float(vals.std(ddof=1))
                summary.append(s)
        for base in ("online_sgd", "batch_sgd", "popularity"):
            # Use identical users across methods and seeds as the bootstrap unit.
            diff = np.mean(
                [
                    np.array(profiles[seed, "test", "adam"]) - profiles[seed, "test", base]
                    for seed in SEEDS
                ],
                axis=0,
            )
            rng = np.random.default_rng(1415)
            draws = [
                diff[:, rng.integers(0, N_TEST, size=(100, N_TEST))].mean(axis=2) for _ in range(20)
            ]
            ci = np.quantile(np.concatenate(draws, axis=1), [0.025, 0.975], axis=1)
            paired.append(
                {
                    "category": cat,
                    "comparison": "adam_minus_" + base,
                    "delta_recall": float(diff[0].mean()),
                    "recall_ci_lo": float(ci[0, 0]),
                    "recall_ci_hi": float(ci[1, 0]),
                    "delta_ndcg": float(diff[1].mean()),
                    "ndcg_ci_lo": float(ci[0, 1]),
                    "ndcg_ci_hi": float(ci[1, 1]),
                }
            )
    write_csv(RESULT / "by_seed.csv", all_rows)
    write_csv(RESULT / "summary.csv", summary)
    write_csv(RESULT / "paired_differences.csv", paired)
    save_json(
        RESULT / "evaluation_checks.json",
        {
            "faiss": faiss.__version__,
            "training_seeds": list(SEEDS),
            "training": {
                "epochs": 50,
                "embedding_dimension": 64,
                "squared_l2": 0.05,
                "online_sgd": {"lr": 0.05, "batch": 1},
                "batch_sgd": {"lr": 0.01, "batch": 1024},
                "adam": {"lr": 0.01, "batch": 1024, "betas": [0.9, 0.999], "eps": 1e-8},
            },
            "native_sources_sha256": {
                name: fingerprint(HERE / name) for name in ("train.cpp", "adam.hpp")
            },
            "reference_validation": json.loads((RESULT / "optimizer_verification.json").read_text()),
            "all_rows_recounted": len(all_rows),
            "training_files_sha256": {
                c: {
                    name: fingerprint(WORK / c / name)
                    for name in ("offsets.i32", "users.i32", "items.i32")
                }
                for c in CATEGORIES
            },
            "models": audits,
        },
    )
    write_report(RESULT / "report_ko.md", summary, paired)
    print(f"Verified {len(all_rows)} seed-level rows.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    case = sub.add_parser("evaluate")
    case.add_argument("category", choices=CATEGORIES)
    case.add_argument("seed", type=int, choices=SEEDS)
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.category, args.seed)
    else:
        summarize()
