"""Independently recount saved recommendations and produce the four-category RQ1 tables."""

import csv
import hashlib
import json

import numpy as np
from evaluate import GRAPH_M, PRIMARY_EF, PRIMARY_M, SEARCH_EF, TARGET, K
from prepare import (
    CATEGORIES,
    N_TEST,
    N_VALID,
    RESULTS,
    ROOT,
    SEEDS,
    WORK,
    read_csv,
    save_json,
)
from render_report import write_report

METRICS = (
    "ann_recall",
    "exact_recall",
    "ann_relevance_recall",
    "delta_recall",
    "exact_ndcg",
    "ann_ndcg",
    "delta_ndcg",
)
METHODS = ("primary", "matched_m16", "matched_m32")


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def recount(top, exact, target, seen, catalog):
    """Use sorted sets and rank positions independently of the search evaluator."""
    if top.shape != (len(target), K) or np.any((top < 0) | (top >= catalog)):
        raise ValueError("Invalid top-ten item IDs")
    joined = np.sort(np.column_stack((top, seen)), axis=1)
    if np.any(np.diff(joined, axis=1) == 0):
        raise ValueError("Recommendation repeated or present in seen history")
    overlap = (np.diff(np.sort(np.column_stack((top, exact)), axis=1), axis=1) == 0).sum(axis=1)

    def target_rank(recs):
        pos = np.where(recs == target[:, None], np.arange(1, K + 1), K + 1).min(axis=1)
        return (pos <= K).astype(float), np.where(pos <= K, 1 / np.log2(pos + 1), 0.0)

    er, en = target_rank(exact)
    ar, an = target_rank(top)
    return dict(zip(METRICS, [overlap / K, er, ar, ar - er, en, an, an - en]))


def check_rows(split, seed):
    folder = split / str(seed)
    rows = read_csv(folder / "metrics.csv")
    checks = json.loads((folder / "audit.json").read_text())
    source = json.loads((split / "split.json").read_text())
    category = source["category"]
    q = np.load(split / "queries.npz")
    ids = q["users"]
    if len(set(ids)) != N_VALID + N_TEST or len(ids) != N_VALID + N_TEST:
        raise ValueError("Evaluation population mismatch")
    if (
        not source["query_id_sha256"]
        == checks["query_id_sha256"]
        == hashlib.sha256(ids.tobytes()).hexdigest()
    ):
        raise ValueError("Cohort fingerprint mismatch")
    keys = {(r["split"], int(r["m"]), int(r["ef"])) for r in rows}
    if keys != {(s, m, e) for s in ("validation", "test") for m in GRAPH_M for e in SEARCH_EF} or len(
        keys
    ) != len(rows):
        raise ValueError("Incomplete parameter sweep")
    files = {"items.f32": checks["item_vector_sha256"], "users.f32": checks["user_vector_sha256"]}
    files.update({f"hnsw_m{m}.faiss": digest for m, digest in checks["graph_sha256"].items()})
    for name, expected in files.items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen artifact changed: {folder / name}")
    if any(r["category"] != category or int(r["seed"]) != seed for r in rows):
        raise ValueError("Result identity mismatch")
    selected, profiles = [], {}
    for m in GRAPH_M:
        valid = sorted(
            int(r["ef"])
            for r in rows
            if r["split"] == "validation"
            and int(r["m"]) == m
            and int(r["overlap_items"]) >= int(TARGET * N_VALID * K)
        )
        ef = valid[0] if valid else None
        if ef != checks["validation_selected_ef"][str(m)]:
            raise ValueError("Validation setting mismatch")
        selected.append({"category": category, "seed": seed, "m": m, "selected_ef": ef})
    for stage, sl in [("validation", slice(0, N_VALID)), ("test", slice(N_VALID, None))]:
        target = q["val" if stage == "validation" else "test"][sl]
        seen = q["train_seen"][sl]
        if stage == "test":
            seen = np.column_stack((seen, q["val"][sl]))
        exact = np.load(folder / f"{stage}_exact.npy")
        recount(exact, exact, target, seen, source["train_items"])
        for r in (r for r in rows if r["split"] == stage):
            m, ef = int(r["m"]), int(r["ef"])
            top = np.load(folder / f"{stage}_m{m}_ef{ef}.npy")
            result = recount(top, exact, target, seen, source["train_items"])
            if int(r["n_queries"]) != len(target) or int(r["warm_users"]) != (target >= 0).sum():
                raise ValueError("Query counts mismatch")
            for key, values in result.items():
                if not np.isclose(values.mean(), float(r[key]), atol=1e-12, rtol=0):
                    raise ValueError(f"Metric mismatch for {r['category']}: {key}")
                if key != "ann_recall" and not np.isclose(
                    values[target >= 0].mean(), float(r[key + "_warm"]), atol=1e-12, rtol=0
                ):
                    raise ValueError("Warm metric mismatch")
            if stage == "test":
                if (m, ef) == (PRIMARY_M, PRIMARY_EF):
                    profiles["primary"] = result
                if any(s["m"] == m and s["selected_ef"] == ef for s in selected):
                    profiles[f"matched_m{m}"] = result
    return rows, selected, profiles, checks


def summarize_profile(category, method, profiles, warm, settings):
    out = {
        "category": category,
        "condition": method,
        "seeds": len(profiles),
        "test_users_per_seed": len(warm),
        "warm_users_per_seed": int(warm.sum()),
        "ef_by_seed": "/".join(str(s) if s is not None else "NA" for s in settings),
    }
    if len(profiles) != len(SEEDS):
        for key in METRICS:
            out.update({key: None, key + "_seed_sd": None})
            if key != "ann_recall":
                out[key + "_warm"] = None
        for key in ("delta_recall", "delta_ndcg"):
            out[key + "_ci_low"] = out[key + "_ci_high"] = None
        return out
    for key in METRICS:
        values = np.stack([p[key] for p in profiles])
        out[key] = float(values.mean())
        out[key + "_seed_sd"] = float(values.mean(axis=1).std(ddof=1))
        if key != "ann_recall":
            out[key + "_warm"] = float(values[:, warm].mean())
    # Resample users as paired blocks across methods and across all three seeds.
    # Intervals describe evaluation-user uncertainty conditional on these models.
    paired = np.stack([[p["delta_recall"], p["delta_ndcg"]] for p in profiles]).mean(axis=0)
    rng = np.random.default_rng(1415)
    draws = []
    for _ in range(20):
        sample = rng.integers(0, len(warm), size=(100, len(warm)))
        draws.append(paired[:, sample].mean(axis=2))
    limits = np.quantile(np.concatenate(draws, axis=1), [0.025, 0.975], axis=1)
    for j, key in enumerate(("delta_recall", "delta_ndcg")):
        out[key + "_ci_low"], out[key + "_ci_high"] = map(float, limits[:, j])
    return out


def main(*, work=WORK, results=RESULTS, batch_sgd=False):
    all_rows, selections, summary, audits = [], [], [], []
    results.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        split = work / category
        test_warm = np.load(split / "queries.npz")["test"][N_VALID:] >= 0
        by_method = {name: [] for name in METHODS}
        for seed in SEEDS:
            rows, selected, profiles, checks = check_rows(split, seed)
            for item in selected:
                if item["selected_ef"] is not None:
                    for stage in ("validation", "test"):
                        chosen = next(
                            r
                            for r in rows
                            if r["split"] == stage
                            and int(r["ef"]) == item["selected_ef"]
                            and int(r["m"]) == item["m"]
                        )
                        item[stage + "_ann_recall"] = float(chosen["ann_recall"])
                else:
                    item.update(validation_ann_recall=None, test_ann_recall=None)
            all_rows.extend(rows)
            selections.extend(selected)
            audits.append(checks)
            for method, values in profiles.items():
                by_method[method].append(values)
        for method, profiles in by_method.items():
            settings = (
                [PRIMARY_EF] * len(SEEDS)
                if method == "primary"
                else [
                    s["selected_ef"]
                    for s in selections
                    if s["category"] == category and s["m"] == int(method.split("m")[-1])
                ]
            )
            row = summarize_profile(category, method, profiles, test_warm, settings)
            summary.append(row)
    write_csv(results / "metrics.csv", all_rows)
    write_csv(results / "selected_settings.csv", selections)
    write_csv(results / "category_summary.csv", summary)
    splits = [json.loads((work / c / "split.json").read_text()) for c in CATEGORIES]
    save_json(
        results / "verification.json",
        {
            "training": {
                "optimizer": "SGD",
                "lr": 0.01 if batch_sgd else 0.05,
                "batch": 1024 if batch_sgd else 1,
            },
            "audited_seed_models": len(audits),
            "audited_metric_rows": len(all_rows),
            "checks": "Full saved top-10 IDs, seen exclusions, rank and intersection metrics, warm metrics, cohort hashes and validation-only selection.",
            "splits": splits,
            "models": audits,
        },
    )
    filename = "online_sgd_report_ko.md" if results == ROOT / "rq1/results" and not batch_sgd else "report_ko.md"
    write_report(results / filename, summary, selections, splits, all_rows, batch_sgd=batch_sgd)
    print(f"Audited {len(all_rows)} rows, {len(audits)} models, {len(summary)} summary rows.")


if __name__ == "__main__":
    main()
