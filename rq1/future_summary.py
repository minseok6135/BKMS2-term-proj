"""Compare Exact and HNSW recommendations with every subsequent reviewed product."""

import itertools

import numpy as np
from evaluate import K, fingerprint
from future import (
    ANN_EF,
    CATEGORIES,
    N_VALID,
    RESULTS,
    ROOT,
    SEEDS,
    WORK,
    load_split,
    read_json,
)
from summarize import write_csv


def score(top, seen, truth, catalog):
    if top.shape != (len(truth), K) or np.any((top < 0) | (top >= catalog)):
        raise ValueError("Expected ten valid recommendations per user")
    if (np.diff(np.sort(top, axis=1), axis=1) == 0).any() or (
        top[:, :, None] == seen[:, None, :]
    ).any():
        raise ValueError("Duplicate recommendation or a product already reviewed")
    hits = np.array(
        [
            len(items.intersection(recs))
            for items, recs in zip(truth, top.tolist(), strict=True)
        ]
    )
    counts = np.array([len(items) for items in truth])
    if (counts == 0).any():
        raise ValueError("Recall needs at least one held-out product")
    return np.column_stack((hits / K, hits / counts))


def summarize_category(category):
    folder = WORK / category
    audit, users, seen, offsets, targets = load_split(category)
    for name, digest in audit["split_sha256"].items():
        if fingerprint(folder / name) != digest:
            raise ValueError("Training data or evaluation cohort changed")
    train_items = np.memmap(folder / "items.i32", dtype="int32", mode="r")
    train_offsets = np.memmap(folder / "offsets.i32", dtype="int32", mode="r")
    np.testing.assert_array_equal(
        train_offsets[users + 1] - train_offsets[users], seen.shape[1]
    )
    np.testing.assert_array_equal(
        train_items[train_offsets[users, None] + np.arange(seen.shape[1])], seen
    )

    seen = seen[N_VALID:]
    bounds = offsets[N_VALID:]
    truth = [set(targets[lo:hi].tolist()) for lo, hi in itertools.pairwise(bounds)]
    for items, count, history in zip(truth, np.diff(bounds), seen, strict=True):
        if len(items) != count or items.intersection(history):
            raise ValueError("Duplicate target or training product in held-out reviews")

    detail = []
    split_hash = fingerprint(folder / "split.json")
    for seed in SEEDS:
        case = folder / str(seed)
        info = read_json(case / "evaluation.json")
        if (
            info["category"],
            info["seed"],
            info["split_sha256"],
            info["rankings_sha256"],
        ) != (category, seed, split_hash, fingerprint(case / "rankings.npz")):
            raise ValueError("Rankings do not match the requested cohort and seed")
        with np.load(case / "rankings.npz") as rankings:
            for method, key in (("Exact", "exact"), ("ANN", f"ef_{ANN_EF}")):
                scores = score(
                    rankings[key][N_VALID:], seen, truth, audit["train_items"]
                )
                precision, recall = scores.mean(axis=0)
                detail.append(
                    {
                        "category": category,
                        "method": method,
                        "seed": seed,
                        "users": len(truth),
                        "hits": round(scores[:, 0].sum() * K),
                        "precision": float(precision),
                        "recall": float(recall),
                    }
                )
    return detail


def write_report(summary):
    by_method = {(row["category"], row["method"]): row for row in summary}
    lines = [
        "# RQ1 · Exact와 ANN의 실제 추천 Precision@10과 Recall@10",
        "",
        "각 사용자의 첫 리뷰 상품 5개로 Exact와 ANN이 각각 새로운 상품 10개를 추천했다. 정답 N개는 그 사용자가 여섯 번째부터 실제로 리뷰한 서로 다른 상품 전부다. N이 10보다 커도 모든 상품을 포함했다.",
        "",
        "추천 10개 중 정답과 겹친 수가 H이면 **Precision@10 = H / 10**, **Recall@10 = H / N**이다. 예를 들어 이후 리뷰 상품이 20개이고 추천 10개 중 3개가 겹치면 Precision은 30%, Recall은 15%다. 적중한 상품의 순서는 두 값에 영향을 주지 않는다.",
        "",
        "| 카테고리 | Exact Precision@10 | ANN Precision@10 | Exact Recall@10 | ANN Recall@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, categories in [(c, [c]) for c in CATEGORIES] + [
        ("네 카테고리 평균", CATEGORIES)
    ]:
        cells = [
            f"{np.mean([by_method[c, method][metric] for c in categories]):.5%}"
            for metric in ("precision", "recall")
            for method in ("Exact", "ANN")
        ]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    lines.extend(
        [
            "",
            f"카테고리마다 같은 테스트 사용자 8,000명에 대해 사용자별 Precision과 Recall을 먼저 계산하고, 세 학습 시드(42·43·44)의 결과를 평균했다. 각 시드의 두 검색 방식은 같은 BPR 모델을 사용했다. ANN은 HNSW(M=32, efSearch={ANN_EF})다.",
            "",
            "평가 표본은 고유 리뷰 상품이 7개 이상인 사용자 중에서 추출했다. 각 사용자의 이후 리뷰는 모델 학습에서 보류했고, 학습 카탈로그 밖의 리뷰 상품도 N에 포함했다.",
            "",
        ]
    )
    base = "\n".join(lines)
    outputs = [(RESULTS / "report_ko.md", "")]
    if RESULTS == ROOT / "rq1/future_results":
        outputs.append((ROOT / "rq1/results/report_ko.md", "../future_results/"))
    for path, prefix in outputs:
        temp = path.with_suffix(".tmp")
        temp.write_text(
            base
            + f"\n[카테고리별 수치]({prefix}summary.csv) · [시드별 수치와 적중 수]({prefix}by_seed.csv)\n"
        )
        temp.replace(path)


def summarize():
    detail = [row for category in CATEGORIES for row in summarize_category(category)]
    summary = []
    for category in CATEGORIES:
        for method in ("Exact", "ANN"):
            runs = [
                row
                for row in detail
                if row["category"] == category and row["method"] == method
            ]
            summary.append(
                {
                    "category": category,
                    "method": method,
                    "precision": np.mean([r["precision"] for r in runs]),
                    "recall": np.mean([r["recall"] for r in runs]),
                }
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "by_seed.csv", detail)
    write_csv(RESULTS / "summary.csv", summary)
    write_report(summary)


if __name__ == "__main__":
    summarize()
