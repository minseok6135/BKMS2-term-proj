"""Compare Exact and HNSW recommendations with every subsequent reviewed product."""

import itertools

import numpy as np
from evaluate import K, fingerprint
from future import (
    ANN_EF,
    CATEGORIES,
    HISTORY_POLICY,
    N_VALID,
    RESULTS,
    ROOT,
    SEARCH_EF,
    SEEDS,
    WORK,
    load_split,
    read_json,
)
from summarize import write_csv


def score(top, seen, truth, catalog):
    if top.shape != (len(truth), K) or np.any((top < 0) | (top >= catalog)):
        raise ValueError("Expected ten valid recommendations per user")
    if (np.diff(np.sort(top, axis=1), axis=1) == 0).any() or any(
        past.intersection(recs)
        for past, recs in zip(map(set, seen), top.tolist(), strict=True)
    ):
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
    for u, past in zip(users, seen, strict=True):
        actual = train_items[train_offsets[u] : train_offsets[u + 1]]
        if not np.array_equal(actual, past):
            raise ValueError("Saved user history differs from training interactions")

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


def search_overlap():
    rows = []
    for category in CATEGORIES:
        catalog = read_json(WORK / category / "split.json")["train_items"]
        for seed in SEEDS:
            with np.load(WORK / category / str(seed) / "rankings.npz") as data:
                exact = data["raw_exact"]
                if (
                    exact.shape[1] != K
                    or (exact < 0).any()
                    or (exact >= catalog).any()
                    or (np.diff(np.sort(exact, axis=1), axis=1) == 0).any()
                ):
                    raise ValueError("Invalid unfiltered exact neighbors")
                for ef in SEARCH_EF:
                    approx = data[f"raw_{ef}"]
                    if (
                        approx.shape != exact.shape
                        or (approx < 0).any()
                        or (approx >= catalog).any()
                        or (np.diff(np.sort(approx, axis=1), axis=1) == 0).any()
                    ):
                        raise ValueError("Invalid unfiltered neighbors")
                    common = (
                        (approx[:, :, None] == exact[:, None, :])
                        .any(axis=2)
                        .sum(axis=1)
                    )
                    rows.append(
                        {
                            "category": category,
                            "seed": seed,
                            "efSearch": ef,
                            "validation_users": N_VALID,
                            "test_users": len(common) - N_VALID,
                            "test_overlap_items": int(common[N_VALID:].sum()),
                            "validation_ann_recall": common[:N_VALID].mean() / K,
                            "test_ann_recall": common[N_VALID:].mean() / K,
                        }
                    )
    return rows


def write_report(summary):
    by_method = {(row["category"], row["method"]): row for row in summary}
    lines = [
        "# RQ1 · Exact와 ANN의 실제 추천 Precision@10과 Recall@10",
        "",
        (
            "각 사용자의 첫 리뷰 상품 5개로 Exact와 ANN이 각각 새로운 상품 10개를 추천했다. 정답 N개는 그 사용자가 여섯 번째부터 실제로 리뷰한 서로 다른 상품 전부다. N이 10보다 커도 모든 상품을 포함했다."
            if HISTORY_POLICY == "five"
            else "사용자별 고유 리뷰 상품을 시간순으로 정렬해 앞 80%(개수 내림)를 전부 학습에 사용했다. 뒤쪽 정답은 최소 2개를 남겨, 리뷰가 3개인 사용자는 1개 학습·2개 평가, 20개인 사용자는 16개 학습·4개 평가가 된다. 과거 상품 전체를 제외하고 추천한 10개를 이후 리뷰 상품 전체와 대조했다."
        ),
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
            (
                "평가 표본은 고유 리뷰 상품이 7개 이상인 사용자 중에서 추출했다."
                if HISTORY_POLICY == "five"
                else "기존 전처리에서 유지한 고유 리뷰 상품 3개 이상의 모든 사용자에게 같은 분할 규칙을 적용했다. 그중 카테고리별 검증 2,000명과 테스트 8,000명을 비복원 추출했다."
            )
            + " 각 사용자의 이후 리뷰는 모델 학습에서 보류했고, 학습 카탈로그 밖의 리뷰 상품도 N에 포함했다.",
            "",
        ]
    )
    if HISTORY_POLICY == "all":
        lines.extend(
            [
                "## 실제 테스트 사용자의 학습 이력과 정답",
                "",
                "| 카테고리 | 학습 상품 수 범위 | 평균 학습 상품 수 | 중앙값 | 5개 초과 사용자 | 정답 수 범위 | 전체 정답 수 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in CATEGORIES:
            row = read_json(WORK / c / "split.json")["test"]
            lines.append(
                f"| {c} | {row['min_history']}~{row['max_history']:,} | {row['mean_history']:.2f} | {row['median_history']:g} | {row['history_above_five']:,} | {row['min_targets']}~{row['max_targets']:,} | {row['targets']:,} |"
            )
        lines.extend(
            [
                "",
                "기존 5개 고정 실험과 비교하면 평가 모집단과 정답이 시작되는 시점도 달라졌다. 두 실험의 차이에는 이 변화가 함께 반영된다.",
                "",
            ]
        )
    base = "\n".join(lines)
    outputs = [(RESULTS / "report_ko.md", "")]
    if HISTORY_POLICY == "all" and RESULTS == ROOT / "rq1/all_history_results":
        outputs.append((ROOT / "rq1/results/report_ko.md", "../all_history_results/"))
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
    if HISTORY_POLICY == "all":
        write_csv(RESULTS / "search_overlap.csv", search_overlap())
        splits = [read_json(WORK / c / "split.json") for c in CATEGORIES]
        write_csv(
            RESULTS / "splits.csv",
            [
                {
                    "category": data["category"],
                    "split": split,
                    "train_items": data["train_items"],
                    "train_users": data["train_users"],
                    "train_interactions": data["train_interactions"],
                    "train_item_degree_le5_ratio": data["train_item_degree_le5_ratio"],
                    **data[split],
                }
                for data in splits
                for split in ("validation", "test")
            ],
        )
    write_report(summary)


if __name__ == "__main__":
    summarize()
