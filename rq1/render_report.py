"""Render the Korean RQ1 report from the audited measurements."""

from prepare import CATEGORIES, SEEDS


def write_report(destination, summary, selections, splits, metrics, *, batch_sgd=False):
    primary = {r["category"]: r for r in summary if r["condition"] == "primary"}
    members = {s["category"]: s for s in splits}
    recall = [r["ann_recall"] for r in primary.values()]
    delta = [100 * r["delta_recall"] for r in primary.values()]
    ndcg = [r["delta_ndcg"] for r in primary.values()]
    hits = [
        round(float(r["exact_recall"]) * int(r["n_queries"]))
        for r in metrics
        if r["split"] == "test" and int(r["m"]) == 32 and int(r["ef"]) == 64
    ]
    zero_in_interval = sum(
        r["delta_recall_ci_low"] <= 0 <= r["delta_recall_ci_high"] for r in primary.values()
    )
    training = (
        "학습률 0.01, 배치 크기 1,024, L2 계수 0.05의 미니배치 SGD 모델을 사용했다. "
        if batch_sgd
        else "튜토리얼의 미니배치 Adam을 CPU용 단일 샘플 SGD로 바꾸어 네 카테고리에 동일한 학습률과 L2 계수를 적용했다. "
    )
    introduction = []
    if batch_sgd:
        means = {
            k: sum(r[k] for r in primary.values()) / len(primary)
            for k in ("ann_recall", "exact_recall", "ann_relevance_recall")
        }
        introduction = [
            (
                f"학습률 0.01·배치 1,024의 SGD를 기준으로 네 카테고리를 동일 가중 평균했다. "
                f"M=32, efSearch=64에서 ANN Recall@10은 {means['ann_recall']:.2%}, "
                f"실제 마지막 리뷰 상품의 추천 Recall@10은 Exact {means['exact_recall']:.4%}, "
                f"HNSW {means['ann_relevance_recall']:.4%}였다."
            ),
            "",
        ]
    lines = [
        "# 조정한 SGD의 ANN Recall과 추천 Recall"
        if batch_sgd
        else "# RQ1 · 검색 방식을 바꾸면 카테고리별 추천 결과가 얼마나 달라지는가",
        "",
        *introduction,
        (
            f"대표 조건 M=32, efSearch=64에서 HNSW는 카테고리별로 Exact Top-10의 "
            f"{min(recall):.2%}~{max(recall):.2%}를 재현했다. 세 시드를 평균한 추천 Recall@10 변화는 "
            f"{min(delta):+.4f}~{max(delta):+.4f}%p, NDCG@10 변화는 {min(ndcg):+.6f}~{max(ndcg):+.6f}였다."
        ),
        "",
        "## 같은 HNSW 설정에서의 테스트 결과",
        "",
        (
            "카테고리당 테스트 사용자 8,000명, 학습 시드 3개의 평균이다. ANN 일치율은 Exact의 상위 10개와 "
            "겹친 비율이다. 추천 Recall은 실제 정답이 상위 10개에 든 사용자 비율이다. Δ는 HNSW − Exact이다."
        ),
        "",
        "| 카테고리 | 5회 이하 아이템 | ANN 일치율 (시드 SD, %p) | Exact Recall@10 | HNSW Recall@10 | ΔRecall (%p) | Exact NDCG@10 | HNSW NDCG@10 | ΔNDCG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CATEGORIES:
        r = primary[c]
        lines.append(
            f"| {c} | {members[c]['item_degree_le5_ratio']:.2%} | {r['ann_recall']:.2%} "
            f"({100 * r['ann_recall_seed_sd']:.2f}) | {r['exact_recall']:.4%} | "
            f"{r['ann_relevance_recall']:.4%} | {100 * r['delta_recall']:+.4f} | "
            f"{r['exact_ndcg']:.6f} | {r['ann_ndcg']:.6f} | {r['delta_ndcg']:+.6f} |"
        )
    lines += [
        "",
        "## 검증에서 ANN 일치율 95%를 목표로 고른 설정",
        "",
        (
            "각 카테고리·모델 시드·M에서 검증 사용자 2,000명의 일치율이 95%에 도달하는 가장 작은 efSearch를 "
            "정한 뒤 동일 그래프로 테스트했다. ef 값은 학습 시드 42/43/44 순서다. NA는 16~256에서 목표에 미달한 시드다. "
            "세 시드가 모두 도달했을 때만 테스트 평균을 표시했다."
        ),
        "",
        "| 카테고리 | M | 선택된 efSearch | 달성 시드 수 | 테스트 ANN 일치율 | ΔRecall (%p) | ΔNDCG |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["condition"] == "primary":
            continue
        m = r["condition"].split("_m")[1]
        result = (
            f"{r['ann_recall']:.2%} | {100 * r['delta_recall']:+.4f} | {r['delta_ndcg']:+.6f}"
            if r["seeds"] == len(SEEDS)
            else "— | — | —"
        )
        lines.append(f"| {r['category']} | {m} | {r['ef_by_seed']} | {r['seeds']}/3 | {result} |")
    reached = sum(s["selected_ef"] is not None for s in selections)
    lines += [
        "",
        (
            f"검증 목표를 달성한 조합은 {reached}/{len(selections)}개였다. "
            "각 조합의 검증 및 테스트 일치율은 [선택 기록](selected_settings.csv)에 있다."
        ),
        "",
        "## 표본과 해석 범위",
        "",
        (
            "아래는 대표 설정의 결과다. cold 정답은 학습 카탈로그 밖에 있는 정답이며 전체 사용자 기준 추천 점수는 0이다. "
            "오른쪽 구간은 검증된 모델을 고정하고 테스트 사용자를 두 검색 방식과 세 시드에 대해 함께 재추출한 "
            "95% 백분위 부트스트랩 구간이다."
        ),
        "",
        "| 카테고리 | 테스트 warm / 전체 | warm Exact Recall@10 | warm HNSW Recall@10 | 전체 ΔRecall 95% 구간 (%p) | 전체 ΔNDCG 95% 구간 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c, r in primary.items():
        lines.append(
            f"| {c} | {r['warm_users_per_seed']:,} / {r['test_users_per_seed']:,} | "
            f"{r['exact_recall_warm']:.4%} | {r['ann_relevance_recall_warm']:.4%} | "
            f"[{100 * r['delta_recall_ci_low']:+.4f}, {100 * r['delta_recall_ci_high']:+.4f}] | "
            f"[{r['delta_ndcg_ci_low']:+.6f}, {r['delta_ndcg_ci_high']:+.6f}] |"
        )
    lines += [
        "",
        (
            "학습 이력이 5개인 사용자, 학습 카탈로그 전체, BPR 64차원에 상품 편향을 더한 65차원 내적이 "
            "공통 조건이다. 각 카테고리의 전체 학습 데이터로 모델을 50 epochs 학습했다. "
            f"{training}"
            "학습 최적화 방식, 이력 길이, 표본을 바꾸면 수치가 달라질 수 있다."
        ),
        "",
        (
            f"대표 조건에서 Exact가 테스트 사용자 8,000명의 정답을 맞힌 건수는 카테고리·시드별 {min(hits)}~{max(hits)}건이었다. "
            f"전체 ΔRecall의 95% 구간이 0을 포함한 카테고리는 {zero_in_interval}/{len(primary)}개였다. "
            "위 구간은 평가 사용자 표본의 불확실성을 나타낸다. RQ1의 해석 범위는 이 네 카테고리와 실험 조건에서 "
            "관측한 검색 방식 간 차이다. 희소 아이템 비율과 성능 차이의 연관성은 후속 RQ2의 분석 대상이다."
        ),
        "",
        (
            "전체 M·efSearch 조합과 시드별 측정값은 [상세 CSV](metrics.csv), "
            "시드 간 표준편차와 전체·warm 지표는 [집계 CSV](category_summary.csv), "
            "데이터 및 모델·인덱스 검증 정보는 [검증 기록](verification.json)에 있다."
        ),
        "",
    ]
    temp = destination.with_suffix(".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(destination)
