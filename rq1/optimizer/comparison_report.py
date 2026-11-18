"""Render the optimizer comparison from verified per-user measurements."""

from prepare import CATEGORIES


def write_report(path, summary, paired):
    test = {(r["category"], r["model"]): r for r in summary if r["split"] == "test"}
    pair = {(r["category"], r["comparison"]): r for r in paired}

    def improved(base):
        return sum(test[c, "adam"]["recall"] > test[c, base]["recall"] for c in CATEGORIES)

    batch_wins = sum(
        test[c, "batch_sgd"]["recall"] > test[c, "online_sgd"]["recall"] for c in CATEGORIES
    )
    example = CATEGORIES[0]
    lines = [
        "# BPR 학습 방식에 따른 추천 성적",
        "",
        (
            f"테스트 Recall@10의 세 시드 평균에서 튜토리얼 방식 Adam이 기존 SGD를 앞선 카테고리는 "
            f"{improved('online_sgd')}/4개, 단순 인기순을 앞선 카테고리는 {improved('popularity')}/4개였다. "
            f"Adam과 같은 배치·학습률을 쓴 SGD와 비교했을 때는 {improved('batch_sgd')}/4개에서 Adam의 적중률이 높았다. "
            f"SGD 안에서 배치 크기와 학습률을 함께 조정하면 적중률이 오른 카테고리는 {batch_wins}/4개였다. "
            "배치 크기와 학습률 각각의 기여는 두 변수를 따로 바꾸는 실험에서 구분할 수 있다."
        ),
        "",
        (
            f"예를 들어 {example}에서 테스트 사용자 8,000명 중 적중한 인원은 시드 평균 "
            f"기존 SGD {test[example, 'online_sgd']['hits']:.1f}명, Adam {test[example, 'adam']['hits']:.1f}명, "
            f"배치 SGD {test[example, 'batch_sgd']['hits']:.1f}명이다. 같은 사용자의 인기순 적중은 "
            f"{test[example, 'popularity']['hits']:.0f}명이었다."
        ),
        "",
        "## 실제 마지막 리뷰 상품을 맞힌 비율",
        "",
        (
            "각 칸은 같은 테스트 사용자 8,000명에 대한 Recall@10이다. 각 모델은 학습 시드 42·43·44의 평균이고 "
            "인기순은 학습 상호작용 수 내림차순에 동일한 과거 상품 제외 규칙을 적용한 결과다."
        ),
        "",
        "| 카테고리 | 인기순 | 기존 SGD | 튜토리얼 방식 Adam | Adam − 기존 SGD (%p) | 95% 구간 (%p) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in CATEGORIES:
        p = pair[c, "adam_minus_online_sgd"]
        lines.append(
            f"| {c} | {test[c, 'popularity']['recall']:.4%} | {test[c, 'online_sgd']['recall']:.4%} | "
            f"{test[c, 'adam']['recall']:.4%} | {100 * p['delta_recall']:+.4f} | "
            f"[{100 * p['recall_ci_lo']:+.4f}, {100 * p['recall_ci_hi']:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "## 최적화 방법만 바꾼 비교",
            "",
            (
                "기존 SGD는 학습 쌍마다 가중치를 한 번 갱신하며 학습률 0.05를 썼다. "
                "튜토리얼 방식 Adam은 최대 1,024쌍의 평균 기울기에 학습률 0.01을 적용한다. "
                "두 학습법의 차이에는 배치 크기와 학습률도 포함된다. 아래 대조군은 Adam과 같은 초기값·학습 쌍 순서·"
                "음성 표본·배치 크기·학습률을 쓰고 업데이트 방법만 기본 SGD로 바꿨다."
            ),
            "",
            "| 카테고리 | 배치 SGD Recall@10 | Adam Recall@10 | Adam − 배치 SGD (%p) | 기존 SGD NDCG@10 | 배치 SGD NDCG@10 | Adam NDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in CATEGORIES:
        online, batch, adam = (test[c, x] for x in ("online_sgd", "batch_sgd", "adam"))
        lines.append(
            f"| {c} | {batch['recall']:.4%} | {adam['recall']:.4%} | "
            f"{100 * (adam['recall'] - batch['recall']):+.4f} | {online['ndcg']:.6f} | {batch['ndcg']:.6f} | {adam['ndcg']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 추천 상품의 분포",
            "",
            (
                "각 사용자의 상위 10개를 합친 8만 개 자리에 몇 종류의 상품이 등장했는지와 "
                "학습 빈도 기준 상위 1% 상품이 차지한 자리의 비율을 시드별로 구한 뒤 평균했다."
            ),
            "",
            "| 카테고리 | 기존 SGD 상품 종류 | Adam 상품 종류 | 기존 SGD 인기 상위 1% 비중 | Adam 인기 상위 1% 비중 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for c in CATEGORIES:
        online, adam = test[c, "online_sgd"], test[c, "adam"]
        lines.append(
            f"| {c} | {online['distinct_items']:,.1f} | {adam['distinct_items']:,.1f} | "
            f"{online['top_one_pct_slot_share']:.2%} | {adam['top_one_pct_slot_share']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 해석 범위",
            "",
            (
                "이 비교는 기존 RQ1 성적을 확인한 뒤 실시했다. 네 카테고리 모두 원래 학습 분할 전체, 같은 검증 2,000명·"
                "테스트 8,000명, 학습 이력 5개, 상품 편향을 더한 64차원 BPR, L2 계수 0.05, 50 epochs를 썼다. "
                "테스트 정답이 카탈로그 밖이면 0점으로 집계했다. 모든 모델의 결과는 같은 FAISS Exact 내적 검색으로 계산했다."
            ),
            "",
            (
                "Adam은 미니배치에서 등장하지 않은 행의 모멘텀 업데이트까지 반영하는 CPU 구현이다. "
                "튜토리얼과 동일한 PyTorch 2.11.0 CPU Adam을 소규모 참조 계산에 사용했고, 본 실험에서는 SGD와 같은 "
                "난수 생성기·초기 가중치·표본 순서를 사용했다. 수치 검증 오차는 [PyTorch 대조 결과](optimizer_verification.json)에 있다."
            ),
            "",
            (
                "95% 구간은 테스트 사용자를 단위로 두 방법과 세 시드의 결과를 함께 2,000번 재표집한 것이다. "
                "값은 이번 학습 설정에서의 비교이며 각 최적화 방법에 맞춘 학습률·정규화 탐색이나 다른 이력 길이는 평가 범위 밖이다."
            ),
            "",
            (
                "검증·테스트의 시드별 적중 건수와 warm 지표는 [상세 결과](by_seed.csv), "
                "카테고리별 평균은 [요약](summary.csv), 차이와 구간은 [쌍별 비교](paired_differences.csv), "
                "모델·쿼리 지문과 검산은 [실행 근거](evaluation_checks.json)에 있다."
            ),
            "",
        ]
    )
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines))
    temp.replace(path)
