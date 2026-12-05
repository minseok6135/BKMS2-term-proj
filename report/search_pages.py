"""카테고리 선정과 검색 조건, 공통 탐색 폭에서 측정한 목록 일치율."""
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from statistics import mean

from .data import LABELS, read_csv


def pct(value):
    percent = Decimal(str(value)) * 100
    return f"{percent.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def design_page():
    census = {r["category"]: r for r in read_csv("selection_census.csv")}
    splits = {r["category"]: r for r in read_csv("all_history_results/splits.csv") if r["split"] == "test"}
    if len(census) != 33 or set(splits) != set(LABELS):
        raise ValueError("카테고리 선정 자료와 테스트 분할을 확인하세요.")
    catalog_sizes = [int(r["train_items"]) for r in census.values()]
    rare_shares = [float(r["item_degree_le5_ratio"]) for r in census.values()]
    histories = [float(census[c]["mean_train_history"]) for c in LABELS]
    table = [["카테고리", "선정 시 상품 수", "선정 시 희소 비율", "본 실험 상품 수", "본 실험 희소 비율"]]
    for category, label in LABELS.items():
        old, new = census[category], splits[category]
        table.append([label, f"{int(old['train_items']):,}", pct(old["item_degree_le5_ratio"]),
                      f"{int(new['train_items']):,}", pct(new["train_item_degree_le5_ratio"])])
    return "카테고리 선정과 공통 실험 조건", [
        ("h", "상품 수와 사용자 이력이 비슷한 네 카테고리"),
        ("p", f"Amazon Reviews 2023의 {len(census)}개 카테고리에서 마지막 두 상품을 사용자별로 보류해 선정용 통계를 만들었다. "
              f"학습 카탈로그의 크기는 {min(catalog_sizes):,}~{max(catalog_sizes):,}개, 리뷰어가 1~5명인 상품 비율은 "
              f"{min(rare_shares):.2%}~{max(rare_shares):.2%}였다. 희소 비율 65~85%를 5%p 간격으로 나눠 각 구간에서 한 곳씩 골랐다. "
              f"선정된 네 곳은 학습 상품이 약 50만 개였고 사용자당 학습 상품도 평균 {min(histories):.2f}~{max(histories):.2f}개였다."),
        ("table", table),
        ("note", f"각 행은 한 카테고리다. 가로로 앞 두 열은 선정용 학습 카탈로그, 뒤 두 열은 본 실험의 시간순 분할에서 얻은 학습 카탈로그를 나타낸다. Health 행을 보면 본 실험의 상품 {table[1][3]}개 중 {table[1][4]}가 리뷰어 1~5명인 상품이다."),
        ("h", "학습·검증·테스트 분할"),
        ("p", "사용자별로 같은 상품의 첫 리뷰만 남기고, 고유 상품을 3개 이상 리뷰한 사용자를 골랐다. "
              "시간순으로 앞 80%(내림)를 학습에 쓰되 마지막 두 상품은 항상 남겼다. 학습 이후에 리뷰한 모든 상품을 미래 정답으로 두었다. "
              "카테고리마다 검증 사용자 2,000명과 테스트 사용자 8,000명을 중복 없이 추출했다."),
        ("h", "모델과 탐색 폭"),
        ("p", "64차원 BPR을 Adam으로 50에포크 학습했다. 학습 시드 42·43·44 각각에서 Exact와 HNSW는 같은 사용자 벡터, 상품 벡터, 상품 편향을 썼다. "
              "HNSW 그래프의 구축 조건은 M=32, efConstruction=40이었다. 인기순은 학습 기간에 리뷰한 사람 수가 많은 상품부터 추천했다."),
        ("p", "카테고리 간 주 비교에는 원 실험에서 네 곳에 공통으로 적용한 최대 탐색 폭인 efSearch=160을 사용했다. "
              "탐색 폭 자체의 영향을 확인할 때만 네 카테고리의 값을 함께 바꿨다."),
    ]


def category_overlap_page():
    def fixed_rows(filename):
        rows = [row for row in read_csv(filename) if row["efSearch"] == "160"]
        if len(rows) != len(LABELS) or {row["category"] for row in rows} != set(LABELS):
            raise ValueError(f"공통 탐색 폭 집계를 확인하세요: {filename}")
        return {row["category"]: row for row in rows}

    validation = fixed_rows("search_validation.csv")
    tests = fixed_rows("search_settings.csv")
    metrics = fixed_rows("ef160_comparison.csv")
    slots = fixed_rows("ef_unseen_summary.csv")["Health_and_Household"]
    original = [r for r in read_csv("all_history_results/search_overlap.csv") if r["efSearch"] == "160"]
    table = [["카테고리", "검증 · 과거 포함", "테스트 · 과거 포함", "테스트 · 과거 제외"]]
    filter_gaps, repeat_gaps = [], []
    for cat, label in LABELS.items():
        v, test, m = validation[cat], tests[cat], metrics[cat]
        raw, filtered = float(test["test_raw_overlap"]), float(test["test_filtered_overlap"])
        val = float(v["three_seed_mean_raw_overlap"])
        if (test["seeds"] != "42,43,44" or int(test["hnsw_users_across_seeds"]) != 24000
                or not isclose(val, mean(float(v[f"seed_{s}"]) for s in (42, 43, 44)))
                or not isclose(filtered, float(m["filtered_top10_overlap"]))):
            raise ValueError(f"{label}의 공통 탐색 폭 측정 조건과 목록 일치율을 확인하세요.")
        table.append([label, pct(val), pct(raw), pct(filtered)])
        filter_gaps.append(100 * (filtered - raw))
        first = mean(float(r["test_ann_recall"]) for r in original if r["category"] == cat)
        repeat_gaps.append(100 * abs(first - raw))
    patio = metrics["Patio_Lawn_and_Garden"]
    arts = metrics["Arts_Crafts_and_Sewing"]
    return "희소 상품 비율과 전체 목록 일치율", [
        ("p", "탐색 폭을 160으로 고정하고 카탈로그의 희소 상품 비율이 다른 네 곳을 비교했다. "
              "이미 리뷰한 상품을 제외했을 때, 희소 상품 비율이 높아지는 순서와 Exact·HNSW 목록 일치율의 순서는 달랐다."),
        ("figure", "scatter"),
        ("note", f"점 하나는 한 카테고리다. Arts 점의 가로값 {pct(arts['rare_catalog_share'])}는 전체 학습 상품 중 리뷰어 1~5명인 상품 비율이다. 세로값 {pct(arts['filtered_top10_overlap'])}는 과거 상품을 제외한 Exact 추천 자리 중 같은 사용자·시드의 HNSW 상위 10개에도 들어간 비율이다."),
        ("p", f"Patio에서 Arts로 가면 희소 상품 비율은 {pct(patio['rare_catalog_share'])}에서 {pct(arts['rare_catalog_share'])}로 높아졌다. "
              f"이때 전체 일치율도 {pct(patio['filtered_top10_overlap'])}에서 {pct(arts['filtered_top10_overlap'])}로 다시 올랐다."),
        ("h", "이미 리뷰한 상품을 후보에서 제외했을 때"),
        ("table", table),
        ("p", f"각 행은 카테고리다. 왼쪽 두 수치는 과거 리뷰 상품을 후보에 둔 검증·테스트 결과다. 오른쪽 두 수치를 비교하면 같은 테스트 사용자에서 과거 상품을 제외하고 열 자리를 채웠을 때 일치율이 {min(filter_gaps):.2f}~{max(filter_gaps):.2f}%p 높아졌다."),
        ("note", f"Health 행의 마지막 값 {table[1][-1]}는 Exact 추천 {int(slots['exact_slots']):,}자리(8,000명 × 10개 × 세 시드) 중 HNSW가 {int(slots['overlap_slots']):,}자리를 찾았다는 뜻이다. 한 사용자의 한 시드에서는 10% 단위지만 전체 자리를 합산한 비율에는 소수점이 생긴다."),
        ("note", f"과거 상품을 포함한 테스트 일치율은 원 실험과 최대 {max(repeat_gaps):.3f}%p 차이였다. "
                 "자료  search_validation.csv · search_settings.csv · ef160_comparison.csv."),
    ]
