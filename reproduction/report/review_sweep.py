"""같은 탐색 폭에서 목록 일치율과 미래 리뷰 적중을 각각 집계한다."""
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from statistics import mean

from .data import LABELS, read_csv
from .sweep_charts import SweepChart

GRID = (10, 20, 40, 80, 160, 320, 480)
ORIGINAL_GRID = GRID[:5]


def grid():
    rows = read_csv("ef_unseen_summary.csv")
    data = {(r["category"], int(r["efSearch"])): r for r in rows}
    seeds = read_csv("ef_unseen_by_seed.csv")
    expected = {(cat, ef) for cat in LABELS for ef in GRID}
    if set(data) != expected or len(rows) != len(expected) or len(seeds) != 3 * len(expected):
        raise ValueError("카테고리와 탐색 폭 집계를 확인하세요.")
    for (category, ef), total in data.items():
        group = [r for r in seeds if r["category"] == category and int(r["efSearch"]) == ef]
        if (sorted(row["seed"] for row in group) != ["42", "43", "44"]
                or any(sum(int(row[key]) for row in group) != int(total[key])
                       for key in ("exact_slots", "overlap_slots", "hnsw_hits", "exact_hits"))
                or not isclose(float(total["overlap"]), int(total["overlap_slots"]) / int(total["exact_slots"]))
                or (ef == 160 and any(row["archived_list_verified"] != "True" for row in group))):
            raise ValueError(f"시드별 탐색 폭 집계가 일치하지 않습니다: {category} / {ef}")
    return data


def future_hits_table():
    data = grid()
    return [["efSearch", *LABELS.values()]] + [
        [str(ef), *[data[cat, ef]["hnsw_hits"] for cat in LABELS]] for ef in GRID]


def percent_cell(ratio):
    return str((ratio * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def original_overlap_table():
    rows = read_csv("all_history_results/search_overlap.csv")
    table = [["efSearch", *LABELS.values(), "네 곳 평균"]]
    for ef in ORIGINAL_GRID:
        values = []
        for cat in LABELS:
            group = [r for r in rows if r["category"] == cat and int(r["efSearch"]) == ef]
            if sorted(r["seed"] for r in group) != ["42", "43", "44"]:
                raise ValueError(f"원 실험의 세 시드가 모두 필요합니다: {cat} / {ef}")
            values.append(mean(Decimal(r["test_ann_recall"]) for r in group))
        table.append([str(ef), *map(percent_cell, values), percent_cell(mean(values))])
    return table


def overlap_sweep_page():
    data = grid()
    chart = SweepChart(
        GRID,
        tuple((label, tuple(100 * float(data[cat, ef]["overlap"]) for ef in GRID)) for cat, label in LABELS.items()),
        (40, 60, 80, 100), "Exact와 HNSW의 목록 일치율 (%)", ".2f", "%",
    )
    original = original_overlap_table()
    changes = [[100 * (float(data[c, b]["overlap"]) - float(data[c, a]["overlap"])) for c in LABELS]
               for a, b in ((10, 20), (160, 320))]
    return "탐색 폭에 따른 카테고리별 목록 일치율", [
        ("p", "efSearch는 HNSW가 그래프 탐색 중 유지하는 후보 목록의 폭이다. 각 실험 안에서는 카테고리·시드별로 "
              "모델과 그래프를 고정했다. 원 실험과 후속 실험은 과거에 리뷰한 상품을 후보에 넣는지에 따라 나눠 읽는다."),
        ("h", "원 실험 · 과거 리뷰 상품을 포함한 일치율 (%)"),
        ("table", original),
        ("note", f"행은 탐색 폭, 열은 카테고리다. 160행의 Health 값 {original[-1][1]}%는 Exact 상위 10개 중 "
                 "HNSW에서도 찾은 비율을 사용자와 세 시드에 걸쳐 평균한 수치다. 마지막 열은 네 카테고리의 단순 평균이다."),
        ("h", "후속 실험 · 과거 리뷰 상품을 제외한 일치율 (%)"),
        ("chart", chart),
        ("note", "가로축은 탐색 폭(로그 눈금), 세로축은 목록 일치율(%)이다. 카테고리별 한 점의 분모는 Exact 추천 24만 자리"
                 "(8,000명 × 10개 × 세 시드)다. 빈 원은 폭 160을 표시한다. "
                 f"Health에서는 그중 {float(data['Health_and_Household', 160]['overlap']):.2%}를 HNSW도 찾았다."),
        ("p", f"과거 상품을 제외한 경우 폭을 넓힐 때마다 네 곳의 일치율이 올랐다. 10에서 20으로 늘릴 때는 "
              f"{min(changes[0]):.1f}~{max(changes[0]):.1f}%p, 160에서 320으로 늘릴 때는 "
              f"{min(changes[1]):.1f}~{max(changes[1]):.1f}%p 올랐다. Patio는 일곱 폭 모두 일치율이 가장 낮았다."),
        ("note", "폭 160에서 다시 구한 HNSW 목록은 "
                 "네 카테고리·세 시드 모두 보관한 목록과 같았다. 자료  all_history_results/search_overlap.csv · ef_unseen_summary.csv · ef_unseen_by_seed.csv."),
    ]
