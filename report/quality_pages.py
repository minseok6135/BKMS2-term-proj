"""미래 리뷰를 정답으로 평가한 네 가지 추천 품질 분석."""

from math import isclose
from statistics import mean

from .data import LABELS, read_csv
from .popularity_chart import PopularityChart
from .review_evidence import gain_rows
from .review_sweep import future_hits_table


def methods_page():
    quality = {(r["category"], r["method"]): r for r in read_csv("category_quality.csv")}
    original = read_csv("all_history_results/summary.csv")
    seed_results = read_csv("all_history_results/by_seed.csv")
    source_methods = {"Exact": "exact", "ANN": "hnsw_ef160"}
    for row in original:
        cat, method = row["category"], row["method"]
        source = quality[cat, source_methods[method]]
        seeds = [r for r in seed_results if r["category"] == cat and r["method"] == method]
        if (sorted(r["seed"] for r in seeds) != ["42", "43", "44"]
                or sum(int(r["hits"]) for r in seeds) != int(source["hit_count_sum"])
                or not isclose(float(source["recall_10_all"]), float(row["recall"]))
                or not isclose(float(source["precision_10"]), float(row["precision"]))):
            raise ValueError(f"{LABELS[cat]}의 {method} 원 실험과 추천 품질 집계가 다릅니다.")

    table = [["카테고리", "Exact BPR", "HNSW", "인기순"]]
    for cat, label in LABELS.items():
        table.append([label, *[f"{float(quality[cat, method]['recall_10_all']):.5%}"
                               for method in ("exact", "hnsw_ef160", "popularity")]])
    averages = {
        (method, metric): mean(float(quality[c, method][metric]) for c in LABELS)
        for method in ("exact", "hnsw_ef160") for metric in ("precision_10", "recall_10_all")
    }
    hits = {method: sum(int(quality[c, method]["hit_count_sum"]) for c in LABELS)
            for method in ("exact", "hnsw_ef160")}
    return "추천 방법과 탐색 폭에 따른 미래 리뷰 적중", [
        ("h", "같은 테스트 사용자의 Recall@10"),
        ("p", "각 카테고리의 테스트 사용자 8,000명에게 이미 본 상품을 제외하고 10개를 추천했다. "
              "각 사용자의 적중 수를 그 사용자의 전체 미래 리뷰 상품 수로 나눈 뒤 평균했다."),
        ("table", table),
        ("note", "한 행에서 세 방법의 사용자 평균 Recall@10(%)을 비교한다. 예를 들어 Toys는 Exact 0.01701%, HNSW 0.01910%, 인기순 0.58354%다. "
                 "Exact와 HNSW는 세 학습 시드의 평균이며 HNSW 탐색 폭은 160이다. 인기순은 한 번 집계했다."),
        ("p", f"Exact와 HNSW는 각각 추천 960,000자리에서 {hits['exact']}건과 {hits['hnsw_ef160']}건을 맞혔다. "
              f"추천 자리 중 정답을 맞힌 비율(Precision@10)은 각각 {averages['exact','precision_10']:.5%}, {averages['hnsw_ef160','precision_10']:.5%}였고 "
              f"사용자 평균 Recall@10은 {averages['exact','recall_10_all']:.5%}, {averages['hnsw_ef160','recall_10_all']:.5%}였다. "
              "두 방법 모두 Toys에서 Patio로 갈 때 Recall이 낮아졌다가 Arts에서 다시 높아졌다. 인기순은 네 곳 모두 Recall이 가장 높았다."),
        ("h", "HNSW 탐색 폭에 따른 미래 리뷰 적중 수 (건)"),
        ("table", future_hits_table()),
        ("note", "행은 탐색 폭, 열은 카테고리다. 폭 160의 Health 열에 있는 4건은 8,000명 × 10자리 × 세 시드에서 맞힌 합계다. "
                 "따라서 Precision@10은 4 / 240,000 = 0.00167%다. 같은 조건의 사용자 평균 Recall@10은 위 표의 0.00833%다."),
        ("p", "탐색 폭을 넓혀도 적중 수는 꾸준히 늘지 않았다. Toys는 폭 40에서 13건을 맞혔으나 폭 160에서는 10건이었다. "
              "탐색이 더 찾아낸 고득점 상품이 사용자의 미래 리뷰 상품이어야 적중도 늘어난다."),
    ]


def popularity_page():
    rows = sorted(read_csv("popularity.csv"), key=lambda r: float(r["rare_catalog_share"]))
    ranks = [["카테고리", "인기 10개 상품의 학습 리뷰 비중", "1~10위 정답 수", "11~100위 정답 수"]]
    for row in rows:
        label = LABELS[row["category"]]
        ranks.append([label, f"{float(row['top10_share_train_reviews']):.3%}",
                      row["test_hits"], row["test_targets_rank_11_100"]])
    validation_hits = "·".join(row["validation_hits"] for row in rows)
    warm_recall = ", ".join(f"{float(row['test_macro_recall_available']):.4%}" for row in rows)
    total_hits = sum(int(row["test_hits"]) for row in rows)
    rare_targets = sum(int(row["available_rare_targets"]) for row in rows)
    if any(int(row["rare_recommendation_slots"]) for row in rows):
        raise ValueError("인기순 추천의 희소 상품 포함 여부가 달라졌습니다.")
    contrast, = read_csv("popularity_contrast.csv")
    gap, low, high = (float(contrast[key]) for key in ("estimate", "ci95_low", "ci95_high"))
    interval = f"{low:+.4f}~{high:+.4f}%p".replace("-", "−")
    percentile_gaps = ", ".join(
        f"{LABELS[row['category']]} {-float(row['mean_percentile_score_bpr_minus_popularity']):.2f}점"
        for row in read_csv("bpr_vs_popularity.csv"))
    return "희소 상품이 많을 때 인기순 추천은 어떻게 달라졌나?", [
        ("p", "학습 리뷰어 수가 많은 상품부터 정렬하고 동점은 상품 ID 순서로 풀었다. 각 사용자가 이미 본 상품을 건너뛰고 10개를 추천했다. "
              "검증과 테스트에는 같은 인기순을 적용했다."),
        ("chart", PopularityChart.from_rows(rows)),
        ("note", "가로축은 각 사용자의 전체 미래 리뷰 상품 중 추천 10개에 든 비율을 사용자별로 평균한 값이다. 한 행의 선은 서로 겹치지 않는 두 집단의 평균을 잇는다. "
                 "Health(희소 상품 69.05%)는 검증 1.2405%, 테스트 1.0235%다. "
                 f"검증 적중 건수는 위에서부터 {validation_hits}건이다."),
        ("p", "아래 행으로 갈수록 희소 상품 비율이 높다. 테스트 점은 계속 왼쪽으로 이동했고 검증 점은 Toys 이후 다시 오른쪽으로 이동했다. "
              f"검색 가능한 정답이 있는 31,689개 사용자·카테고리 쌍에서 그 정답만 분모로 삼아도 테스트 Recall은 {warm_recall} 순이었다."),
        ("h", "미래에 리뷰한 상품은 인기순 몇 위에 있었나"),
        ("table", ranks),
        ("note", "각 행의 첫 수치는 인기 상위 10개 상품에 모인 학습 리뷰의 비율이다. 뒤의 두 열은 이미 본 상품을 뺀 인기순에서 미래 정답이 든 횟수다. "
                 "Arts에서는 학습 리뷰의 0.574%가 상위 10개 상품에 모였고, 테스트 정답은 1~10위에 77건, 11~100위에 478건 들었다."),
        ("p", f"테스트 추천 320,000자리에서 {total_hits}건을 맞혔다. 추천된 상품은 모두 학습 리뷰어가 6명 이상이었고 "
              f"검색 가능한 희소 정답 {rare_targets:,}건은 한 번도 추천되지 않았다. Arts는 Patio보다 10위 안에 든 정답은 적고 11~100위에 든 정답은 많았다."),
        ("note", f"전체 후보를 기준으로도 검색 가능한 정답의 평균 순위 백분위 점수는 인기순이 BPR보다 {percentile_gaps} 높았다."),
        ("p", f"Arts의 테스트 Recall은 Patio보다 {-gap:.4f}%p 낮았다. Arts에서 Patio를 뺀 차이의 보수적 95% 구간은 {interval}로 0을 포함한다. "
              "카테고리 사이 사용자 중복을 확인하기 어려워 각 사용자 표본을 30,000회씩 복원추출하고 두 평균의 97.5% 구간으로 차이의 범위를 구했다. "
              "희소도 구간마다 카테고리가 한 곳이므로 희소도 자체의 영향을 분리하기는 어렵다."),
    ]


def cases_page():
    available = read_csv("category_availability.csv")
    fields = ("warm_targets", "test_targets", "both_three_seed_total", "exact_only_three_seed_total",
              "hnsw_only_three_seed_total", "both_miss_three_seed_total")
    totals = {key: sum(int(row[key]) for row in available) for key in fields}
    table = [["카테고리", "검색 가능 / 전체 정답", "양쪽 적중", "Exact만", "HNSW만", "양쪽 누락"]]
    for label, row in [(LABELS[r["category"]], r) for r in available] + [("합계", totals)]:
        table.append([label, f"{int(row['warm_targets']):,} / {int(row['test_targets']):,}",
                      *[f"{int(row[k]):,}" for k in fields[2:]]])
    warm, total = totals["warm_targets"], totals["test_targets"]
    both_miss = totals["both_miss_three_seed_total"]
    diagnostics = read_csv("diagnostics.csv")
    near = sum(int(r["miss_bpr_rank_11_100"]) for r in diagnostics)
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in diagnostics)
    if near + far != both_miss:
        raise ValueError("공동 누락 정답 수와 순위대별 합계가 다릅니다.")
    quality = read_csv("category_quality.csv")
    def mean_recall(method, column):
        return format(mean(float(r[column]) for r in quality if r["method"] == method), ".4%")

    return "HNSW만 맞힌 정답과 두 방법이 함께 놓친 정답", [
        ("p", f"네 카테고리의 테스트 사용자·카테고리 쌍 32,000건에서 미래 리뷰 상품은 {total:,}건이었다. "
              f"그중 {warm:,}건({warm/total:.2%})이 학습 카탈로그에 있었다. 탐색 폭 160에서 검색 가능한 정답이 "
              "같은 사용자의 Exact와 HNSW 상위 10개에 들었는지 대조했다."),
        ("table", table),
        ("note", "각 행의 첫 두 수는 사용자·상품 쌍의 개수다. Health의 미래 정답 17,539건 중 16,963건이 검색 가능했다. "
                 "오른쪽 네 열은 검색 가능한 정답을 세 시드에서 각각 한 번씩 센 결과다. Health는 16,963 × 3건 중 두 방법 모두 적중 4건, 공동 누락 50,885건이었다."),
        ("h", "두 방법이 함께 놓친 정답의 BPR 순위"),
        ("p", f"공동 누락 {both_miss:,}건 중 {near:,}건({near/both_miss:.2%})은 Exact 11~100위, "
              f"{far:,}건({far/both_miss:.2%})은 100위 밖이었다. 대부분은 전체 후보를 검색해도 BPR 점수가 추천 10위에 미치지 못했다."),
        ("p", "검색 가능한 정답이 하나 이상인 사용자만 남기고 그 정답만 분모로 삼으면 사용자 평균 Recall@10은 "
              f"Exact {mean_recall('exact','recall_10_all')}에서 {mean_recall('exact','recall_10_warm')}로, "
              f"HNSW {mean_recall('hnsw_ef160','recall_10_all')}에서 {mean_recall('hnsw_ef160','recall_10_warm')}로 바뀌었다. "
              "네 카테고리의 평균을 같은 비중으로 합쳤다."),
        ("h", "HNSW만 맞힌 세 정답의 순위"),
        ("table", [["카테고리 / 시드", "빠진 상품의 Exact 순위", "정답의 Exact 순위", "정답의 HNSW 순위"], *gain_rows()]),
        ("note", "한 행은 한 카테고리·시드에서 얻은 추가 적중 한 건이다. 순위를 왼쪽부터 읽으면 Toys·시드 42에서 HNSW가 Exact 7위 상품을 빠뜨렸고, "
                 "정답은 Exact 11위에서 HNSW 10위에 들었다."),
        ("p", "Patio에서는 6위가 빠져 정답이 11위에서, Arts에서는 10위가 빠져 정답이 12위에서 10위에 들었다. 세 사례 모두 정답의 BPR 점수는 원래 10위 상품보다 낮았다. "
              "탐색 폭 480에서는 세 건의 추가 적중이 사라졌고 모든 사용자·시드에서 두 방법이 맞힌 정답이 같았다."),
    ]


def history_page():
    effects = {(r["category"], r["metric"]): r for r in read_csv("history_effects.csv") if r["split"] == "test"}
    rows = read_csv("history_arms.csv")
    table = [["카테고리", "사용자 수", "첫 5개 이력", "전체 이력", "점수 차이 [95% 구간]"]]
    for row in rows:
        delta = effects[row["category"], "rank_score"]
        estimate, low, high = (float(delta[k]) for k in ("estimate", "ci95_low", "ci95_high"))
        table.append([LABELS[row["category"]], f"{int(row['users']):,}", f"{float(row['first5_rank_score']):.2f}",
                      f"{float(row['full_rank_score']):.2f}", f"{estimate:+.3f} [{low:+.3f}, {high:+.3f}]"])
    rank = effects["Equal_category_mean", "rank_score"]
    recall = effects["Equal_category_mean", "recall"]
    first, full = (round(3 * sum(float(row[arm + "_hit_count"]) for row in rows)) for arm in ("first5", "full"))
    users = sum(int(row["users"]) for row in rows)
    medians = {r["category"]:float(r["median_history"]) for r in read_csv("all_history_results/splits.csv")
               if r["split"] == "test"}
    if set(medians) != set(LABELS):
        raise ValueError("사용자 이력 중앙값의 카테고리를 확인하세요.")
    median_text = (f"네 곳 모두 {next(iter(medians.values())):g}개" if len(set(medians.values())) == 1 else
                   ", ".join(f"{label} {medians[cat]:g}개" for cat, label in LABELS.items()))
    pilot = {r["category"]: float(r["recall"]) for r in read_csv("pilot_exact.csv")}
    if set(pilot) != set(LABELS):
        raise ValueError("예비 실험의 카테고리가 다릅니다.")
    return "같은 사용자의 과거 리뷰를 더 쓰면 정답 순위가 오를까?", [
        ("h", "처음 5개 이력과 전체 과거 이력 비교"),
        ("p", f"과거 상품이 6개 이상인 {users:,}개 사용자·카테고리 쌍을 비교했다. 같은 사용자의 미래 정답, 상품 벡터, 추천 후보와 "
              "과거 상품 제외 규칙을 고정했다. 평가 사용자를 빼고 상품 벡터를 학습한 뒤, 첫 5개 또는 전체 이력으로 사용자 벡터를 각각 50회 갱신했다."),
        ("table", table),
        ("note", "각 카테고리의 같은 사용자를 가로로 비교한다. Health 1,265명의 정답 순위 점수는 첫 5개 이력에서 87.97점, 전체에서 88.32점으로 평균 0.350점 올랐다. "
                 "검색 가능한 정답이 1위면 100점, 최하위면 0점이다. 마지막 열의 대괄호는 차이의 95% 구간이다. "
                 "같은 사용자의 세 시드 차이를 평균하고 사용자 단위로 2,000회 복원추출해 95% 구간을 구했다."),
        ("p", f"네 카테고리를 같은 비중으로 평균하면 전체 이력의 점수가 {float(rank['estimate']):.3f}점 높았다"
              f"(95% 구간 {float(rank['ci95_low']):.3f}~{float(rank['ci95_high']):.3f}점). "
              f"세 시드를 합친 상위 10개 적중은 {first}건에서 {full}건으로 늘었다. 전체 정답 기준 Recall@10 증가폭은 "
              f"{100*float(recall['estimate']):.4f}%p였다(95% 구간 {100*float(recall['ci95_low']):+.4f}~{100*float(recall['ci95_high']):+.4f}%p)."),
        ("h", "예비 실험 및 전체 사용자와의 차이"),
        ("p", f"별도 예비 실험에서는 상품 7개 이상을 리뷰한 사용자의 첫 5개 상품으로 학습해 Exact Recall@10이 {mean(pilot.values()):.5%}였다. "
              "이때는 평가 사용자와 예측 시점도 달랐다. 위 표는 같은 사용자의 같은 미래 상품을 두고 이력 길이만 바꾼 결과다."),
        ("p", f"주 실험에서 테스트 사용자의 과거 상품 수 중앙값은 {median_text}였다. 위의 이력 효과를 전체 사용자에게 적용하기는 어렵다. "
              "정답의 평균 순위가 올라도 10위 밖에 머물면 해당 상품은 Recall@10에 기여하지 않는다."),
    ]
