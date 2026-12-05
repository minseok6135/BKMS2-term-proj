"""학습 리뷰어 수와 HNSW 추천 목록을 대조한 집계."""
from statistics import mean

from .data import LABELS, read_csv


def links_per_slot(rows, kind):
    return sum(int(r[kind + "_incoming_sum"]) for r in rows) / sum(int(r[kind + "_slots"]) for r in rows)


def gain_rows():
    """Case/seed, omitted Exact item's rank, true target's Exact and HNSW ranks."""
    common = [r for r in read_csv("ef_unseen_summary.csv") if r["efSearch"] == "480"]
    if ({r["category"] for r in common} != set(LABELS) or len(common) != len(LABELS)
            or any(int(r[k]) for r in common for k in ("only_hnsw", "only_exact"))):
        raise ValueError("Updated fixed-breadth audit requires revisiting the hit comparison")
    rows = read_csv("hnsw_only_cases.csv")
    result = []
    for r in rows:
        if (r["tied_at_exact_cutoff"] != "False" or int(r["ef480_hnsw_slot"]) != 0 or r["ef480_missing_exact_ranks"]):
            raise ValueError("Updated case audit requires revisiting the interpretation")
        result.append([r["category"].split("_")[0] + " / " + r["seed"],
                       r["legacy_ef160_missing_exact_ranks"], r["exact_filtered_rank"],
                       r["legacy_ef160_hnsw_slot"]])
    return result


def graph_page():
    measurements = read_csv("hnsw_indegree.csv")
    bands = ("1-5", "6+")
    seeds = ("42", "43", "44")
    keyed = {(r["category"], r["seed"], r["reviewers"]):r for r in measurements}
    if len(measurements) != len(LABELS)*len(seeds)*len(bands) or set(keyed) != {
            (c, s, b) for c in LABELS for s in seeds for b in bands}:
        raise ValueError("유입 연결 수 집계가 누락되었거나 중복되었습니다.")
    graph_table, catalog = [], {b:[] for b in bands}
    for cat in LABELS:
        row = [LABELS[cat]]
        for b in bands:
            group = [keyed[cat,s,b] for s in seeds]
            row.append(f"{links_per_slot(group,'all'):,.2f}")
            catalog[b].append(mean(float(r["group_catalog_mean_in"]) for r in group))
        graph_table.append(row)
    by_band = {b:[r for r in measurements if r["reviewers"] == b] for b in bands}
    rare, common = (by_band[b] for b in bands)
    graph_low = sum(links_per_slot([keyed[c,s,bands[0]]],"all") < links_per_slot([keyed[c,s,bands[1]]],"all")
                    for c in LABELS for s in seeds)
    reversed_catalog = sum(float(keyed[c,s,bands[0]]["group_catalog_mean_in"]) > float(keyed[c,s,bands[1]]["group_catalog_mean_in"])
                           for c in LABELS for s in seeds)
    recovered_higher = sum(links_per_slot([r],"recovered") > links_per_slot([r],"missed") for r in measurements)
    return "그래프의 연결 수와 상품 회수는 어떤 관계였나?", [
        ("h", "Exact가 추천한 상품에 들어오는 연결 수"),
        ("p", "HNSW 그래프의 0층에서 각 상품을 이웃으로 등록한 다른 상품 수를 셌다. "
              f"Exact 상위 10개에 등장한 횟수만큼 가중하면 희소 상품은 평균 {links_per_slot(rare,'all'):,.2f}개, 리뷰어가 6명 이상인 상품은 "
              f"{links_per_slot(common,'all'):,.2f}개의 연결을 받았다. {graph_low}개 카테고리·시드 조합에서 희소 상품의 평균이 낮았다."),
        ("table", [["카테고리", "리뷰어 1~5명", "리뷰어 6명 이상"], *graph_table]),
        ("note", f"행은 카테고리, 오른쪽 두 열은 추천 상품의 학습 리뷰어 수다. Health 행을 보면 Exact 추천 자리에서 상품 하나를 가리키는 연결은 평균 {graph_table[0][1]}개(1~5명), {graph_table[0][2]}개(6명 이상)다. 한 상품이 이웃으로 등록할 수 있는 수는 최대 64개지만, 그 상품을 가리키는 수에는 같은 상한이 없다."),
        ("p", f"반면 전체 카탈로그에서 상품당 한 번씩 세면 {reversed_catalog}개 조합에서 희소 상품의 평균 연결 수가 더 많았다. "
              f"카테고리별로 희소 상품은 {min(catalog['1-5']):.2f}~{max(catalog['1-5']):.2f}개, 리뷰어 6명 이상 상품은 {min(catalog['6+']):.2f}~{max(catalog['6+']):.2f}개였다."),
        ("h", "같은 상품군에서 회수한 자리와 놓친 자리"),
        ("table", [["Exact 추천 자리", "리뷰어 1~5명", "리뷰어 6명 이상"],
                   ["HNSW도 회수", f"{links_per_slot(rare,'recovered'):,.2f}", f"{links_per_slot(common,'recovered'):,.2f}"],
                   ["HNSW가 누락", f"{links_per_slot(rare,'missed'):,.2f}", f"{links_per_slot(common,'missed'):,.2f}"]]),
        ("note", f"위·아래 행은 각각 HNSW가 되찾은 자리와 놓친 자리다. 한 열을 세로로 읽으면 같은 상품군끼리 비교할 수 있다. 네 카테고리와 세 시드를 합치면 1~5명 상품의 평균 유입 연결 수는 회수한 자리에서 {links_per_slot(rare,'recovered'):,.2f}개, 놓친 자리에서 {links_per_slot(rare,'missed'):,.2f}개였다."),
        ("p", f"카테고리·시드·상품군별 {recovered_higher}개 조합에서 모두 HNSW가 되찾은 상품에 들어오는 연결이 평균적으로 더 많았다. "
               "연결 수가 비슷한 상품끼리 비교해도 회수율 차이가 남는지는 2.4절에서 다룬다. 2.5절에서는 같은 질의를 다시 실행하면서 표적으로 향하는 연결을 차단하고 표적의 점수가 실제로 계산됐는지 추적했다."),
    ]
