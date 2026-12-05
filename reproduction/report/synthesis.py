"""카테고리별 관측 결과와 통합 보고서 본문."""
from math import isclose

from .data import LABELS, link_findings, read_csv
from .link_study import DOI as LIU_MDM_DOI
from .recovery_chart import RecoveryChart


def rates():
    metrics = {r["category"]:r for r in read_csv("ef160_comparison.csv")}
    degrees = {r["category"]:r for r in read_csv("ef160_recovery_by_degree.csv") if r["protocol"]=="filtered"}
    data = []
    for c, name in LABELS.items():
        m, d = metrics[c], degrees[c]
        n1, n2 = (int(d[k]) for k in ("rare_exact_slots", "nonrare_exact_slots"))
        h1, h2 = (int(d[k]) for k in ("rare_recovered", "nonrare_recovered"))
        assert n1+n2 == 240000 and isclose((h1+h2)/(n1+n2), float(m["filtered_top10_overlap"]))
        assert isclose(n1/(n1+n2),float(m["rare_share_of_exact_top10"]))
        data.append(dict(name=name, catalog=float(m["rare_catalog_share"]), weight=n1/(n1+n2),
                         rare=h1/n1, other=h2/n2, overlap=(h1+h2)/(n1+n2), n1=n1,n2=n2,h1=h1,h2=h2,
                         times=m))
    return data


def questions_page():
    return "연구 질문과 평가 지표", [
        ("p", "희소 상품이 많은 카테고리일수록 HNSW가 Exact 상위 10개를 덜 찾아내는가? 진행보고서의 이 질문에서 출발했다. 희소 상품은 학습 기간에 리뷰한 사람이 1~5명인 상품이다. 사용자가 나중에 리뷰한 상품을 추천했는지도 별도로 평가했다."),
        ("h", "세 방법은 어떤 상품을 추천하나"),
        ("p", "BPR은 사용자가 본 상품에 더 높은 점수를 주도록 학습하는 개인화 순위 모델이다. Exact는 그 점수를 모든 후보에 계산해 상위 10개를 고른다. HNSW는 같은 사용자·상품 벡터와 상품 편향으로 그래프의 이웃을 탐색해 10개를 고른다. 인기순은 학습 기간에 리뷰한 사람이 많은 상품부터 고른다."),
        ("h", "같은 추천 10개를 평가하는 세 가지 기준"),
        ("table", [["지표", "분자", "분모"],
                   ["목록 일치율", "두 목록에 공통으로 든 상품 수", "Exact 추천 10개"],
                   ["상품군별 회수율", "그 상품군에서 HNSW도 찾은 자리 수", "Exact 추천 중 해당 상품군의 자리 수"],
                   ["추천 Recall@10", "추천에 든 미래 리뷰 상품 수", "해당 사용자의 전체 미래 리뷰 상품 수"]]),
        ("note", "한 행은 한 지표다. 왼쪽에서 지표를 고른 뒤, 가운데 열에서 무엇을 맞혔는지, 오른쪽 열에서 무엇을 기준으로 나눴는지 읽는다. Recall@10은 사용자별 비율을 평균하며, 학습에 없던 미래 상품도 분모에 넣는다."),
        ("p", "예를 들어 Exact의 10개 중 9개가 HNSW에도 들면 목록 일치율은 90%다. Exact에 든 희소 상품 두 개 중 하나를 HNSW가 찾았다면 희소 상품 회수율은 50%다. 사용자가 나중에 리뷰한 두 상품이 추천 목록에 하나도 없다면 그 사용자의 Recall@10은 0%다."),
        ("h", "카테고리 간 비교와 상품군 간 비교"),
        ("p", "카테고리 간에는 희소 상품 비율에 따라 목록 일치율과 미래 리뷰 예측이 어떻게 달라지는지 비교했다. 각 카테고리 안에서는 Exact가 고른 두 상품군의 회수율을 비교했다. 이어 표적 상품으로 들어오는 연결을 차단하고, HNSW가 그 상품까지 도달하는지 확인했다."),
        ("note", "질의 시간은 사용자 한 명에게 추천 10개를 반환할 때까지의 밀리초(ms)로 측정했다. 중앙값과 95백분위(p95)를 함께 보고한다."),
    ]


def recovery_page(data):
    thresholds = read_csv("reviewer_degree_thresholds.csv")
    pooled = [r for r in thresholds if r["seed"] == "pooled"]
    main = {r["category"]:r for r in pooled if r["cutoff"] == "5"}
    table = [["카테고리", "Exact 추천 중 희소 비중", "회수율 격차 (%p)", "격차의 95% 신뢰구간 (%p)"]]
    for category, row in zip(LABELS, data):
        r = main[category]
        gap, low, high = (-100*float(r[k]) for k in ("lower_minus_higher","ci95_high","ci95_low"))
        table.append([row["name"], f"{row['weight']:.2%}",
                      f"{gap:.2f}", f"{low:.2f}~{high:.2f}"])

    detail = {(r["category"],r["reviewers"]):float(r["recovery"])
              for r in read_csv("reviewer_degree_detail.csv") if r["seed"]=="pooled"}
    high_degree = [detail[c,"21+"] for c in LABELS]
    by_seed = [r for r in thresholds if r["seed"] in ("42","43","44")]
    if len(by_seed) != 48 or any(float(r[k]) >= 0 for r in by_seed for k in ("lower_minus_higher","equal_rank_lower_minus_higher")):
        raise ValueError("리뷰어 수 기준별 회수율 결과를 확인하세요.")
    rank_change = max(abs(float(r["lower_minus_higher"])-float(r["equal_rank_lower_minus_higher"])) for r in pooled)*100
    health, _, patio, arts = data
    expected = arts["weight"]*patio["rare"] + (1-arts["weight"])*patio["other"]
    return "리뷰어 수에 따른 HNSW 회수율 차이", [
        ("p", "탐색 폭 160에서 과거 리뷰 상품을 제외한 Exact 추천 24만 자리(8,000명 × 10개 × 세 시드)를 학습 리뷰어 수로 나눴다. 같은 사용자·시드의 HNSW 상위 10개에도 있는 상품은 회수로 셌다."),
        ("chart", RecoveryChart(data)),
        ("note", f"각 행은 한 카테고리다. 가로축은 Exact가 해당 상품군에서 고른 자리 중 HNSW도 찾은 비율(%)이다. Health 행의 빈 원은 1~5명 상품 {health['rare']:.2%}({health['h1']:,}/{health['n1']:,}자리), 마름모는 6명 이상 상품 {health['other']:.2%}({health['h2']:,}/{health['n2']:,}자리)다."),
        ("table", table),
        ("note", f"표의 각 행도 한 카테고리다. Health 행을 가로로 읽으면, Exact 추천 중 {health['weight']:.2%}가 희소 상품이고 두 점의 차이(6명 이상 − 1~5명)는 {table[1][2]}%p다. 마지막 열은 같은 사용자의 추천 자리와 세 시드를 묶어 구한 카테고리별 95% 신뢰구간이다. 다중비교 보정은 적용하지 않았다."),
        ("h", "Arts의 전체 일치율이 Patio보다 높은 이유"),
        ("p", f"전체 일치율은 Exact 추천에서 각 군이 차지한 비중으로 가중한 평균이다. Arts의 희소 상품 비중은 카탈로그에서 {arts['catalog']:.2%}, Exact 추천에서 {arts['weight']:.2%}였다. 이 추천 구성에 Patio의 두 회수율을 적용하면 {expected:.2%}다. Arts는 두 군 모두 Patio보다 잘 회수해 실제로는 {arts['overlap']:.2%}였다."),
        ("h", "희소 기준과 Exact 순위를 바꿔도 유지된 차이"),
        ("p", f"희소 기준을 리뷰어 1·3·5·10명 이하로 바꾼 {len(by_seed)}개 비교(네 카테고리 × 세 시드 × 네 기준)에서 모두 기준 이하 상품의 회수율이 낮았다. 두 집단의 Exact 순위 1~10위에 같은 가중치를 줘도 방향이 같았고, 세 시드를 합친 격차는 최대 {rank_change:.2f}%p 달라졌다."),
        ("p", f"리뷰어 21명 이상인 상품의 회수율은 네 곳에서 {min(high_degree):.2%}~{max(high_degree):.2%}였다. 반면 Health에서는 1명일 때 {detail['Health_and_Household','1']:.2%}, 3명일 때 {detail['Health_and_Household','3']:.2%}였다. 리뷰어 수가 한 명 늘 때마다 회수율이 오른다거나 5명에서 급변한다고 보기는 어렵다."),
    ]


def latency_page(data, repeat_blocks):
    table=[["카테고리","Exact p50","Exact p95","HNSW p50","HNSW p95","인기순 p50","인기순 p95","Exact p95 ÷ HNSW p95"]]
    for row in data:
        t=row["times"]
        times=[float(t[f"{name}_{q}_ms"]) for name in ("exact","hnsw","popularity") for q in ("p50","p95")]
        table.append([row["name"],*[f"{v:.3f}" for v in times],f"{times[1]/times[3]:.2f}배"])
    return ("전체 사용자에서 측정한 방법별 응답 시간",[
        ("p","카테고리마다 테스트 사용자 8,000명을 대상으로 사용자 한 명에게 과거 리뷰 상품을 제외하고 10개를 반환하는 시간을 측정했다. HNSW 탐색 폭은 네 곳 모두 160이었다."),
        ("h","질의 시간의 중앙값과 95백분위 (ms)"),
        ("table",table),
        ("p",f"각 행은 카테고리다. 각 방법의 두 열은 p50(중앙값)과 p95(질의 100건 중 약 95건이 끝나는 시간)를 나타낸다. Health 행의 p95는 Exact {table[1][2]}ms, HNSW {table[1][4]}ms다. 마지막 열의 {table[1][-1]}는 Exact의 p95가 HNSW의 몇 배인지 나타낸다."),
        ("note","메모리에 준비된 후보에서 과거 리뷰 상품을 거르고 10개를 반환할 때까지 측정했다. AMD EPYC 7502에서 작업당 한 스레드로 네 카테고리를 동시에 측정했다. 인기순은 같은 노드에서 별도로 쟀다. HNSW 인덱스에 학습 상품을 삽입하는 데 걸린 시간(카테고리별 세 시드 중앙값 95~118초)은 질의 시간에서 제외했다."),
        *repeat_blocks,
    ])


def discussion(data):
    health, _, patio, arts = data
    link = link_findings()
    reach = (f"{link['lost']:,}자리 모두에서" if link["lost"] == link["unvisited_losses"]
             else f"{link['lost']:,}자리 중 {link['unvisited_losses']:,}자리에서")
    return "연구 질문별 결론과 해석 범위", [
        ("h", "카테고리의 희소도가 높을수록 전체 일치율이 낮아졌나?"),
        ("p", f"네 카테고리에서 그런 순서는 나타나지 않았다. Health의 학습 상품 중 {health['catalog']:.2%}가 희소했지만 Exact 상위 10개에서 차지한 자리는 {health['weight']:.2%}였다. 이 자리의 회수율은 {health['rare']:.2%}, 나머지 자리의 회수율은 {health['other']:.2%}여서 전체는 {health['overlap']:.2%}였다. 희소 상품 비율이 가장 높은 Arts의 전체 일치율도 Patio보다 {100*(arts['overlap']-patio['overlap']):.2f}%p 높았다."),
        ("h", "어떤 상품을 놓쳤고, 그래프 연결이 어떤 역할을 했나?"),
        ("p", f"같은 카테고리 안에서는 네 곳 모두 Exact가 고른 희소 상품을 HNSW가 덜 되찾았다. 같은 카테고리·시드·Exact 순위에서 두 상품군의 유입 연결 수 분포까지 맞추자, 비교 가능한 자리의 평균 회수율 격차는 {link['obs_before_pp']:.2f}%p에서 {link['obs_after_pp']:.2f}%p로 줄었다."),
        ("p", f"같은 수의 다른 연결을 차단했을 때와 비교하면, 표적으로 들어오는 연결을 차단한 조건에서 회수율은 희소 상품 {link['rare_loss_pp']:.2f}%p, 6명 이상 상품 {link['nonrare_loss_pp']:.2f}%p 낮아졌다. 이때 새로 놓친 {reach} HNSW는 표적의 점수를 한 번도 계산하지 않았다. 이 효과는 실험한 12개 그래프와 차단 조건에서 측정했다. 리뷰어 수가 적다는 사실 자체의 효과는 별도로 검증해야 한다."),
        ("h", "실제 미래 리뷰 예측"),
        ("p", "탐색 폭 160에서 HNSW는 Exact가 맞힌 36건을 모두 포함하고 3건을 더 맞혔다. 두 방법이 함께 놓친 검색 가능 정답의 99.77%는 BPR 점수로 100위 밖에 있었다. 이 데이터에서는 Exact에 가깝게 검색하는 것만으로 미래 리뷰 예측을 크게 개선하기 어려웠다."),
        ("p", "테스트에서는 인기순이 네 곳 모두에서 가장 높은 Recall@10을 기록했고, 희소 상품 비율이 높은 카테고리일수록 그 값이 낮았다. 별도 검증 사용자에서는 Toys 이후 다시 높아졌다. 희소도 구간마다 카테고리가 한 곳이어서 카테고리 간 차이를 희소도만으로 설명하기는 어렵다."),
        ("h", "검색 시간"),
        ("p", "전체 테스트 사용자에서 탐색 폭 160인 HNSW의 p95는 네 카테고리 모두 Exact보다 짧았다. 실행 순서를 균형 있게 배정한 별도 표본에서는 네 곳 모두 탐색 폭을 넓힐수록 p95가 늘었다. 이 시간은 측정한 CPU, 동시 부하, 질의 방식에서 얻은 값이다."),
    ]


def appendix():
    audit = read_csv("baseline_reconciliation.csv")
    cases = {(row["category"], int(row["seed"])) for row in audit}
    if (len(audit) != 12 or cases != {(cat, seed) for cat in LABELS for seed in (42, 43, 44)}
            or any(not isclose(float(row["archived_" + key]), float(row["observed_" + key]), abs_tol=1e-12)
                   for row in audit for key in ("hits", "precision", "macro_recall"))):
        raise ValueError("원 Exact와 재구성한 Exact의 시드별 대조 기록을 확인하세요.")
    return ("재현 자료·팀원 기여·참고문헌", [
        ("h","실험 자료"),
        ("p",f"제출 코드의 data 폴더에서 검색 일치율, 인기순의 검증·테스트 결과, 응답 시간을 확인할 수 있다. 원 실험과 재구성한 Exact 결과는 카테고리·시드 {len(audit)}개 조합 모두에서 적중 수, Precision@10, 사용자 평균 Recall@10이 일치했다(baseline_reconciliation.csv)."),
        ("p","연결 수 구간별 관찰과 연결 차단·방문 추적 집계는 data/link_study에 있다. 제출코드 폴더에서 build_reports.py를 실행하면 이 집계로 두 PDF를 만든다. 원 그래프에서 후속 실험을 실행하는 명령은 실험/README.md에 있다."),
        ("h","팀원별 기여와 AI 도구 사용"),
        ("table",[["학번","영문 성명","기여 내용"],["2026-27684","",""],["2026-33438","",""],["2025-26640","",""]]),
        ("note","한 행은 팀원 한 명이며, 학번 오른쪽에 영문 성명과 기여 내용을 기입한다."),
        ("note","OpenAI Codex는 실험 집계 코드 작성, 보존된 추천 목록과 지표 대조, 상품군별 회수율·지연시간 분석, 원고 작성 및 조판을 지원했다."),
        ("h","데이터와 방법 문헌"),
        ("link",("McAuley Lab. Amazon Reviews 2023, 공식 데이터 및 분할 설명.","https://amazon-reviews-2023.github.io/")),
        ("link",("Rendle 외. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.","https://proceedings.mlr.press/r7/rendle09a.html")),
        ("link",("Malkov & Yashunin. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.","https://arxiv.org/abs/1603.09320")),
        ("link",("Liu 외. Optimizing Graph-based Approximate Nearest Neighbor Search: Stronger and Smarter. IEEE MDM, 2022, 179–184.",LIU_MDM_DOI)),
    ])
