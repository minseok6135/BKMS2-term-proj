"""Render the standalone Korean A4 research summary from the integrated report's data."""
from pathlib import Path
from tempfile import TemporaryDirectory

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from .data import SUMMARY_FILENAME as FILENAME, link_findings, read_csv
from .fonts import register_fonts
from .link_study import DOI as LINK_STUDY_DOI
from .recovery_chart import RecoveryChart
from .synthesis import rates

W, H = A4
M = 39
RIGHT = W-M
INK, TEAL, TEXT, SECOND = "#182E37","#00675B","#253F47","#48616A"
LINE, PALE, WHITE = "#CFDBDC","#EBF4F0","#FFFFFF"


def content():
    data = sorted(rates(), key=lambda row:row["catalog"])
    m = [row["times"] for row in data]
    cases = read_csv("hnsw_only_cases.csv")
    assert len(m)==4 and all(r["efSearch"]=="160" for r in m)
    links = link_findings()
    graph = [r for r in read_csv("hnsw_indegree.csv") if r["category"]=="Health_and_Household"]
    def incoming(group):
        rows = [r for r in graph if r["reviewers"]==group]
        catalog = sum(float(r["group_catalog_mean_in"]) for r in rows)/len(rows)
        slots = sum(int(r["all_incoming_sum"]) for r in rows)/sum(int(r["all_slots"]) for r in rows)
        return catalog,slots
    rare_catalog,rare_slots=incoming("1-5")
    other_catalog,other_slots=incoming("6+")
    audit = read_csv("diagnostics.csv")
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in audit) / sum(int(r["shared_misses"]) for r in audit)
    balanced = [r for r in read_csv("balanced_latency.csv") if r["seed"]==r["timed_pass"]=="all"]
    for category in {r["category"] for r in balanced}:
        vals = sorted((int(r["arm"]),float(r["p95_ms"])) for r in balanced if r["category"]==category and r["arm"].isdigit())
        assert len(vals)==7 and all(b[1]>a[1] for a,b in zip(vals,vals[1:]))
    timed = [(float(r["hnsw_p95_ms"]),float(r["exact_p95_ms"]),float(r["popularity_p95_ms"])) for r in m]
    rare_share = [r["catalog"] for r in data]
    exact_share = [r["weight"] for r in data]
    category = {row["name"]:row for row in data}
    available = read_csv("category_availability.csv")
    exact_hits = sum(int(r["both_three_seed_total"])+int(r["exact_only_three_seed_total"]) for r in available)
    both_hits = sum(int(r["both_three_seed_total"]) for r in available)
    extra_ranks = "·".join(str(v) for v in sorted(int(r["exact_filtered_rank"]) for r in cases))
    hit_count = f"{exact_hits}건을 모두" if both_hits==exact_hits else f"{exact_hits}건 중 {both_hits}건을"
    missed_targets = (f"대조 조건에서만 회수된 {links['lost']:,}자리는 모두" if links["lost"]==links["unvisited_losses"]
                      else f"대조 조건에서만 회수된 {links['lost']:,}자리 중 {links['unvisited_losses']:,}자리는")
    pop = {r["category"]:r for r in read_csv("popularity.csv")}
    recall_rows = []
    for label, field in (("Exact · 테스트", "exact_macro_recall_at10"),
                         ("HNSW · 테스트", "hnsw_macro_recall_at10"),
                         ("인기순 · 테스트", "popularity_macro_recall_at10")):
        recall_rows.append([label, *[f"{float(r[field]):.4%}" for r in m]])
    recall_rows.append(["인기순 · 검증", *[f"{float(pop[r['category']]['validation_macro_recall']):.4%}" for r in m]])
    return {
        "title": "희소 상품이 많으면 검색과 추천 성능은 어떻게 달라질까?",
        "setup": "네 카테고리에서 학습 시드 3개로 비교했다. 학습 리뷰어가 1~5명이면 희소 상품이다. 이미 본 상품을 제외하고 "
                 "Exact는 모든 상품의 BPR 점수를 비교하며 HNSW는 같은 점수로 그래프를 탐색한다.",
        "overall": f"희소 상품은 카탈로그의 {min(rare_share):.2%}~{max(rare_share):.2%}였지만 Exact 추천 자리의 "
                   f"{min(exact_share):.2%}~{max(exact_share):.2%}였다. 희소 비율이 더 높은 Arts의 전체 목록 일치율"
                   f"({category['Arts']['overlap']:.2%})은 Patio({category['Patio']['overlap']:.2%})보다 높았다.",
        "chart": RecoveryChart(data),
        "chart_title": "같은 카테고리에서 어느 상품을 더 잘 되찾았나?",
        "chart_note": "회수율은 해당 상품군의 Exact 추천 자리 중 HNSW 상위 10개에도 든 비율이다. 네 카테고리 모두 희소 상품의 회수율이 낮았다.",
        "graph": f"Health에서 한 상품을 가리키는 0층 연결은 카탈로그 상품당 희소 {rare_catalog:.1f}개, "
                 f"비희소 {other_catalog:.1f}개였다. Exact 추천 자리당 평균은 희소 {rare_slots:,.1f}개, "
                 f"비희소 {other_slots:,.1f}개로 순서가 뒤집혔다. 네 카테고리에서 두 집단이 함께 관측된 시드·순위·연결 구간을 "
                 f"비교하면, 연결 수 분포를 맞춘 뒤 "
                 f"회수율 격차는 {links['obs_before_pp']:.2f}%p에서 {links['obs_after_pp']:.2f}%p로 줄었다.",
        "mechanism_title": "표적 상품으로 들어가는 연결을 제거하면?",
        "mechanism": f"Exact 추천 {links['sampled_slots']:,}자리를 표본으로 삼았다. 표적을 가리키는 0층 연결을 일부 제거하자, 같은 출발점에서 "
                     f"비슷한 다른 이웃 연결을 같은 수만큼 제거했을 때보다 회수율이 희소 상품에서 "
                     f"{links['rare_loss_pp']:.2f}%p, 비희소 상품에서 {links['nonrare_loss_pp']:.2f}%p 낮아졌다.",
        "visits": f"두 감소폭의 차이는 {links['contrast_pp']:.2f}%p"
                  f"(95% 구간 {links['contrast_low_pp']:.2f}~{links['contrast_high_pp']:.2f}%p)였다. "
                  f"{missed_targets} 표적 연결 제거 후 탐색 과정에서 표적 상품의 점수가 한 번도 계산되지 않았다.",
        "literature": "Liu 등(2022)은 자신을 가리키는 이웃이 적은 점은 그래프 탐색에서 도달하기 어렵다고 보고했다. 이번 실험은 같은 그래프에서 표적 연결을 제거해 상품의 방문과 회수가 어떻게 달라지는지 확인했다.",
        "prediction_title": "사용자가 나중에 리뷰한 상품을 얼마나 맞혔나?",
        "recall_header": ["방법 · 표본", *[row["name"] for row in data]],
        "recall_table": recall_rows,
        "recall_note": "Recall@10은 사용자별 미래 리뷰 상품 중 추천 10개에 든 비율의 평균이다. 열은 카탈로그 희소 비율이 낮은 순이다.",
        "prediction": "테스트(각 8,000명)에서는 인기순이 네 곳 모두 가장 높았고, 희소 비율이 높을수록 그 정확도가 낮아졌다. "
                      "별도 검증(각 2,000명)에서는 Toys 이후 다시 높아졌다.",
        "targets": f"원 실험에서 HNSW는 Exact 적중 {hit_count} 찾고 Exact {extra_ranks}위였던 정답도 맞혔다. "
                   f"공동 누락한 검색 가능 정답의 {far:.2%}는 Exact 100위 밖이었다.",
        "time_title": "추천 10개를 반환하는 데 얼마나 걸렸나?",
        "time": f"전체 테스트 사용자의 질의 시간 95백분위(p95)는 인기순 {min(x[2] for x in timed):.3f}~{max(x[2] for x in timed):.3f}ms, "
                f"HNSW(폭 160) {min(x[0] for x in timed):.2f}~{max(x[0] for x in timed):.2f}ms, "
                f"Exact {min(x[1] for x in timed):.2f}~{max(x[1] for x in timed):.2f}ms였다. "
                "별도 표본(각 288명)에서는 일곱 폭(10~480)을 넓힐 때마다 네 곳 모두 HNSW p95가 늘었다.",
        "footer": "자료   Amazon Reviews 2023 · GSDS 실측",
        "source": "관련 연구   그래프 탐색의 연결성과 도달성 · Jun Liu 등 (IEEE MDM 2022)",
    }


def build(output_dir):
    v = content()
    chart = v["chart"]
    fixed = ["BKMS2  /  AMAZON REVIEWS 2023","연구 결과 요약","efSearch = 160"]
    glyphs = " ".join([chart.glyphs(), *fixed, *(str(value) for key,value in v.items() if key != "chart")])
    with TemporaryDirectory(dir=output_dir, prefix=".bkms-summary-") as tmp:
        temp = Path(tmp)
        register_fonts(glyphs)
        pdf=temp/"summary.pdf"
        c=Canvas(str(pdf),pagesize=A4,pageCompression=1,invariant=1,initialFontName="Body")
        c.setTitle("BKMS2 한 장 요약 | 상품 희소성과 HNSW·인기순 추천")
        c.setSubject("Amazon Reviews 2023 · 희소 상품 검색, 미래 리뷰 예측과 인기순 성능")
        c.setAuthor("BKMS2")
        def text(x,y,s,sz=10.5,face="Body",color=TEXT,align="left"):
            w=stringWidth(s,face,sz)
            x0={"left":x,"center":x-w/2,"right":x-w}[align]
            if not (M-1<=x0 and x0+w<=RIGHT+1 and 20<=y<=H-20):
                raise ValueError(f"Text outside report: {s}")
            c.setFillColor(HexColor(color));c.setFont(face,sz);c.drawString(x0,H-y,s)
        def rule(y,color=LINE):
            c.setStrokeColor(HexColor(color));c.setLineWidth(.6);c.line(M,H-y,RIGHT,H-y)
        def band(top,bottom,color):
            c.setFillColor(HexColor(color));c.rect(M,H-bottom,RIGHT-M,bottom-top,stroke=0,fill=1)
        def paragraph(y,s,size=10.7,lead=16,face="Body",color=TEXT):
            line=""
            for word in s.split():
                joined=f"{line} {word}".strip()
                if line and stringWidth(joined,face,size)>RIGHT-M:
                    text(M,y,line,size,face,color);y+=lead;line=word
                else:
                    line=joined
            text(M,y,line,size,face,color)
            return y+lead
        text(M,36,fixed[0],9,"BodyBold",TEAL)
        text(RIGHT,36,fixed[1],9,"Body",SECOND,"right")
        rule(46,TEAL)
        text(M,80,v["title"],20.7,"BodyBold",INK)
        y=paragraph(102,v["setup"],10.6,15)+2
        y=paragraph(y,v["overall"],10.6,14.8,"BodyBold",INK)+8
        text(M,y,v["chart_title"],14,"BodyBold",TEAL)
        text(RIGHT,y,fixed[2],10,"BodyBold",TEAL,"right")
        y+=11
        plot = chart.flowable(RIGHT-M,1,compact=True)
        y+=plot.height
        plot.drawOn(c,M,H-y)
        y=paragraph(y+10,v["chart_note"],9.7,13.5,"Body",SECOND)+2
        y=paragraph(y,v["graph"],10.6,15)+9
        text(M,y,v["mechanism_title"],13,"BodyBold",TEAL)
        y=paragraph(y+18,v["mechanism"],10.6,15)+2
        y=paragraph(y,v["visits"],10.6,15)+1
        y=paragraph(y,v["literature"],9.7,13.5,"Body",SECOND)+8

        text(M,y,v["prediction_title"],14,"BodyBold",TEAL)
        y=paragraph(y+17,v["recall_note"],9.6,13.2,"Body",SECOND)+1
        label_width = 112
        value_width = (RIGHT-M-label_width)/4
        edges = [M] + [M+label_width+i*value_width for i in range(5)]
        band(y-5,y+13,PALE)
        for j,field in enumerate(v["recall_header"]):
            text(edges[0]+7 if j==0 else (edges[j]+edges[j+1])/2, y+8,field,9.7,
                 "BodyBold",TEAL,"left" if j==0 else "center")
        y+=15
        for row in v["recall_table"]:
            for j,field in enumerate(row):
                text(edges[0]+7 if j==0 else (edges[j]+edges[j+1])/2, y+10,field,10.1,
                     "BodyBold" if j==0 else "Body",INK,"left" if j==0 else "center")
            y+=17
            rule(y-3)
        y+=9
        y=paragraph(y,v["prediction"],10.6,15)+2
        y=paragraph(y,v["targets"],10.6,15)+9

        text(M,y,v["time_title"],14,"BodyBold",TEAL)
        y=paragraph(y+18,v["time"],10.6,15)
        assert y < 795, f"Body ends at {y}"
        rule(798)
        text(M,816,v["footer"],8.2,"Body",SECOND)
        text(RIGHT,816,v["source"],8.2,"Body",TEAL,"right")
        source_width=stringWidth(v["source"],"Body",8.2)
        c.linkURL(LINK_STUDY_DOI,
                  (RIGHT-source_width,H-819,RIGHT,H-807),relative=0,thickness=0)
        c.showPage();c.save()
        destination = output_dir / FILENAME
        pdf.replace(destination)
    return destination
