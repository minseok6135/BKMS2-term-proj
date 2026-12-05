"""Render the standalone Korean A4 research summary from the integrated report's data."""
from pathlib import Path
from tempfile import TemporaryDirectory

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from .data import SUMMARY_FILENAME as FILENAME, read_csv
from .fonts import register_fonts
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
    checks = read_csv("reviewer_degree_thresholds.csv")
    assert len(m)==4 and all(r["efSearch"]=="160" for r in m)
    assert sorted({int(r["cutoff"]) for r in checks}) == [1,3,5,10] and all(float(r["lower_minus_higher"])<0 for r in checks)
    assert sorted((int(r["exact_filtered_rank"]),int(r["legacy_ef160_hnsw_slot"])) for r in cases)==[(11,10),(11,10),(12,10)]
    assert all(r["tied_at_exact_cutoff"]=="False" for r in cases)
    arts = next(r for r in checks if r["category"]=="Arts_Crafts_and_Sewing" and r["seed"]=="pooled" and r["cutoff"]=="5")
    gap,lo,hi = [-100*float(arts[k]) for k in ("lower_minus_higher","ci95_high","ci95_low")]
    graph = read_csv("hnsw_indegree.csv")
    def incoming(group):
        rows = [r for r in graph if r["reviewers"]==group]
        return sum(int(r["all_incoming_sum"]) for r in rows) / sum(int(r["all_slots"]) for r in rows)
    audit = read_csv("diagnostics.csv")
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in audit) / sum(int(r["shared_misses"]) for r in audit)
    balanced = [r for r in read_csv("balanced_latency.csv") if r["seed"]==r["timed_pass"]=="all"]
    for category in {r["category"] for r in balanced}:
        vals = sorted((int(r["arm"]),float(r["p95_ms"])) for r in balanced if r["category"]==category and r["arm"].isdigit())
        assert len(vals)==7 and all(b[1]>a[1] for a,b in zip(vals,vals[1:]))
    timed = [(float(r["hnsw_p95_ms"]),float(r["exact_p95_ms"]),float(r["popularity_p95_ms"])) for r in m]
    shares = ", ".join(f"{row['name']} {row['catalog']:.2%}" for row in data)
    overlap = " → ".join(f"{row['overlap']:.2%}" for row in data)
    health = next(row for row in data if row["name"]=="Health")
    pop = {r["category"]:r for r in read_csv("popularity.csv")}
    recall_rows = []
    for label, field in (("Exact · 테스트", "exact_macro_recall_at10"),
                         ("HNSW · 테스트", "hnsw_macro_recall_at10"),
                         ("인기순 · 테스트", "popularity_macro_recall_at10")):
        recall_rows.append([label, *[f"{float(r[field]):.4%}" for r in m]])
    recall_rows.append(["인기순 · 검증", *[f"{float(pop[r['category']]['validation_macro_recall']):.4%}" for r in m]])
    return {
        "title": "희소 상품이 많으면 검색과 추천 성능은 어떻게 달라질까?",
        "setup": "학습 리뷰어가 1~5명인 상품을 희소 상품으로 정의했다. 이미 리뷰한 상품을 빼고 Exact는 모든 후보의 BPR 점수를 비교한다. "
                 "HNSW는 같은 점수로 그래프를 탐색하고, 인기순은 리뷰어가 많은 상품부터 추천한다.",
        "overall": f"학습 카탈로그의 희소 상품 비율은 {shares} 순이다. Exact 상위 10개 중 HNSW에도 든 비율은 "
                   f"같은 순서로 {overlap}였다. 희소 상품 비율이 가장 높은 Arts에서 일치율은 다시 높아졌다.",
        "chart": RecoveryChart(data),
        "chart_title": "같은 카테고리에서 어느 상품을 더 잘 되찾았나?",
        "chart_note": f"각 행은 한 카테고리다. 오른쪽일수록 해당 상품군의 Exact 추천 중 HNSW도 찾은 비율이 높다. "
                      f"Health에서는 희소 상품 {health['rare']:.2%}(원), 리뷰어 6명 이상 상품 {health['other']:.2%}(마름모)를 되찾았다.",
        "within": f"네 곳 모두 6명 이상 상품의 회수율이 높았다. 격차가 가장 작은 Arts도 {gap:.2f}%p였다"
                  f"(사용자 단위 95% 신뢰구간 {lo:.2f}~{hi:.2f}%p). 희소 기준을 1·3·5·10명 이하로 바꿔도 방향은 같았다.",
        "graph": f"Arts에서 희소 상품은 Exact 추천 자리의 17.04%였다. 네 곳의 추천 자리를 합치면 그래프 기본층에서 각 상품을 가리키는 "
                 f"연결은 희소 상품 평균 {incoming('1-5'):,.0f}개, 6명 이상 상품 {incoming('6+'):,.0f}개였다. 실제 탐색 경로는 기록하지 않아 인과관계는 알 수 없다.",
        "prediction_title": "사용자가 나중에 리뷰한 상품을 얼마나 맞혔나?",
        "recall_header": ["방법 · 표본", *[row["name"] for row in data]],
        "recall_table": recall_rows,
        "recall_note": f"행은 방법·표본, 열은 카테고리다. 예를 들어 Health 인기순 테스트의 {float(health['times']['popularity_macro_recall_at10']):.4%}는 "
                       "사용자별 미래 리뷰 상품 중 추천 10개에 든 비율을 평균한 값이다(Recall@10).",
        "prediction": "테스트(카테고리당 8,000명)에서는 인기순이 네 곳 모두 가장 높았고, 희소 상품 비율이 높아질수록 "
                      "인기순 Recall@10이 낮아졌다. 별도 검증 사용자(각 2,000명)에서는 Toys 이후 다시 올랐다.",
        "targets": f"네 카테고리·세 시드에서 HNSW는 Exact 적중 36건을 모두 찾고, Exact에서 11·11·12위였던 세 정답도 "
                   f"10위에 올렸다. 두 방법이 함께 놓친 검색 가능 정답의 {far*100:.2f}%는 Exact에서도 100위 밖이었다.",
        "time_title": "추천 10개를 반환하는 데 얼마나 걸렸나?",
        "time": f"전체 테스트 사용자의 질의 시간 95백분위(p95)는 인기순 {min(x[2] for x in timed):.3f}~{max(x[2] for x in timed):.3f}ms, "
                f"HNSW(탐색 폭 160) {min(x[0] for x in timed):.2f}~{max(x[0] for x in timed):.2f}ms, "
                f"Exact {min(x[1] for x in timed):.2f}~{max(x[1] for x in timed):.2f}ms였다. "
                "카테고리별 288명의 별도 표본에서 일곱 탐색 폭(10~480)을 비교했다. 네 곳 모두 폭을 넓힐 때마다 HNSW의 p95가 늘었다.",
        "footer": "자료   Amazon Reviews 2023 · 카테고리별 추천 집계 및 GSDS 검색 시간 측정",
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
        y=paragraph(105,v["setup"],10.7,15.5)+3
        y=paragraph(y,v["overall"],11,16.4,"BodyBold",INK)+10
        text(M,y,v["chart_title"],14,"BodyBold",TEAL)
        text(RIGHT,y,fixed[2],10,"BodyBold",TEAL,"right")
        y+=11
        plot = chart.flowable(RIGHT-M,1,compact=True)
        y+=plot.height
        plot.drawOn(c,M,H-y)
        y=paragraph(y+13,v["chart_note"],9.8,14,"Body",SECOND)+4
        y=paragraph(y,v["within"],10.8,16)+3
        y=paragraph(y,v["graph"],10.8,16)+11

        text(M,y,v["prediction_title"],14,"BodyBold",TEAL)
        y=paragraph(y+21,v["recall_note"],10.5,15.5)+1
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
        y+=11
        y=paragraph(y,v["prediction"],10.8,16)+3
        y=paragraph(y,v["targets"],10.8,16)+11

        text(M,y,v["time_title"],14,"BodyBold",TEAL)
        y=paragraph(y+21,v["time"],10.8,16)
        assert y < 790, f"Body ends at {y}"
        rule(798)
        text(M,816,v["footer"],8.2,"Body",SECOND)
        c.showPage();c.save()
        destination = output_dir / FILENAME
        pdf.replace(destination)
    return destination
