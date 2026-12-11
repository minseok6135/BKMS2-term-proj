"""Render the standalone A4 research summary from the integrated report's data."""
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
    hit_count = f"all {exact_hits}" if both_hits==exact_hits else f"{both_hits} of {exact_hits}"
    missed_targets = (f"all {links['lost']:,} control-only slots" if links["lost"]==links["unvisited_losses"]
                      else f"{links['unvisited_losses']:,} of {links['lost']:,} control-only slots")
    pop = {r["category"]:r for r in read_csv("popularity.csv")}
    recall_rows = []
    for label, field in (("Exact · test", "exact_macro_recall_at10"),
                         ("HNSW · test", "hnsw_macro_recall_at10"),
                         ("Popularity · test", "popularity_macro_recall_at10")):
        recall_rows.append([label, *[f"{float(r[field]):.4%}" for r in m]])
    recall_rows.append(["Popularity · validation", *[f"{float(pop[r['category']]['validation_macro_recall']):.4%}" for r in m]])
    return {
        "title": "Item Rarity and Recommendation Performance",
        "setup": "Four categories and three training seeds. Rare items have 1–5 training reviewers. Exact scores all unseen candidates; "
                 "HNSW searches a graph using the same BPR score.",
        "overall": f"Rare items occupied {min(rare_share):.2%}–{max(rare_share):.2%} of catalogs and "
                   f"{min(exact_share):.2%}–{max(exact_share):.2%} of Exact slots. Arts was more rare than Patio but had higher overlap "
                   f"({category['Arts']['overlap']:.2%} vs. {category['Patio']['overlap']:.2%}).",
        "chart": RecoveryChart(data),
        "chart_title": "Which items did HNSW recover?",
        "chart_note": "Recovery is the share of Exact slots within each group found by HNSW. Rare items had lower recovery in all four categories.",
        "graph": f"In Health, level-0 incoming degree per catalog item was {rare_catalog:.1f} for rare and {other_catalog:.1f} for common items. "
                 f"Per Exact slot the pattern reversed ({rare_slots:,.1f} vs. {other_slots:,.1f}). "
                 f"Across common-support seed, rank, and degree bins in four categories, "
                 f"matching degree distributions narrowed the gap "
                 f"from {links['obs_before_pp']:.2f} to {links['obs_after_pp']:.2f} points.",
        "mechanism_title": "What if we mask incoming target edges?",
        "mechanism": f"We sampled {links['sampled_slots']:,} Exact slots. Masking level-0 target edges instead of as many similar edges "
                     f"from the same source items reduced recovery by "
                     f"{links['rare_loss_pp']:.2f} points for rare and {links['nonrare_loss_pp']:.2f} for common items.",
        "visits": f"The loss contrast was {links['contrast_pp']:.2f} points "
                  f"(95% interval {links['contrast_low_pp']:.2f}–{links['contrast_high_pp']:.2f}). "
                  f"HNSW never scored the target in {missed_targets} after the target edges were masked.",
        "literature": "Liu et al. (2022) observed that fewer incoming neighbors can make points hard to reach. We masked target edges on the same graph to examine visits and recovery.",
        "prediction_title": "Did recommendations match future reviews?",
        "recall_header": ["Method · cohort", *[row["name"] for row in data]],
        "recall_table": recall_rows,
        "recall_note": "Recall@10 averages the share of future-reviewed items in each user’s ten recommendations. Columns are ordered by catalog rare share.",
        "prediction": "Popularity had the highest test recall (8,000 users per category), which fell as rarity rose. "
                      "Validation recall (2,000 per category) rose after Toys.",
        "targets": f"HNSW recovered {hit_count} Exact hits and added targets at Exact ranks {extra_ranks}. "
                   f"Of shared misses reachable in the catalog, {far:.2%} were outside the Exact top 100.",
        "time_title": "How long did it take to return ten items?",
        "time": f"Full-test p95 latency was {min(x[2] for x in timed):.3f}–{max(x[2] for x in timed):.3f} ms for popularity, "
                f"{min(x[0] for x in timed):.2f}–{max(x[0] for x in timed):.2f} ms for HNSW at width 160, and "
                f"{min(x[1] for x in timed):.2f}–{max(x[1] for x in timed):.2f} ms for Exact. "
                "On a second panel (288 users per category), HNSW p95 rose at each width increase (10–480).",
        "footer": "Data: Amazon Reviews 2023 · GSDS measurements",
        "source": "Related work: graph connectivity and reachability · Liu et al. (IEEE MDM 2022)",
    }


def build(output_dir):
    v = content()
    chart = v["chart"]
    fixed = ["BKMS2  /  AMAZON REVIEWS 2023", "RESULTS SUMMARY", "efSearch = 160"]
    glyphs = " ".join([chart.glyphs(), *fixed, *(str(value) for key,value in v.items() if key != "chart")])
    with TemporaryDirectory(dir=output_dir, prefix=".bkms-summary-") as tmp:
        temp = Path(tmp)
        register_fonts(glyphs)
        pdf=temp/"summary.pdf"
        c=Canvas(str(pdf),pagesize=A4,pageCompression=1,invariant=1,initialFontName="Body")
        c.setTitle("BKMS2 One-Page Summary | Item Rarity and Recommendation Performance")
        c.setSubject("Amazon Reviews 2023: rare-item recovery, future reviews, and popularity")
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
