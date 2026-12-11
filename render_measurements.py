"""Build a PDF of fresh measurements from an explicitly selected CSV directory."""
import argparse
import csv
from html import escape
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from report.data import LABELS
from report.fonts import register_fonts

WIDTH = A4[0] - 96
GREEN, INK, LINE = (colors.HexColor(s) for s in ("#086B5E", "#203540", "#CEDDD8"))


def write_report(data_dir, output):
    def rows(name):
        with (data_dir / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def index(records, *keys):
        result = {tuple(r[k] for k in keys): r for r in records}
        if len(result) != len(records):
            raise ValueError(f"Duplicate aggregate row: {keys}")
        return result

    def per_category(name):
        selected = index(rows(name), "category")
        return {c: selected[c,] for c in LABELS}

    def percent(value, places=2):
        return f"{float(value):.{places}%}"

    def num(value, places=2):
        return f"{float(value):,.{places}f}"

    def whole(value):
        return f"{int(value):,}"

    register_fonts("Rerun results")
    body = []
    def paragraph(value, *, size=10.6, bold=False, color=INK):
        return Paragraph(escape(str(value)), ParagraphStyle(
            "body", fontName="BodyBold" if bold else "Body", fontSize=size, leading=size*1.5,
            textColor=color))

    def text(value):
        body.extend((paragraph(value), Spacer(1, 10)))

    def title(value):
        body.extend((paragraph(value, size=20, bold=True), Spacer(1, 13)))

    def head(value):
        body.extend((Spacer(1, 4), paragraph(value, size=13.5, bold=True, color=GREEN), Spacer(1, 5)))

    def table(header, data, weights=None):
        weights = weights or [1]*len(header)
        values = [[paragraph(x, size=9, bold=True, color=GREEN) for x in header], *data]
        t = Table(values, [WIDTH*w/sum(weights) for w in weights], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("FONTNAME",(0,1),(-1,-1),"Body"), ("FONTSIZE",(0,1),(-1,-1),9.8),
            ("TEXTCOLOR",(0,1),(-1,-1),INK), ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAF3EF")),
            ("LINEABOVE",(0,0),(-1,0),1,GREEN), ("LINEBELOW",(0,0),(-1,-1),.4,LINE),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"), ("ALIGN",(1,1),(-1,-1),"RIGHT"),
            ("TOPPADDING",(0,0),(-1,-1),5), ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        body.extend((t, Spacer(1, 9)))

    meta = per_category("ef160_comparison")
    census = rows("selection_census")
    selected = {r["category"]: r for r in census}
    widths = ", ".join(sorted({r["efSearch"] for r in meta.values()}, key=int))
    title("Item Rarity and Recommendation Performance: Rerun Results")
    head("Category selection and evaluation setup")
    text(f"These are the four experiment categories from a screening census of {len(census)}. Screening held out the last two products; the main experiment used all products after chronological training as future targets. Rare products have 1–5 training reviewers.")
    table(["Category","Screening items","Screening rare share","Experiment rare share","Test users"],
          [[label, whole(selected[c]["train_items"]),percent(selected[c]["item_degree_le5_ratio"]),
            percent(meta[c]["rare_catalog_share"]),whole(meta[c]["test_users"])] for c,label in LABELS.items()])
    head("HNSW recovery of Exact recommendations")
    text(f"We count how many of the ten Exact BPR recommendations also appear in the HNSW top ten. Both methods filter previously reviewed products. The main search width (efSearch) is {widths}.")
    table(["Category","Rare Exact slots","Rare recovery","6+ recovery","Overall overlap"],
          [[label,*[percent(meta[c][k]) for k in ("rare_share_of_exact_top10","recovery_degree_1_to_5",
                   "recovery_degree_6_plus","filtered_top10_overlap")]] for c,label in LABELS.items()])
    head("Overall overlap by search width")
    sweep = index(rows("ef_unseen_summary"), "category", "efSearch")
    breadths = sorted({ef for _,ef in sweep},key=int)
    table(["efSearch",*LABELS.values()],[[ef,*[percent(sweep[c,ef]["overlap"]) for c in LABELS]] for ef in breadths])

    body.append(PageBreak())
    title("Graph Edges and HNSW Recovery")
    head("Recovery gap at similar incoming degree (percentage points)")
    text("The gap is recovery for items with 6+ reviewers minus recovery for items with 1–5. We use category, seed, Exact-rank, and incoming-degree strata with both groups. After adjustment, both groups have the same degree-bin weights.")
    obs = index([r for r in rows("link_study/observation/standardized") if r["min_slots_each_group"]=="1"],
                "category","method")
    table(["Category","Comparable slots","Unadjusted gap","Adjusted gap"],
          [[label,whole(int(after["rare_slots"])+int(after["nonrare_slots"])),
            num(obs[c,"rank_only_on_link_support"]["gap_pp"]),num(after["gap_pp"])]
           for c,label in [*LABELS.items(),("Equal_category_mean","Overall¹")]
           for after in [obs[c,"rank_and_links"]]])
    text("¹ The overall row pools recommendation slots and weights categories equally for the gap.")
    head("Masking target edges and masking control edges")
    groups = index(rows("link_study/intervention/group_summary"), "scope","group")
    contrast = index(rows("link_study/intervention/group_contrast"), "scope")
    table(["Category","Rare loss (pp)","6+ loss (pp)","Loss contrast (pp)","95% contrast CI (pp)"],
          [[label,num(groups[c,"1-5"]["control_minus_treatment_pp"]),num(groups[c,"6+"]["control_minus_treatment_pp"]),
            num(contrast[c,]["rare_minus_common_loss_pp"]),
            f"{num(contrast[c,]['ci_low_pp'])} ~ {num(contrast[c,]['ci_high_pp'])}"]
           for c,label in [*LABELS.items(),("All","Overall")]])
    transitions = [r for r in rows("link_study/intervention/transitions") if r["scope"]=="All"]
    def count(field):
        return sum(int(r[field]) for r in transitions)
    text(f"Both conditions mask the same number of edges from the same source items. Of {count('slots'):,} sampled slots, {count('control_only_hits'):,} targets were recovered only in the control condition. Of those, {count('control_only_hits_not_visited_after_target_mask'):,} were never scored after masking target edges.")

    body.append(PageBreak())
    title("Future-Review Prediction and User History")
    head("Mean user Recall@10")
    text("Divide each user’s future-review hits by all future-reviewed items and average those fractions. Targets outside the training catalog remain in the denominator.")
    pop = per_category("popularity")
    qualities = index(rows("category_quality"), "category","method")
    table(["Category","Exact test","HNSW test","Popularity test","Popularity validation"],
          [[label,percent(qualities[c,"exact"]["recall_10_all"],4),percent(qualities[c,"hnsw_ef160"]["recall_10_all"],4),
            percent(pop[c]["test_macro_recall"],4),percent(pop[c]["validation_macro_recall"],4)] for c,label in LABELS.items()])
    head("Hits from the two methods among reachable future targets")
    available = per_category("category_availability")
    table(["Category","Both hit","Exact only","HNSW only","Both miss"],
          [[label,*[whole(available[c][k]) for k in ("both_three_seed_total","exact_only_three_seed_total",
                   "hnsw_only_three_seed_total","both_miss_three_seed_total")]] for c,label in LABELS.items()])
    cases = rows("hnsw_only_cases")
    misses = rows("diagnostics")
    missed = sum(int(r["shared_misses"]) for r in misses)
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in misses)
    text(f"Hits are summed across three seeds. We inspected {len(cases):,} HNSW-only hits. Of {missed:,} reachable targets both methods missed, {far:,} ranked below the top 100 by BPR score.")
    head("History length and ranks for the same users")
    history = per_category("history_arms")
    effects = index([r for r in rows("history_effects") if r["split"]=="test" and r["metric"]=="rank_score"],"category")
    pilot = per_category("pilot_exact")
    table(["Category","Users","First-five score","Full-history score","95% difference CI","Pilot Exact Recall@10"],
          [[label,whole(history[c]["users"]),num(history[c]["first5_rank_score"]),num(history[c]["full_rank_score"]),
            f"{num(effects[c,]['ci95_low'],3)} ~ {num(effects[c,]['ci95_high'],3)}",percent(pilot[c]["recall"],4)]
           for c,label in LABELS.items()], [1,.75,1,1,1.4,1.15])
    text("A reachable future target at rank one scores 100 and the target at the last rank scores zero. The final column reports a separate pilot trained on the first five items of evaluation users with at least seven distinct items.")

    body.append(PageBreak())
    title("Search Latency and Exact Reproduction Check")
    head("Latency by method (ms)")
    text("Latency measures returning ten unseen items to one user. p50 is the median, and p95 is the time by which 95% of queries finish.")
    table(["Category","Exact p50","Exact p95","HNSW p50","HNSW p95","Popularity p50","Popularity p95"],
          [[label,*[num(meta[c][f"{method}_{q}_ms"],3) for method in ("exact","hnsw","popularity") for q in ("p50","p95")]]
           for c,label in LABELS.items()])
    head("HNSW p95 with balanced execution order (ms)")
    balanced = index([r for r in rows("balanced_latency") if r["seed"]==r["timed_pass"]=="all"],"category","arm")
    panel_breadths = sorted({arm for _,arm in balanced if arm.isdigit()},key=int)
    table(["efSearch",*LABELS.values()],[[ef,*[num(balanced[c,ef]["p95_ms"],3) for c in LABELS]] for ef in panel_breadths])
    text("All widths within a category use the same users. The table reports p95 pooled over training seeds and repeats.")
    head("Comparing reproduced and original Exact measurements")
    reference = rows("baseline_reconciliation")
    matches = sum(all(isclose(float(r["observed_"+k]),float(r["archived_"+k]),abs_tol=1e-12,rel_tol=0)
                      for k in ("hits","precision","macro_recall")) for r in reference)
    text(f"Of {len(reference)} category–seed combinations, {matches} matched the archived Exact hits, Precision@10, and mean user Recall@10. Latencies reflect the hardware and load of this run.")

    def footer(canvas, document):
        canvas.setStrokeColor(LINE)
        canvas.line(45,40,A4[0]-45,40)
        canvas.setFont("Body",8.5)
        canvas.setFillColor(INK)
        canvas.drawString(45,26,"BKMS2 | Measurements from the raw-data rerun")
        canvas.drawRightString(A4[0]-45,26,str(document.page))

    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        pdf = Path(scratch)/"report.pdf"
        doc = SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=38,
                                bottomMargin=49,title="BKMS2 Raw-Data Rerun Results",author="BKMS2",invariant=1)
        doc.build(body,onFirstPage=footer,onLaterPages=footer)
        pdf.replace(output)
    print(f"{output} ({doc.page} pages, {output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    write_report(args.data_dir.resolve(),args.output.resolve())
