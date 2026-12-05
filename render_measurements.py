"""명시한 재실행 CSV 폴더에서 측정 결과 PDF를 만든다."""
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
            raise ValueError(f"중복 집계 행: {keys}")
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

    register_fonts("재실행 결과")
    body = []
    def paragraph(value, *, size=10.6, bold=False, color=INK):
        return Paragraph(escape(str(value)), ParagraphStyle(
            "body", fontName="BodyBold" if bold else "Body", fontSize=size, leading=size*1.5,
            textColor=color, wordWrap="CJK"))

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
    title("상품 희소성과 추천 성능 · 재실행 결과")
    head("카테고리 선정과 평가 조건")
    text(f"선정용 센서스 {len(census)}개 카테고리 중 본 실험에 사용한 네 곳이다. 선정용 분할에서는 마지막 두 상품을 보류했고, 본 실험에서는 시간순 학습 이력 이후의 모든 상품을 미래 정답으로 삼았다. 희소 상품의 기준은 학습 리뷰어 1~5명이다.")
    table(["카테고리","선정 시 상품 수","선정 시 희소 비율","본 실험 희소 비율","테스트 사용자"],
          [[label, whole(selected[c]["train_items"]),percent(selected[c]["item_degree_le5_ratio"]),
            percent(meta[c]["rare_catalog_share"]),whole(meta[c]["test_users"])] for c,label in LABELS.items()])
    head("HNSW가 Exact 추천을 다시 찾은 비율")
    text(f"같은 BPR 모델에서 Exact가 고른 10개 중 HNSW 상위 10개에도 든 상품을 센다. 과거에 본 상품을 제외한다. 주 비교의 탐색 폭(efSearch)은 {widths}이다.")
    table(["카테고리","Exact 10개 중 희소 비중","희소 상품 회수율","6명 이상 상품 회수율","전체 일치율"],
          [[label,*[percent(meta[c][k]) for k in ("rare_share_of_exact_top10","recovery_degree_1_to_5",
                   "recovery_degree_6_plus","filtered_top10_overlap")]] for c,label in LABELS.items()])
    head("탐색 폭에 따른 전체 일치율")
    sweep = index(rows("ef_unseen_summary"), "category", "efSearch")
    breadths = sorted({ef for _,ef in sweep},key=int)
    table(["efSearch",*LABELS.values()],[[ef,*[percent(sweep[c,ef]["overlap"]) for c in LABELS]] for ef in breadths])

    body.append(PageBreak())
    title("그래프 연결과 HNSW 회수율")
    head("같은 연결 수 구간에서 비교한 회수율 격차 (%p)")
    text("각 행의 격차는 리뷰어 6명 이상 상품의 회수율에서 1~5명 상품의 회수율을 뺀 값이다. 두 군이 모두 관측된 카테고리·시드·Exact 순위·유입 연결 수 구간을 사용한다. 보정 후에는 두 군의 연결 수 구간 비중을 같게 맞춘다.")
    obs = index([r for r in rows("link_study/observation/standardized") if r["min_slots_each_group"]=="1"],
                "category","method")
    table(["카테고리","비교에 든 추천 자리","보정 전 격차","보정 후 격차"],
          [[label,whole(int(after["rare_slots"])+int(after["nonrare_slots"])),
            num(obs[c,"rank_only_on_link_support"]["gap_pp"]),num(after["gap_pp"])]
           for c,label in [*LABELS.items(),("Equal_category_mean","전체¹")]
           for after in [obs[c,"rank_and_links"]]])
    text("¹ 전체 행은 추천 자리 수를 합산하고, 회수율 격차에는 네 카테고리를 같은 비중으로 반영한다.")
    head("표적 연결 차단과 대조 연결 차단의 차이")
    groups = index(rows("link_study/intervention/group_summary"), "scope","group")
    contrast = index(rows("link_study/intervention/group_contrast"), "scope")
    table(["카테고리","희소 상품 감소 (%p)","6명 이상 감소 (%p)","두 감소폭의 차이 (%p)","차이의 95% 구간 (%p)"],
          [[label,num(groups[c,"1-5"]["control_minus_treatment_pp"]),num(groups[c,"6+"]["control_minus_treatment_pp"]),
            num(contrast[c,]["rare_minus_common_loss_pp"]),
            f"{num(contrast[c,]['ci_low_pp'])} ~ {num(contrast[c,]['ci_high_pp'])}"]
           for c,label in [*LABELS.items(),("All","전체")]])
    transitions = [r for r in rows("link_study/intervention/transitions") if r["scope"]=="All"]
    def count(field):
        return sum(int(r[field]) for r in transitions)
    text(f"표적 연결 차단과 대조 연결 차단은 같은 출발 상품에서 같은 수의 연결을 가린 조건이다. 표집한 {count('slots'):,}자리 중 대조 조건에서만 표적을 회수한 자리는 {count('control_only_hits'):,}개였다. 이 중 표적 연결 차단 뒤 점수가 한 번도 계산되지 않은 자리는 {count('control_only_hits_not_visited_after_target_mask'):,}개였다.")

    body.append(PageBreak())
    title("실제 미래 리뷰 예측과 사용자 이력")
    head("사용자 평균 Recall@10")
    text("추천에 포함된 미래 리뷰 상품 수를 해당 사용자의 전체 미래 리뷰 상품 수로 나눈 뒤 사용자별 비율을 평균한다. 학습 카탈로그 밖의 정답도 분모에 포함한다.")
    pop = per_category("popularity")
    qualities = index(rows("category_quality"), "category","method")
    table(["카테고리","Exact · 테스트","HNSW · 테스트","인기순 · 테스트","인기순 · 검증"],
          [[label,percent(qualities[c,"exact"]["recall_10_all"],4),percent(qualities[c,"hnsw_ef160"]["recall_10_all"],4),
            percent(pop[c]["test_macro_recall"],4),percent(pop[c]["validation_macro_recall"],4)] for c,label in LABELS.items()])
    head("검색 가능한 미래 정답 중 두 방법이 맞힌 건수")
    available = per_category("category_availability")
    table(["카테고리","둘 다 적중","Exact만 적중","HNSW만 적중","둘 다 누락"],
          [[label,*[whole(available[c][k]) for k in ("both_three_seed_total","exact_only_three_seed_total",
                   "hnsw_only_three_seed_total","both_miss_three_seed_total")]] for c,label in LABELS.items()])
    cases = rows("hnsw_only_cases")
    misses = rows("diagnostics")
    missed = sum(int(r["shared_misses"]) for r in misses)
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in misses)
    text(f"적중 건수는 세 시드에 걸친 추천 결과를 합산했다. 개별 순위를 확인한 HNSW 단독 적중 사례는 {len(cases):,}건이었다. 두 방법이 함께 놓친 검색 가능 정답 {missed:,}건 중 BPR 순위가 100위 밖인 정답은 {far:,}건이었다.")
    head("동일 사용자의 이력 길이와 미래 정답 순위")
    history = per_category("history_arms")
    effects = index([r for r in rows("history_effects") if r["split"]=="test" and r["metric"]=="rank_score"],"category")
    pilot = per_category("pilot_exact")
    table(["카테고리","사용자 수","첫 5개 이력 점수","전체 이력 점수","차이의 95% 구간","예비 Exact Recall@10"],
          [[label,whole(history[c]["users"]),num(history[c]["first5_rank_score"]),num(history[c]["full_rank_score"]),
            f"{num(effects[c,]['ci95_low'],3)} ~ {num(effects[c,]['ci95_high'],3)}",percent(pilot[c]["recall"],4)]
           for c,label in LABELS.items()], [1,.75,1,1,1.4,1.15])
    text("점수는 검색 가능한 미래 정답이 1위일 때 100, 최하위일 때 0이다. 마지막 열은 별도 예비 실험에서 고유 상품 7개 이상인 평가 사용자의 첫 5개 이력으로 학습한 결과다.")

    body.append(PageBreak())
    title("검색 응답 시간과 Exact 재현 대조")
    head("방법별 지연시간 (ms)")
    text("한 사용자에게 과거 리뷰 상품을 제외한 추천 10개를 반환할 때까지 측정했다. p50은 중앙값, p95는 질의의 95%가 끝난 시간이다.")
    table(["카테고리","Exact p50","Exact p95","HNSW p50","HNSW p95","인기순 p50","인기순 p95"],
          [[label,*[num(meta[c][f"{method}_{q}_ms"],3) for method in ("exact","hnsw","popularity") for q in ("p50","p95")]]
           for c,label in LABELS.items()])
    head("실행 순서를 고르게 배정한 패널의 HNSW p95 (ms)")
    balanced = index([r for r in rows("balanced_latency") if r["seed"]==r["timed_pass"]=="all"],"category","arm")
    panel_breadths = sorted({arm for _,arm in balanced if arm.isdigit()},key=int)
    table(["efSearch",*LABELS.values()],[[ef,*[num(balanced[c,ef]["p95_ms"],3) for c in LABELS]] for ef in panel_breadths])
    text("각 열은 같은 카테고리에서 같은 사용자들을 대상으로 측정했다. 표에는 학습 시드와 반복 측정을 합친 p95를 표시했다.")
    head("기존 Exact 측정값과의 대조")
    reference = rows("baseline_reconciliation")
    matches = sum(all(isclose(float(r["observed_"+k]),float(r["archived_"+k]),abs_tol=1e-12,rel_tol=0)
                      for k in ("hits","precision","macro_recall")) for r in reference)
    text(f"카테고리와 시드의 {len(reference)}개 조합 중 {matches}개에서 적중 건수, Precision@10, 사용자 평균 Recall@10이 과거 실측치와 일치했다. 지연시간은 이번 실행의 장비와 부하에서 얻은 값이다.")

    def footer(canvas, document):
        canvas.setStrokeColor(LINE)
        canvas.line(45,40,A4[0]-45,40)
        canvas.setFont("Body",8.5)
        canvas.setFillColor(INK)
        canvas.drawString(45,26,"BKMS2 · 원자료 재실행 측정")
        canvas.drawRightString(A4[0]-45,26,str(document.page))

    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        pdf = Path(scratch)/"report.pdf"
        doc = SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=38,
                                bottomMargin=49,title="BKMS2 원자료 재실행 결과",author="BKMS2",invariant=1)
        doc.build(body,onFirstPage=footer,onLaterPages=footer)
        pdf.replace(output)
    print(f"{output} ({doc.page}쪽, {output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    write_report(args.data_dir.resolve(),args.output.resolve())
