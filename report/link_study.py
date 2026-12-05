"""유입 연결을 관찰한 결과와 같은 그래프에서 연결을 차단한 결과."""
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Flowable

from .data import LABELS, read_csv
from .recovery_chart import COMMON, GRID, RARE, TEXT


DOI = "https://doi.org/10.1109/MDM55031.2022.00045"
OBS = "link_study/observation/"
INT = "link_study/intervention/"


class _IntervalChart:
    """Each category has two point estimates and their 95% intervals."""

    def __init__(self, rows, series, ticks, axis):
        self.rows = rows
        self.series = series
        self.ticks = ticks
        self.axis = axis
        for _, intervals in rows:
            for point, low, high in intervals:
                if not ticks[0] <= low <= point <= high <= ticks[-1]:
                    raise ValueError("그림 축과 95% 구간 범위를 확인하세요.")

    def glyphs(self):
        return " ".join((self.axis, "카테고리 0123456789,.-%p", *self.series,
                         *(label for label, _ in self.rows)))

    def flowable(self, width, scale):
        return _Intervals(self, width, scale)


class _Intervals(Flowable):
    def __init__(self, chart, width, scale):
        super().__init__()
        self.chart = chart
        self.width = width
        self.scale = scale
        self.height = (53 + 28 * len(chart.rows)) * scale

    def draw(self):
        c, s = self.canv, self.scale
        rows, ticks = self.chart.rows, self.chart.ticks
        left, right = 55*s, self.width - 34*s
        axis_y = 18*s

        def x(value):
            return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

        def label(value, xp, yp, size=9, face="Body", color=TEXT, centered=False):
            c.setFillColor(HexColor(color))
            c.setFont(face, size*s)
            (c.drawCentredString if centered else c.drawString)(xp, yp, value)

        def marker(xp, yp, series):
            color = HexColor((RARE, COMMON)[series])
            c.setStrokeColor(color)
            c.setLineWidth(1.25*s)
            c.setFillColor(color if series else HexColor("#FFFFFF"))
            r = 2.7*s
            if series:
                c.rect(xp-r, yp-r, r*2, r*2, stroke=1, fill=1)
            else:
                c.circle(xp, yp, r, stroke=1, fill=1)

        top = self.height-10*s
        label("카테고리", 0, top-3*s, size=9, face="BodyBold")
        legend_x = left
        for j, title in enumerate(self.chart.series):
            marker(legend_x, top, j)
            label(title, legend_x+8*s, top-3*s)
            legend_x += stringWidth(title, "Body", 9*s) + 29*s

        c.setStrokeColor(HexColor(GRID))
        c.setLineWidth(.65*s)
        c.line(left, axis_y, right, axis_y)
        for tick in ticks:
            c.line(x(tick), axis_y-2*s, x(tick), top-11*s)
            label(str(tick), x(tick), 4*s, centered=True)
        label(self.chart.axis, 0, 4*s, size=8)
        for i, (name, intervals) in enumerate(rows):
            mid = axis_y + (len(rows)-i)*28*s - 3*s
            label(name, 0, mid-3*s, face="BodyBold")
            for j, (point, low, high) in enumerate(intervals):
                y = mid + (5.7 if j == 0 else -5.7)*s
                color = (RARE, COMMON)[j]
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(1.25*s)
                c.line(x(low), y, x(high), y)
                for end in (low, high):
                    c.line(x(end), y-2.5*s, x(end), y+2.5*s)
                marker(x(point), y, j)
                label(f"{point:.2f}", x(high)+5*s, y-3*s, size=8.3,
                      face="BodyBold", color=color)


def _interval(row, estimate, lower, upper):
    return tuple(float(row[k]) for k in (estimate, lower, upper))


def observation_page():
    baseline = read_csv(OBS + "baseline.csv")
    slots = sum(int(r["all_slots"]) for r in baseline)
    results = {(r["category"], r["min_slots_each_group"], r["method"]): r
               for r in read_csv(OBS + "standardized.csv")}
    before, after = "rank_only_on_link_support", "rank_and_links"
    overall = "Equal_category_mean"
    rows = [(label, [_interval(results[cat, "1", method], "gap_pp", "ci95_low_pp", "ci95_high_pp")
                     for method in (before, after)]) for cat, label in LABELS.items()]
    chart = _IntervalChart(rows, ("연결 수 분포 보정 전", "연결 수 분포 보정 후"),
                           (0, 10, 20, 30, 40, 50), "격차 (%p)")
    health = "Health_and_Household"
    health_bins = {r["incoming_links"]: r for r in read_csv(OBS + "link_bins.csv")
                   if r["category"] == health and r["reviewers"] == "1-5"}

    def bin_rate(key):
        row = health_bins[key]
        return f"{float(row['raw_recovery']):.1%}({int(row['all_recovered']):,}/{int(row['all_slots']):,}자리)"

    def gap(method, minimum="1", category=overall):
        return f"{float(results[category, minimum, method]['gap_pp']):.2f}%p"

    matched = results[overall, "1", after]
    comparable = int(matched["rare_slots"]) + int(matched["nonrare_slots"])
    return "유입 연결 수가 비슷해도 회수율이 다른가?", [
        ("p", "Liu 등은 자신을 가리키는 이웃이 적은 점을 HNSW가 찾기 어렵다는 것을 관찰하고, 그래프를 만들 때 그 점으로 들어가는 연결을 늘리는 방법을 제안했다. 우리는 BPR이 추천한 상품에서 유입 연결 수가 비슷할 때도 학습 리뷰어 1~5명과 6명 이상 상품의 회수율에 차이가 남는지 살폈다."),
        ("link", ("Jun Liu 외, Optimizing Graph-based Approximate Nearest Neighbor Search: Stronger and Smarter. IEEE MDM (2022). DOI 10.1109/MDM55031.2022.00045", DOI)),
        ("h", "같은 희소 상품군에서도 연결 구간에 따라 회수율이 달랐다"),
        ("p", f"네 카테고리의 Exact 상위 10개 총 {slots:,}자리에서 각 상품을 가리키는 0층 이웃 수를 셌다. Health의 리뷰어 1~5명 상품 중 유입 연결이 32~63개인 자리의 회수율은 {bin_rate('32-63')}, 512~1,023개인 자리는 {bin_rate('512-1023')}였다. 회수는 탐색 폭 160에서 과거 리뷰 상품을 제외한 HNSW 상위 10개에 든 경우다."),
        ("h", "두 상품군의 연결 수 분포를 같게 맞춘 결과"),
        ("p", f"카테고리·학습 시드·Exact 순위별로 두 군이 모두 관측된 연결 수 구간을 골랐다. 남은 {comparable:,}자리에서 먼저 두 군의 회수율을 비교하고, 다음에는 구간마다 두 군을 합친 자리 비중을 양쪽에 똑같이 적용해 다시 비교했다."),
        ("chart", chart),
        ("note", f"가로축은 6명 이상 상품의 회수율에서 1~5명 상품의 회수율을 뺀 값이다. Health의 격차는 분포를 맞추기 전 {gap(before, category=health)}, 맞춘 후 {gap(after, category=health)}다. 가로선은 같은 사용자의 여러 순위와 세 시드를 묶어 계산한 95% 신뢰구간이다."),
        ("call", f"네 카테고리에 같은 비중을 주면 격차는 {gap(before)}에서 {gap(after)}로 줄었다. 각 군에 적어도 10자리씩 있는 구간만 사용해도 {gap(before, '10')}에서 {gap(after, '10')}로 줄었다. 이 관찰값만으로 연결 수가 원래 격차의 얼마를 일으켰는지는 알 수 없다."),
    ]


def intervention_page():
    groups = {(r["scope"], r["group"]): r for r in read_csv(INT + "group_summary.csv")}
    total = next(r for r in read_csv(INT + "group_contrast.csv") if r["scope"] == "All")
    arms = ("1-5", "6+")
    rare, common = (groups["All", arm] for arm in arms)
    rows = [(label, [_interval(groups[cat, arm], "control_minus_treatment_pp", "ci_low_pp", "ci_high_pp")
                     for arm in arms]) for cat, label in LABELS.items()]
    chart = _IntervalChart(rows, ("학습 리뷰어 1~5명", "학습 리뷰어 6명 이상"),
                           (0, 4, 8, 12, 16, 20), "감소 (%p)")
    transitions = [r for r in read_csv(INT + "transitions.csv") if r["scope"] == "All"]
    lost = sum(int(r["control_only_hits"]) for r in transitions)
    unvisited = sum(int(r["control_only_hits_not_visited_after_target_mask"]) for r in transitions)
    graphs = read_csv(INT + "graphs.csv")
    verified = sum(r["native_trace_checks"] == r["restored"] == "True" for r in graphs)
    sample = int(rare["sample_slots"]) + int(common["sample_slots"])
    health_rare = groups["Health_and_Household", "1-5"]

    return "표적 상품으로 들어가는 연결을 차단하면?", [
        ("p", f"원래 회수 여부를 보기 전에 {len(graphs)}개 그래프에서 학습 리뷰어 군별·Exact 순위별로 40자리씩 뽑았다(총 {sample:,}자리). 같은 자리의 같은 질의에서 그래프의 0층 연결만 바꾸고 탐색 폭은 160으로 유지했다."),
        ("h", "같은 출발 상품에서 어느 연결을 끊는지만 바꿨다"),
        ("p", f"표적을 향하는 유입 연결의 절반을 무작위로 뽑았다. 같은 출발 상품에서 다른 상품으로 향하며 내적 점수가 가장 비슷한 연결을 대조로 짝지었다. 점수 차이가 그 이웃들의 점수 범위의 10%를 넘으면 둘 다 남겼다. 실제 차단 비율은 1~5명 군 {float(rare['masked_edge_fraction']):.1%}, 6명 이상 군 {float(common['masked_edge_fraction']):.1%}였다. 두 조건에서 같은 수의 연결을 따로 차단하고 매번 원래 그래프를 복원했다."),
        ("chart", chart),
        ("note", f"가로축은 대조 연결을 끊었을 때에 비해 표적 연결을 끊었을 때 회수율이 얼마나 낮아졌는지를 나타낸다. Health의 1~5명 군은 {float(health_rare['control_recovery']):.2%}에서 {float(health_rare['treatment_recovery']):.2%}로 {float(health_rare['control_minus_treatment_pp']):.2f}%p 낮아졌다. 가로선은 카테고리별 95% 신뢰구간이다."),
        ("call", f"네 카테고리의 평균 감소폭은 1~5명 군 {float(rare['control_minus_treatment_pp']):.2f}%p, 6명 이상 군 {float(common['control_minus_treatment_pp']):.2f}%p였다. 두 감소폭의 차이는 {float(total['rare_minus_common_loss_pp']):.2f}%p였다(보수적 95% 구간 {float(total['ci_low_pp']):.2f}~{float(total['ci_high_pp']):.2f}%p)."),
        ("h", "새로 놓친 자리에서 검색은 표적까지 도달했나?"),
        ("p", f"대조에서는 회수했지만 표적 연결을 끊자 놓친 {lost:,}자리의 검색 경로를 확인했다. 검색 중 어느 층에서도 표적 점수를 한 번도 계산하지 않은 비율은 {unvisited/lost:.0%}였다. {verified}개 그래프에서 추적을 켜도 검색 결과와 점수가 일치했고, 원래 연결이 복원됐는지 검산했다. 이 결과는 이번 차단 실험에서 경로가 회수에 미친 효과를 보여준다. 리뷰어 수 자체의 효과와 실제 미래 리뷰 예측은 별개의 질문이다."),
        ("note", f"원래 Exact 순위별 자리 비중을 복원하고 카테고리·시드에 같은 비중을 주었다. 사용자·상품 단위로 {int(total['replicates']):,}회 재표집했다. 전체 구간은 카테고리 간 사용자 중복을 알 수 없어 카테고리별 98.75% 구간의 양 끝을 각각 평균했다. 기존 그래프와 이번 차단 추첨에 대한 구간이다."),
    ]
