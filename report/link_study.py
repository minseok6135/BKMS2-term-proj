"""Observe incoming graph edges and compare edge-masking conditions on the same graph."""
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
                    raise ValueError("Check the plot axis and 95% interval bounds.")

    def glyphs(self):
        return " ".join((self.axis, "Category 0123456789,.-%p", *self.series,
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
        label("Category", 0, top-3*s, size=9, face="BodyBold")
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
    chart = _IntervalChart(rows, ("Before degree adjustment", "After degree adjustment"),
                           (0, 10, 20, 30, 40, 50), "Gap (percentage points)")
    health = "Health_and_Household"
    health_bins = {r["incoming_links"]: r for r in read_csv(OBS + "link_bins.csv")
                   if r["category"] == health and r["reviewers"] == "1-5"}

    def bin_rate(key):
        row = health_bins[key]
        return f"{float(row['raw_recovery']):.1%} ({int(row['all_recovered']):,}/{int(row['all_slots']):,} slots)"

    def gap(method, minimum="1", category=overall):
        return f"{float(results[category, minimum, method]['gap_pp']):.2f}%p"

    matched = results[overall, "1", after]
    comparable = int(matched["rare_slots"]) + int(matched["nonrare_slots"])
    return "Does the Recovery Gap Persist at Similar Incoming Degree?", [
        ("p", "Liu et al. found that HNSW struggles to reach points with few incoming neighbors and proposed increasing their incoming edges during construction. We asked whether BPR recommendations for items with 1–5 versus 6+ training reviewers still differ in recovery at similar incoming degree."),
        ("link", ("Jun Liu et al., Optimizing Graph-based Approximate Nearest Neighbor Search: Stronger and Smarter. IEEE MDM (2022). DOI 10.1109/MDM55031.2022.00045", DOI)),
        ("h", "Recovery varies by degree even within the rare group"),
        ("p", f"We counted incoming level-0 neighbors for items in {slots:,} Exact slots across four categories. In Health, recovery for rare slots was {bin_rate('32-63')} with 32–63 incoming edges and {bin_rate('512-1023')} with 512–1,023 edges. Recovery uses unseen HNSW top 10 at width 160."),
        ("h", "Matching the groups on incoming degree"),
        ("p", f"We kept common-support degree bins within category, seed, and Exact rank. Across {comparable:,} remaining slots, we first compared raw group recovery and then applied each bin’s pooled slot share to both groups."),
        ("chart", chart),
        ("note", f"The horizontal axis is recovery for 6+ reviewers minus recovery for 1–5. In Health the gap went from {gap(before, category=health)} to {gap(after, category=health)} after adjustment. Bars are 95% confidence intervals clustering ranks and all three seeds by user."),
        ("call", f"With equal category weights, the gap fell from {gap(before)} to {gap(after)}. Requiring at least ten slots per group in each bin gave a decline from {gap(before, '10')} to {gap(after, '10')}. These observations do not identify the causal contribution of incoming degree."),
    ]


def intervention_page():
    groups = {(r["scope"], r["group"]): r for r in read_csv(INT + "group_summary.csv")}
    total = next(r for r in read_csv(INT + "group_contrast.csv") if r["scope"] == "All")
    arms = ("1-5", "6+")
    rare, common = (groups["All", arm] for arm in arms)
    rows = [(label, [_interval(groups[cat, arm], "control_minus_treatment_pp", "ci_low_pp", "ci_high_pp")
                     for arm in arms]) for cat, label in LABELS.items()]
    chart = _IntervalChart(rows, ("1–5 training reviewers", "6 or more training reviewers"),
                           (0, 4, 8, 12, 16, 20), "Recovery loss (percentage points)")
    transitions = [r for r in read_csv(INT + "transitions.csv") if r["scope"] == "All"]
    lost = sum(int(r["control_only_hits"]) for r in transitions)
    unvisited = sum(int(r["control_only_hits_not_visited_after_target_mask"]) for r in transitions)
    graphs = read_csv(INT + "graphs.csv")
    verified = sum(r["native_trace_checks"] == r["restored"] == "True" for r in graphs)
    sample = int(rare["sample_slots"]) + int(common["sample_slots"])
    health_rare = groups["Health_and_Household", "1-5"]

    return "What Happens When Edges Into the Target Are Masked?", [
        ("p", f"Before looking at baseline recovery, we sampled 40 slots per reviewer group and Exact rank in each of {len(graphs)} graphs ({sample:,} slots). We reran the same query for each slot with level-0 edges changed and search width fixed at 160."),
        ("h", "Only the destination of the masked edge changes"),
        ("p", f"We randomly drew half of the incoming target edges. For each, we matched an edge from the same source to another item with the closest inner-product score. Both stayed if the score difference exceeded 10% of the source neighbor score range. The realized masking fractions were {float(rare['masked_edge_fraction']):.1%} (1–5) and {float(common['masked_edge_fraction']):.1%} (6+). We masked the same number of edges in each condition and restored the graph afterward."),
        ("chart", chart),
        ("note", f"The horizontal axis is the additional recovery loss from masking target edges rather than controls. In Health the 1–5 group fell from {float(health_rare['control_recovery']):.2%} to {float(health_rare['treatment_recovery']):.2%}, a {float(health_rare['control_minus_treatment_pp']):.2f}-point drop. Bars are per-category 95% confidence intervals."),
        ("call", f"Mean drops across four categories were {float(rare['control_minus_treatment_pp']):.2f} points (1–5) and {float(common['control_minus_treatment_pp']):.2f} points (6+). The difference was {float(total['rare_minus_common_loss_pp']):.2f} points, with a conservative 95% interval of {float(total['ci_low_pp']):.2f}–{float(total['ci_high_pp']):.2f} points."),
        ("h", "Did search reach the newly missed targets?"),
        ("p", f"We traced {lost:,} slots recovered in the control condition and missed after masking targets. In {unvisited/lost:.0%} of cases no layer scored the target. Results and scores agreed with tracing enabled on {verified} graphs, and we checked edge restoration. This intervention estimates the path effect on recovery; reviewer count and future-review prediction remain separate questions."),
        ("note", f"We restored Exact rank weights and weighted categories and seeds equally. We resampled users and products {int(total['replicates']):,} times. With unknown user overlap across categories, we averaged the category 98.75% interval endpoints. The interval applies to these graphs and random masks."),
    ]
