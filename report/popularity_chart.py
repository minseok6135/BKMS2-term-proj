"""Vector chart comparing validation and test Recall@10 by category."""
from dataclasses import dataclass
from math import ceil

from reportlab.lib.colors import HexColor, white
from reportlab.platypus import Flowable

from .data import LABELS


TEAL = HexColor("#0B6662")
INK = HexColor("#162F38")
MUTED = HexColor("#465F64")
LINE = HexColor("#CAD8D6")


@dataclass(frozen=True)
class PopularityChart:
    rows: tuple

    @classmethod
    def from_rows(cls, rows):
        ordered = sorted(rows, key=lambda r: float(r["rare_catalog_share"]))
        values = tuple((LABELS[r["category"]], float(r["rare_catalog_share"]),
                        float(r["validation_macro_recall"]), float(r["test_macro_recall"])) for r in ordered)
        return cls(values)

    def glyphs(self):
        return "0123456789.,% () Category Rare share Validation Test Mean user Recall@10 " + " ".join(r[0] for r in self.rows)

    def flowable(self, width, scale):
        return _PopularityPlot(self.rows, width, scale)


class _PopularityPlot(Flowable):
    def __init__(self, rows, width, scale):
        super().__init__()
        self.rows = rows
        self.width = width
        self.height = 164 * scale
        self.scale = scale

    def draw(self):
        c, scale = self.canv, self.scale
        c.saveState()
        c.scale(scale, scale)
        width = self.width / scale
        left, right = 123, width - 49
        bottom, top = 33, 131
        maximum = max(max(valid, test) for _, _, valid, test in self.rows)
        ticks = max(1, ceil(maximum * 100 / .25))
        axis_max = ticks * .25

        def x(value):
            return left + value * 100 / axis_max * (right - left)

        def marker(px, py, test):
            c.setLineWidth(1.15)
            c.setStrokeColor(TEAL if test else INK)
            c.setFillColor(TEAL if test else white)
            if test:
                c.circle(px, py, 3, fill=1, stroke=1)
            else:
                c.rect(px-2.8, py-2.8, 5.6, 5.6, fill=1, stroke=1)

        for tick in range(ticks + 1):
            px = left + tick / ticks * (right - left)
            c.setStrokeColor(LINE)
            c.setLineWidth(.55)
            c.line(px, bottom, px, top+6)
            c.setFont("Body", 8.4)
            c.setFillColor(MUTED)
            c.drawCentredString(px, bottom-12, f"{tick*.25:g}")
        c.setFont("Body", 9)
        c.drawCentredString((left+right)/2, bottom-27, "Mean user Recall@10 (%)")
        c.setFont("BodyBold", 8.7)
        c.drawString(0, 151, "Category")
        c.drawRightString(left-16, 151, "Rare share")
        legend_x = left + 7
        for offset, is_test, label in ((0, False, "Validation (2,000 users)"), (100, True, "Test (8,000 users)")):
            marker(legend_x+offset, 154, is_test)
            c.setFont("Body", 9)
            c.setFillColor(INK)
            c.drawString(legend_x+offset+8, 151, label)

        for index, (category, rare_share, valid, test) in enumerate(self.rows):
            py = top - index * 27
            c.setFillColor(INK)
            c.setFont("BodyBold", 10)
            c.drawString(0, py-3, category)
            c.setFont("Body", 9.3)
            c.drawRightString(left-16, py-3, f"{rare_share:.2%}")
            xv, xt = x(valid), x(test)
            c.setStrokeColor(MUTED)
            c.setLineWidth(.85)
            c.line(xv, py, xt, py)
            for value, px, is_test in ((valid, xv, False), (test, xt, True)):
                marker(px, py, is_test)
                c.setFillColor(TEAL if is_test else INK)
                c.setFont("BodyBold" if is_test else "Body", 9)
                if value < max(valid, test):
                    c.drawRightString(px-6, py-3, f"{value:.4%}")
                else:
                    c.drawString(px+6, py-3, f"{value:.4%}")
        c.restoreState()
