"""Draw the same category-level recovery comparison in both reports."""
from math import isfinite

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Flowable


RARE, COMMON = "#00675B", "#394F83"
TEXT, GRID, JOIN = "#253F47", "#D5DEDF", "#75878E"
LEGEND = ("1–5 training reviewers", "6 or more training reviewers")
TICKS = (0, 25, 50, 75, 100)


class RecoveryChart:
    """A range plot of HNSW recovery within two groups of Exact recommendations."""

    def __init__(self, data):
        self.rows = tuple((r["name"], float(r["rare"]), float(r["other"])) for r in data)
        if not self.rows or any(not isfinite(v) or not 0 <= v <= 1 for _, *values in self.rows for v in values):
            raise ValueError("Recovery rates must be finite and between 0 and 1.")

    def glyphs(self):
        labels = [*LEGEND, "Category", "Recovery", *(f"{tick}%" for tick in TICKS)]
        for name, rare, common in self.rows:
            labels.extend([name, f"{rare:.2%}", f"{common:.2%}"])
        return " ".join(labels)

    def flowable(self, width, scale=1.0, compact=False):
        return _RecoveryPlot(self.rows, width, scale, compact)


class _RecoveryPlot(Flowable):
    def __init__(self, rows, width, scale, compact):
        super().__init__()
        self.rows = rows
        self.width = width
        self.scale = scale
        self.row_gap = (17 if compact else 20) * scale
        self.height = (53 if compact else 58) * scale + len(rows) * self.row_gap

    def draw(self):
        c, s = self.canv, self.scale
        fs = 9.5 * s
        axis_font = 8.6 * s
        width_value = stringWidth("100.00%", "BodyBold", fs)
        width_name = max(stringWidth(row[0], "BodyBold", fs) for row in self.rows)
        left = width_name + width_value + 18*s
        right = self.width - width_value - 9*s
        if right <= left:
            raise ValueError("The recovery chart is too narrow for the labels and ticks.")

        def x(proportion):
            return left + proportion * (right - left)

        def label(value, xp, yp, face="Body", color=TEXT, size=fs, align="left"):
            c.setFillColor(HexColor(color))
            c.setFont(face, size)
            draw = {"left":c.drawString, "right":c.drawRightString, "center":c.drawCentredString}[align]
            draw(xp, yp, value)

        def marker(xp, yp, rare):
            r = 3.6*s
            c.setLineWidth(1.6*s)
            if rare:
                c.setStrokeColor(HexColor(RARE))
                c.setFillColor(HexColor("#FFFFFF"))
                c.circle(xp, yp, r, fill=1, stroke=1)
            else:
                c.setFillColor(HexColor(COMMON))
                path = c.beginPath()
                path.moveTo(xp, yp+r*1.32)
                path.lineTo(xp+r*1.16, yp)
                path.lineTo(xp, yp-r*1.32)
                path.lineTo(xp-r*1.16, yp)
                path.close()
                c.drawPath(path, fill=1, stroke=0)

        legend_y = self.height - 10*s
        label("Category", 0, legend_y-3*s, face="BodyBold", size=axis_font)
        legend_x = left
        for title, is_rare in zip(LEGEND, (True, False)):
            marker(legend_x, legend_y, is_rare)
            label(title, legend_x + 9*s, legend_y-3*s, size=axis_font)
            legend_x += stringWidth(title, "Body", axis_font) + 32*s

        axis_y = 18*s
        bottom_row = axis_y + self.row_gap
        first_row = bottom_row + (len(self.rows)-1)*self.row_gap
        c.setLineWidth(.65*s)
        c.setStrokeColor(HexColor(GRID))
        c.line(left, axis_y, right, axis_y)
        for tick in TICKS:
            xp = x(tick/100)
            c.line(xp, axis_y-2*s, xp, first_row+7*s)
            label(f"{tick}%", xp, 4*s, size=axis_font, align="center")
        label("Recovery", 0, 4*s, size=axis_font)

        for i, (name, rare, common) in enumerate(self.rows):
            yp = first_row - i*self.row_gap
            label(name, 0, yp-3*s, face="BodyBold")
            c.setStrokeColor(HexColor(JOIN))
            c.setLineWidth(1.4*s)
            c.line(x(rare), yp, x(common), yp)
            for rate, is_rare in ((rare,True), (common,False)):
                xp = x(rate)
                marker(xp, yp, is_rare)
                to_left = (rare <= common) == is_rare
                label(f"{rate:.2%}", xp + (-7 if to_left else 7)*s, yp-3*s, "BodyBold",
                      RARE if is_rare else COMMON, align="right" if to_left else "left")
