"""Line charts for four categories on common search-width and value axes."""
from dataclasses import dataclass
from math import log2

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Flowable


X_LABEL = "Search width efSearch (log scale)"
INK = HexColor("#18323B")
ACCENT = HexColor("#11675E")
MUTED = HexColor("#475C60")
GRID = HexColor("#C8D2D2")


@dataclass(frozen=True)
class SweepChart:
    widths: tuple
    series: tuple
    y_ticks: tuple
    y_label: str
    value_format: str
    unit: str

    def glyphs(self):
        return " ".join([X_LABEL, self.y_label, self.unit, "0123456789.%",
                         *(label for label, values in self.series)])

    def flowable(self, width, scale):
        return _SweepPanels(self, width, scale)


class _SweepPanels(Flowable):
    def __init__(self, chart, width, scale):
        super().__init__()
        self.chart = chart
        self.width, self.height = width, 246 * scale
        self.scale = scale

    def draw(self):
        c = self.canv
        s = self.scale
        # Draw in unscaled points so axes and type stay aligned when the page is fitted.
        c.saveState()
        c.scale(s, s)
        width = self.width / s
        chart = self.chart

        def label(x, y, value, size, face="Body", color=MUTED, align="left"):
            c.setFont(face, size)
            c.setFillColor(color)
            draw = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}
            draw[align](x, y, value)

        label(0, 235, chart.y_label, 9.5, "BodyBold", INK)
        label(width / 2, 1, X_LABEL, 9, align="center")
        panel_width = (width - 16) / 2
        log_min, log_max = (log2(w) for w in (chart.widths[0], chart.widths[-1]))
        y_min, y_max = chart.y_ticks[0], chart.y_ticks[-1]
        for index, (category, values) in enumerate(chart.series):
            row, column = divmod(index, 2)
            left = column * (panel_width + 16)
            x0, x1 = left + 24, left + panel_width - 12
            top = 200 - row * 108
            bottom = top - 64
            label(x0, top + 11, category, 10.5, "BodyBold", INK)
            for tick in chart.y_ticks:
                y = bottom + (tick - y_min) / (y_max - y_min) * (top - bottom)
                c.setStrokeColor(GRID)
                c.setLineWidth(0.55)
                c.line(x0, y, x1, y)
                label(x0 - 5, y - 2.5, f"{tick:g}", 8, align="right")
            points = []
            for ef, value in zip(chart.widths, values, strict=True):
                x = x0 + (log2(ef) - log_min) / (log_max - log_min) * (x1 - x0)
                y = bottom + (value - y_min) / (y_max - y_min) * (top - bottom)
                if not bottom <= y <= top:
                    raise ValueError(f"{category} efSearch={ef}: the measurement is outside the plotted range.")
                points.append((x, y))
                c.setStrokeColor(GRID)
                c.line(x, bottom, x, bottom - 2.5)
                label(x, bottom - 12, str(ef), 8, align="center")

            c.setStrokeColor(ACCENT)
            c.setLineWidth(1.45)
            path = c.beginPath()
            path.moveTo(*points[0])
            for x, y in points[1:]:
                path.lineTo(x, y)
            c.drawPath(path)
            for ef, (x, y), value in zip(chart.widths, points, values, strict=True):
                c.setFillColor(ACCENT)
                if ef == 160:
                    c.setFillColor(HexColor("#FFFFFF"))
                    c.setLineWidth(1.6)
                    c.circle(x, y, 3.2, fill=1, stroke=1)
                    # Values sit below and to the right of the rising curves.
                    shown = format(value, chart.value_format) + chart.unit
                    c.rect(x + 4, y - 13, stringWidth(shown, "BodyBold", 8.8) + 2, 10, fill=1, stroke=0)
                    label(x + 5, y - 11, shown, 8.8, "BodyBold", INK)
                else:
                    c.circle(x, y, 1.95, fill=1, stroke=0)
        c.restoreState()
