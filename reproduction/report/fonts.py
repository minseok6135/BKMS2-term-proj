"""Register the packaged Korean TrueType faces for ReportLab."""
from functools import lru_cache
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


@lru_cache(maxsize=1)
def _register_faces():
    directory = Path(__file__).resolve().parents[1] / "fonts"
    regular = TTFont("Body", str(directory / "BKMSKorean-Regular.ttf"))
    bold = TTFont("BodyBold", str(directory / "BKMSKorean-Bold.ttf"))
    pdfmetrics.registerFont(regular)
    pdfmetrics.registerFont(bold)
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold",
                                  italic="Body", boldItalic="BodyBold")
    return set(regular.face.charToGlyph).intersection(bold.face.charToGlyph)


def register_fonts(text: str) -> None:
    """Register Body and BodyBold and verify that both contain the report text."""
    needed = {ord(char) for char in text if not char.isspace()}
    missing = needed.difference(_register_faces())
    if missing:
        codepoints = ", ".join(f"U+{point:04X}" for point in sorted(missing))
        raise ValueError(f"Bundled Korean fonts lack these report characters: {codepoints}")
