# Embedded Korean PDF fonts

`BKMSKorean-Regular.ttf` and `BKMSKorean-Bold.ttf` are derived subsets of the
locally installed Noto Sans CJK KR fonts. They retain the original copyright
and SIL Open Font License metadata and use a new family name, **BKMS Korean
Subset**. See `LICENSE-NotoCJK.txt` for the source distribution's license.

The source TTC has CFF cubic outlines, which ReportLab cannot embed directly.
`src/pdf_korean_fonts.py` converts only needed glyphs to TrueType quadratic
outlines with maximum approximation error 0.5 font units (source em = 1000).
The conversion keeps source character mappings and horizontal advance widths.
`korean_fonts.json` records source/output SHA-256 values and conversion settings.

The PDF exporter calls `ensure_korean_fonts(root, text)` on the full Markdown.
Cached fonts can be reused without fontTools. Regeneration uses an existing
fontTools installation, including a local Conda environment when available:

```bash
python3 src/pdf_korean_fonts.py --root . report_ko.md
```

Validation used the system ReportLab with both weights, Korean prose, Latin
text, numbers, arrows and inequality symbols. Poppler identified both fonts as
embedded subset TrueType with Unicode mappings; Korean text extracted correctly
with `pdftotext`, and a rasterized page was visually checked for missing glyphs.
