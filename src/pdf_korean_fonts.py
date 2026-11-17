#!/usr/bin/env python3
"""Create embeddable Korean TrueType subsets from locally installed Noto CJK.

ReportLab cannot embed the installed CFF-based TTC directly. This helper reads
the Korean face, keeps every codepoint used by a report, and approximates its
cubic outlines with TrueType quadratic curves (maximum error 0.5 font units).
The resulting OFL-derived fonts have a new family name, retain original license
metadata, and require no fontTools dependency when the cached subset is reused.
No fonts or packages are downloaded and no system font files are changed.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys


UI_TEXT = 'BKMS | Amazon Reviews 2023 전체 카테고리 전수 집계 그래프 페이지 표 그림'
SOURCE_DIRECTORY = Path('/usr/share/fonts/opentype/noto')


def _fonttools():
    """Use installed fontTools, or an existing local Conda copy without install."""
    try:
        return importlib.import_module('fontTools')
    except ModuleNotFoundError:
        home = Path.home()
        version = f'python{sys.version_info.major}.{sys.version_info.minor}'
        candidates = []
        for base in (home / 'miniconda3', home / 'anaconda3'):
            candidates.extend(base.glob(f'lib/{version}/site-packages'))
            candidates.extend(base.glob(f'envs/*/lib/{version}/site-packages'))
            candidates.extend(base.glob('lib/python*/site-packages'))
            candidates.extend(base.glob('envs/*/lib/python*/site-packages'))
        for directory in dict.fromkeys(candidates):
            if (directory / 'fontTools' / '__init__.py').is_file():
                # Append rather than prepend: system packages retain priority.
                sys.path.append(str(directory))
                return importlib.import_module('fontTools')
        raise RuntimeError('No existing fontTools installation found; provide the cached assets/fonts TTF files')


def _convert(source_path: Path, output_path: Path, codepoints: set[int], bold: bool):
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    source = TTFont(str(source_path), fontNumber=1)
    try:
        if source['name'].getDebugName(1) != 'Noto Sans CJK KR':
            raise RuntimeError(f'Expected Korean face at TTC index 1: {source_path}')
        cmap = source.getBestCmap()
        missing = sorted(codepoints - set(cmap))
        if missing:
            raise ValueError('Korean source font lacks codepoints: ' + ', '.join(f'U+{c:04X}' for c in missing))
        selected_cmap = {cp: cmap[cp] for cp in sorted(codepoints)}
        wanted = {'.notdef', *selected_cmap.values()}
        order = [name for name in source.getGlyphOrder() if name in wanted]
        glyphset = source.getGlyphSet()
        glyphs = {}
        for name in order:
            pen = TTGlyphPen(glyphset)
            glyphset[name].draw(Cu2QuPen(pen, max_err=.5, reverse_direction=True))
            glyphs[name] = pen.glyph()
        builder = FontBuilder(source['head'].unitsPerEm, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(selected_cmap)
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: source['hmtx'].metrics[name] for name in order})
        hhea, os2 = source['hhea'], source['OS/2']
        builder.setupHorizontalHeader(ascent=hhea.ascent, descent=hhea.descent, lineGap=hhea.lineGap)
        style = 'Bold' if bold else 'Regular'
        builder.setupNameTable({
            'familyName': 'BKMS Korean Subset', 'styleName': style,
            'uniqueFontIdentifier': 'BKMSKoreanSubset-' + style,
            'fullName': 'BKMS Korean Subset ' + style,
            'psName': 'BKMSKoreanSubset-' + style,
            'version': 'Version 1.000',
            'copyright': source['name'].getDebugName(0) or '',
            'licenseDescription': source['name'].getDebugName(13) or '',
            'licenseInfoURL': source['name'].getDebugName(14) or '',
        })
        builder.setupOS2(
            sTypoAscender=os2.sTypoAscender, sTypoDescender=os2.sTypoDescender,
            sTypoLineGap=os2.sTypoLineGap, usWinAscent=os2.usWinAscent,
            usWinDescent=os2.usWinDescent, usWeightClass=700 if bold else 400,
            fsType=0, fsSelection=32 if bold else 64,
        )
        builder.setupPost()
        builder.setupMaxp()
        builder.font['head'].macStyle = 1 if bold else 0
        temporary = output_path.with_suffix('.ttf.tmp')
        builder.save(str(temporary))
        temporary.replace(output_path)
    finally:
        source.close()


def ensure_korean_fonts(root: Path, text: str) -> dict[str, Path]:
    """Return {'Body': regular_ttf, 'BodyBold': bold_ttf} covering all text.

    Whitespace controls have no visible glyph and are excluded. ASCII and
    page-decoration text are included even when absent from the Markdown.
    """
    root = Path(root).resolve()
    directory = root / 'assets' / 'fonts'
    directory.mkdir(parents=True, exist_ok=True)
    codepoints = {ord(c) for c in text + UI_TEXT if not c.isspace() or c == ' '}
    codepoints.update(range(32, 127))
    fingerprint = hashlib.sha256(','.join(map(str, sorted(codepoints))).encode()).hexdigest()
    metadata_path = directory / 'korean_fonts.json'
    outputs = {name: directory / filename for name, filename in (
        ('Body', 'BKMSKorean-Regular.ttf'), ('BodyBold', 'BKMSKorean-Bold.ttf'))}
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if (metadata.get('codepoints_sha256') == fingerprint and all(p.is_file() for p in outputs.values())
            and all(hashlib.sha256(p.read_bytes()).hexdigest() == metadata.get('output_sha256', {}).get(name)
                    for name, p in outputs.items())):
        return outputs
    module = _fonttools()
    sources = [SOURCE_DIRECTORY / f'NotoSansCJK-{style}.ttc' for style in ('Regular', 'Bold')]
    for source, (name, output) in zip(sources, outputs.items()):
        if not source.is_file():
            raise FileNotFoundError(f'Installed Korean source font not found: {source}')
        _convert(source, output, codepoints, bold=name == 'BodyBold')
    license_source = Path('/usr/share/doc/fonts-noto-cjk/copyright')
    if license_source.is_file():
        (directory / 'LICENSE-NotoCJK.txt').write_text(license_source.read_text())
    metadata = {
        'font_family': 'BKMS Korean Subset', 'fonttools_version': module.__version__,
        'codepoint_count': len(codepoints), 'codepoints_sha256': fingerprint,
        'source_face': 'Noto Sans CJK KR, TTC index 1',
        'source_paths': [str(p) for p in sources],
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'output_sha256': {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in outputs.items()},
        'outline_conversion': 'CFF cubic to TrueType quadratic, max_err=0.5 font units, reverse_direction=True',
        'license': 'SIL Open Font License 1.1; original copyright and license retained; derived family renamed',
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    return outputs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('markdown', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps({k: str(v) for k, v in ensure_korean_fonts(
        args.root, '\n'.join(p.read_text(encoding='utf-8') for p in args.markdown)).items()}, indent=2))
