#!/usr/bin/env python3
"""Export the census report with readable tables and native vector figures.

Uses the Ubuntu Python packages reportlab, python3-gi, python3-cairo,
gir1.2-rsvg-2.0, and poppler-utils. No census processing is repeated.
"""
import argparse
from functools import partial
import html
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import cairo
import gi
gi.require_version('Rsvg', '2.0')
from gi.repository import Rsvg
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate, Frame, NextPageTemplate, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle, XPreformatted,
)


LANGUAGE = 'en'


def fonts(root, markdown):
    directory = Path('/usr/share/fonts/truetype/dejavu')
    paths = {'Body': directory / 'DejaVuSans.ttf', 'BodyBold': directory / 'DejaVuSans-Bold.ttf',
             'Mono': directory / 'DejaVuSansMono.ttf'}
    if LANGUAGE == 'ko':
        from pdf_korean_fonts import ensure_korean_fonts
        paths.update(ensure_korean_fonts(root, markdown + 'BKMS | Amazon Reviews 2023 전체 카테고리 전수 집계 그래프'))
        for key in ('body', 'title', 'heading', 'cell', 'head'):
            STYLES[key].wordWrap = 'CJK'
    for name, path in paths.items():
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='BodyBold', italic='Body', boldItalic='BodyBold')


def inline(text):
    value = html.escape(text)
    value = re.sub(r'`([^`]+)`', r'<font name="Mono" size="8">\1</font>', value)
    value = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', value)
    return re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'<link href="\2" color="#195b86">\1</link>', value)


STYLES = {
    'body': ParagraphStyle('BodyText', fontName='Body', fontSize=9.3, leading=14,
                           spaceAfter=8, splitLongWords=True),
    'title': ParagraphStyle('ReportTitle', fontName='BodyBold', fontSize=20, leading=25,
                            spaceAfter=18, keepWithNext=True),
    'heading': ParagraphStyle('SectionHeading', fontName='BodyBold', fontSize=13, leading=18,
                              spaceBefore=12, spaceAfter=9, keepWithNext=True),
    'cell': ParagraphStyle('TableCell', fontName='Body', fontSize=8, leading=10.3,
                           splitLongWords=True),
    'number': ParagraphStyle('TableNumber', fontName='Body', fontSize=8, leading=10.3,
                             alignment=TA_RIGHT),
    'head': ParagraphStyle('TableHead', fontName='BodyBold', fontSize=8, leading=10.3,
                           textColor=colors.white),
    'code': ParagraphStyle('CodeBlock', fontName='Mono', fontSize=8.2, leading=12,
                           backColor=colors.HexColor('#f1f4f7'), borderPadding=8,
                           spaceBefore=3, spaceAfter=12),
}


def decoration(canvas, doc):
    width, height = doc.pageTemplate.pagesize
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#d4dce4'))
    canvas.line(36, height - 31, width - 36, height - 31)
    canvas.setFont('Body', 7)
    canvas.setFillColor(colors.HexColor('#536373'))
    label = 'BKMS  |  Amazon Reviews 2023 전체 카테고리 전수 집계' if LANGUAGE == 'ko' else 'BKMS  |  Amazon Reviews 2023 full-category census'
    canvas.drawString(36, height - 24, label)
    canvas.drawRightString(width - 36, 22, str(doc.page + doc.page_offset))
    canvas.restoreState()


def make_table(lines, wide):
    rows = [[cell.strip() for cell in line.strip().strip('|').split('|')] for line in lines]
    header, values = rows[0], rows[2:]
    available = (landscape(A4)[0] if wide else A4[0]) - 72
    count = len(header)
    if count == 9:
        widths = [187] + [(available - 187) / 8] * 8
    elif count == 7:
        widths = [50, 88] + [(available - 138) / 5] * 5
    elif count == 6:
        widths = [187] + [(available - 187) / 5] * 5
    else:
        widths = [available * .34, available * .66]
    data = [[Paragraph(inline(cell).replace(' ', '<br/>', 1)
                       if LANGUAGE == 'ko' and count == 9 else inline(cell),
                       STYLES['head']) for cell in header]]
    for row in values:
        data.append([Paragraph(inline(cell), STYLES['number'] if wide and i > 0 else STYLES['cell'])
                     for i, cell in enumerate(row)])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#234761')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f5f8')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#234761')),
    ]))
    return table


def text_pdf(text, target, page_offset=0):
    doc = BaseDocTemplate(str(target), pagesize=A4, leftMargin=36, rightMargin=36,
                          topMargin=45, bottomMargin=36, title='Amazon Reviews 2023: full-category census',
                          author='BKMS', allowSplitting=True)
    doc.page_offset = page_offset
    templates = []
    for name, size in [('portrait', A4), ('landscape', landscape(A4))]:
        templates.append(PageTemplate(name, [Frame(36, 36, size[0]-72, size[1]-81,
                                                    leftPadding=0, rightPadding=0,
                                                    topPadding=0, bottomPadding=0)],
                                      pagesize=size, onPage=decoration))
    doc.addPageTemplates(templates)
    lines = text.splitlines()
    story, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('|'):
            block = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                block.append(lines[i]); i += 1
            wide = len(block[0].strip().strip('|').split('|')) >= 6
            if wide:
                story.extend([NextPageTemplate('landscape'), PageBreak()])
            story.append(make_table(block, wide))
            if wide:
                story.extend([NextPageTemplate('portrait'), PageBreak()])
            else:
                story.append(Spacer(1, 8))
            continue
        if line.startswith('```'):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith('```'):
                block.append(lines[i]); i += 1
            story.append(XPreformatted(html.escape('\n'.join(block)), STYLES['code']))
            i += 1
            continue
        if line.startswith('# '):
            story.append(Paragraph(inline(line[2:]), STYLES['title']))
        elif line.startswith('## '):
            story.append(Paragraph(inline(line[3:]), STYLES['heading']))
        elif line.startswith('- '):
            story.append(Paragraph('• ' + inline(line[2:]), STYLES['body']))
        else:
            block = [line]
            while i+1 < len(lines) and lines[i+1].strip() and not lines[i+1].startswith(('#', '|', '- ', '```')):
                i += 1; block.append(lines[i].strip())
            story.append(Paragraph(inline(' '.join(block)), STYLES['body']))
        i += 1
    doc.build(story, canvasmaker=partial(Canvas, initialFontName='Body', initialFontSize=9))
    return doc.page


def figure_pdf(source, caption, target, number, page):
    # SVG pt sizes match PDF points. Keep native scale for legible 8–10pt labels.
    attributes = ET.parse(source).getroot().attrib
    width, height = (float(attributes[k].removesuffix('pt')) for k in ('width', 'height'))
    margin, header, footer = 32, 58, 62
    surface = cairo.PDFSurface(str(target), width + 2*margin, height + header + footer)
    context = cairo.Context(surface)
    context.set_source_rgb(1, 1, 1); context.paint()
    context.select_font_face('Noto Sans CJK KR' if LANGUAGE == 'ko' else 'DejaVu Sans',
                             cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    context.set_source_rgb(.15, .25, .33); context.set_font_size(10)
    label = '그래프' if LANGUAGE == 'ko' else 'Figures'
    context.move_to(margin, 23); context.show_text(f'{label}  |  {number}/5  |  Amazon Reviews 2023')
    context.save(); context.translate(margin, header)
    viewport = Rsvg.Rectangle(); viewport.x = 0; viewport.y = 0; viewport.width = width; viewport.height = height
    handle = Rsvg.Handle.new_from_file(str(source))
    if not handle.render_document(context, viewport):
        raise RuntimeError(f'Could not render {source}')
    context.restore()
    context.set_font_size(10)
    context.move_to(margin, height + header + 22); context.show_text(caption)
    context.set_font_size(8)
    context.move_to(width + margin - 12, height + header + footer - 18); context.show_text(str(page))
    context.show_page(); surface.finish()


def localize_figures(root):
    """Translate SVG labels while preserving all data paths, ticks and category IDs."""
    labels = {
        'Training interactions per item': '아이템당 학습 상호작용 수',
        'Fraction at or above x': 'x 이상인 비율',
        'Training item interaction distributions across categories': '카테고리별 학습 아이템 상호작용 분포',
        'Exact full-support CCDF; logarithmic axes use common limits': '전체 관측값의 정확한 누적 꼬리 분포(CCDF); 로그 축 범위는 공통',
        'Share of items in the training catalog': '학습 카탈로그의 아이템 중 차지하는 비율',
        'Training item interaction sparsity by category': '카테고리별 학습 아이템 상호작용의 희소성',
        'Exactly 1 training interaction': '학습 상호작용이 정확히 1회',
        'At most 5 training interactions': '학습 상호작용이 5회 이하',
        'Share of training items with at most 5 interactions': '학습 상호작용이 5회 이하인 아이템 비율',
        'Number of training items (log scale)': '학습 아이템 수(로그 축)',
        'Item interaction sparsity and training catalog size': '아이템 상호작용의 희소성과 학습 카탈로그 규모',
        'One point per category': '점 하나당 카테고리 하나',
        'Count (log scale)': '개수(로그 축)',
        'Items in the training catalog': '학습 카탈로그의 아이템 수',
        'Training interactions': '학습 상호작용 수',
        'Training data scale by category': '카테고리별 학습 데이터 규모',
        'Training history length h': '학습 이력 길이 h',
        'User training history distributions across categories': '카테고리별 사용자 학습 이력 분포',
    }
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    destination = root / 'figures' / 'ko'; destination.mkdir(exist_ok=True)
    for path in (root / 'figures').glob('*.svg'):
        tree = ET.parse(path); svg = tree.getroot()
        width = float(svg.attrib['width'].removesuffix('pt'))
        for node in svg.iter('{http://www.w3.org/2000/svg}text'):
            text = ''.join(node.itertext())
            if text not in labels:
                continue
            node.text = labels[text]
            style = node.get('style', '').replace("'DejaVu Sans'", "'Noto Sans CJK KR'")
            # Matplotlib centers its two-line distribution title with explicit
            # translations; recenter after changing the language's text width.
            if 'text-anchor' not in style and re.fullmatch(r'translate\([\d.]+ [\d.]+\)', node.get('transform', '')):
                y = node.get('transform').split()[1].rstrip(')')
                node.set('transform', f'translate({width/2} {y})')
                style += '; text-anchor: middle'
            node.set('style', style)
        tree.write(destination / path.name, encoding='utf-8', xml_declaration=True)


def main():
    global LANGUAGE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--language', choices=('en', 'ko'), default='en')
    args = parser.parse_args(); root = args.root.resolve(); LANGUAGE = args.language
    stem = 'report_ko' if LANGUAGE == 'ko' else 'report'
    markdown = (root / (stem + '.md')).read_text()
    figure_heading = '## 그래프' if LANGUAGE == 'ko' else '## Figures'
    closing_heading = '## 후속 실험에서 결정할 사항' if LANGUAGE == 'ko' else '## Remaining experimental decisions'
    before, figures_section = markdown.split(figure_heading, 1)
    figures, after = figures_section.split(closing_heading, 1)
    images = re.findall(r'!\[([^]]+)\]\(([^)]+)\)', figures)
    if len(images) != 5:
        raise RuntimeError(f'Expected all five report figures, found {len(images)}')
    if LANGUAGE == 'ko':
        localize_figures(root)
    fonts(root, markdown)
    output = root / (stem + '.pdf')
    with tempfile.TemporaryDirectory(prefix='bkms-report-pdf-') as temporary:
        folder = Path(temporary)
        first = folder / 'text.pdf'; count = text_pdf(before, first)
        parts = [first]
        for index, (caption, path) in enumerate(images, 1):
            figure = folder / f'figure-{index}.pdf'
            figure_pdf((root/path).with_suffix('.svg'), caption, figure, index, count+index)
            parts.append(figure)
        last = folder / 'closing.pdf'
        count += len(images) + text_pdf(closing_heading + '\n\n' + after, last, count+len(images))
        parts.append(last)
        pending = output.with_suffix('.pdf.tmp')
        subprocess.run(['pdfunite', *map(str, parts), str(pending)], check=True)
        pending.replace(output)
    print(f'{output}\nPages: {count}\nBytes: {output.stat().st_size}')


if __name__ == '__main__':
    main()
