"""Build and verify the consolidated English research report from the preserved BKMS results."""
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable, Paragraph, Table, TableStyle
from reportlab.pdfbase.pdfmetrics import stringWidth

from . import link_study, quality_pages, review_evidence, review_sweep, review_timing, search_pages
from . import synthesis as s
from .data import REPORT_FILENAME as FILENAME
from .fonts import register_fonts


W,H=A4
L,R=43,W-43
WIDTH=R-L
TOP,BOTTOM=H-60,46
INK,TEAL,MUTED,LINE,FAINT="#162F38","#0B6662","#465F64","#CFDDDB","#EDF5F2"
PALETTE=["#187568","#93552A","#586A9B","#8B4572"]
HEADER="BKMS2   /   AMAZON REVIEWS 2023"
TITLE="Item Rarity and Recommendation Performance"
FOOT="BKMS2 Integrated Experiment Report"
FIG_CHARS="0123456789,.% · () ~ Rare share of the training catalog Exact top-10 items recovered by HNSW Health Toys Patio Arts"
CONTENTS_TITLE = "Item Rarity and Recommendation Performance"
CONTENTS_SUBTITLE = "Exact, HNSW, and popularity across four Amazon Reviews categories"
REPORT_DATE = "December 6, 2026"


def txt(canvas,x,y,value,size=9,color=INK,face="Body",align="left"):
    canvas.setFont(face,size)
    canvas.setFillColor(HexColor(color))
    fn={"left":canvas.drawString,"center":canvas.drawCentredString,"right":canvas.drawRightString}[align]
    fn(x,y,value)


def line(canvas,x1,y1,x2,y2,color=LINE,width=.55):
    canvas.setLineWidth(width)
    canvas.setStrokeColor(HexColor(color))
    canvas.line(x1,y1,x2,y2)


class RarityFigure(Flowable):
    def __init__(self, data, scale):
        super().__init__()
        self.data = data
        self.width, self.height = WIDTH, 156*scale

    def draw(self):
        c = self.canv
        left, right, low, high = 46, self.width-30, 31, self.height-24
        def xx(percent):
            return left+(percent-65)/20*(right-left)
        def yy(percent):
            return low+(percent-88)/6*(high-low)
        txt(c,left,high+9,"Exact top-10 items recovered by HNSW (%)",8.5,MUTED)
        for j in (88,90,92,94):
            line(c,left,yy(j),right,yy(j))
            txt(c,left-10,yy(j)-3,str(j),8,MUTED,align="right")
        for j in (65,70,75,80,85):
            line(c,xx(j),low,xx(j),low-3)
            txt(c,xx(j),low-14,str(j),8,MUTED,align="center")
        txt(c,(left+right)/2,0,"Rare share of the training catalog (%)",8.5,MUTED,align="center")
        for r,color in zip(self.data,PALETTE):
            x, y = xx(r["catalog"]*100), yy(r["overlap"]*100)
            c.setFillColor(HexColor(color))
            c.circle(x,y,4.4,fill=1,stroke=0)
            txt(c,x+7,y+4,r["name"],9,color,"BodyBold")


def para(value,size,leading,face="Body",color=INK,align=TA_LEFT, markup=False):
    style=ParagraphStyle("report",fontName=face,fontSize=size,leading=leading,
                         textColor=HexColor(color),alignment=align,splitLongWords=True,allowWidows=1)
    return Paragraph(value if markup else escape(value),style)


def table_rows(value):
    if len(value)==2 and value[1] and isinstance(value[1][0],list):
        return [value[0],*value[1]]
    return value


def measurement_table(rows,scale):
    n=len(rows[0])
    if not all(len(r)==n for r in rows):
        raise ValueError("Invalid column count")
    font=(9.7 if n<=5 else (9.25 if n<=7 else 8.9))*scale
    pad=4*scale
    base=[]
    wants=[]
    for j in range(n):
        data_width=max(stringWidth(row[j],"Body",font) for row in rows[1:])
        head_width=stringWidth(rows[0][j],"BodyBold",font*.95)
        base.append(max(35,min(148,data_width+2*pad+2)))
        wants.append(min(132,head_width+2*pad+2))
    if sum(base)>WIDTH:
        raise ValueError("Table exceeds report width")
    spare=WIDTH-sum(base)
    growth=[max(0,w-b) for w,b in zip(wants,base)]
    used=min(spare,sum(growth))
    col=[b + (used*g/sum(growth) if sum(growth) else 0) + (spare-used)/n for b,g in zip(base,growth)]
    text_columns = {0, 1, 2} if rows[0] == ["Metric", "Numerator", "Denominator"] else {0}
    cells=[]
    for i,row in enumerate(rows):
        cells.append([para(v,font*(.95 if i==0 else 1),font*1.37,"BodyBold" if i==0 or j==0 else "Body",
                           TEAL if i==0 else INK,TA_LEFT if j in text_columns else TA_RIGHT) for j,v in enumerate(row)])
    t=Table(cells,colWidths=col,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTNAME",(0,0),(-1,-1),"Body"),
        ("BACKGROUND",(0,0),(-1,0),HexColor(FAINT)),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LINEABOVE",(0,0),(-1,0),1.15,HexColor(TEAL)),("LINEBELOW",(0,0),(-1,-1),.4,HexColor(LINE)),
        ("LEFTPADDING",(0,0),(-1,-1),pad),("RIGHTPADDING",(0,0),(-1,-1),pad),
        ("TOPPADDING",(0,0),(-1,-1),4.6*scale),("BOTTOMPADDING",(0,0),(-1,-1),4.6*scale)
    ]))
    return t


def make_item(role,value,scale,data):
    if role=="table":
        return measurement_table(table_rows(value),scale),2,10
    if role=="chart":
        return value.flowable(WIDTH, scale),3,6
    if role=="figure":
        return RarityFigure(data,scale),4,6
    if role=="call":
        body=para(value,11.2*scale,17.6*scale,"BodyBold",INK)
        item=Table([[body]],colWidths=[WIDTH],hAlign="LEFT")
        item.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"Body"),("BACKGROUND",(0,0),(-1,-1),HexColor(FAINT)),("LINEBEFORE",(0,0),(0,0),2.3,HexColor(TEAL)),
                                  ("LEFTPADDING",(0,0),(0,0),11),("RIGHTPADDING",(0,0),(0,0),11),
                                  ("TOPPADDING",(0,0),(0,0),8*scale),("BOTTOMPADDING",(0,0),(0,0),8*scale)]))
        return item,3,11
    if role=="link":
        label,url=value
        body=f'<a href="{escape(url, quote=True)}" color="{TEAL}">{escape(label)}</a>'
        return para(body,9.2*scale,13*scale,markup=True),0,5
    size,leading,font,color,before,after={
        "title":(23,30,"BodyBold",INK,0,16),
        "p":(11.15,17.5,"Body",INK,0,10),"note":(9,13.4,"Body",MUTED,-2,9),
        "h":(15.4,21,"BodyBold",TEAL,6,5),
    }[role]
    return para(value,size*scale,leading*scale,font,color),before,after


def report_chapters(data):
    return [
        ("1", "Research Questions and Design", [s.questions_page(), search_pages.design_page()]),
        ("2", "HNSW Recovery of Exact Recommendations", [
            search_pages.category_overlap_page(), s.recovery_page(data),
            review_evidence.graph_page(), link_study.observation_page(),
            link_study.intervention_page(), review_sweep.overlap_sweep_page(),
        ]),
        ("3", "Prediction of Future Reviews", [
            quality_pages.methods_page(), quality_pages.popularity_page(),
            quality_pages.cases_page(), quality_pages.history_page(),
        ]),
        ("4", "Search Latency", [
            s.latency_page(data, review_timing.full_cohort_blocks()), review_timing.balanced_page(),
        ]),
        ("5", "Conclusions and Scope", [s.discussion(data)]),
        ("A", "Reproducibility, Team Roles, and References", [s.appendix()]),
    ]


def page_footer(doc, number, total):
    line(doc,L,37,R,37)
    txt(doc,L,22,FOOT,8,MUTED)
    txt(doc,R,22,f"{number} / {total}",8,MUTED,align="right")


def draw_contents(doc, chapters, total):
    doc.bookmarkPage("contents")
    doc.addOutlineEntry("Contents", "contents", level=0)
    txt(doc,L,H-32,HEADER,9,TEAL,"BodyBold")
    txt(doc,R,H-32,REPORT_DATE,9,MUTED,align="right")
    line(doc,L,H-41,R,H-41)
    title_size = min(30, 30 * WIDTH / stringWidth(CONTENTS_TITLE, "BodyBold", 30))
    txt(doc,L,H-98,CONTENTS_TITLE,title_size,INK,"BodyBold")
    txt(doc,L,H-125,CONTENTS_SUBTITLE,13,MUTED)
    txt(doc,L,H-185,"Contents",19,INK,"BodyBold")
    txt(doc,R,H-185,"Page",9,MUTED,align="right")
    line(doc,L,H-197,R,H-197,color=TEAL,width=1.05)

    y = H-225
    page = 2
    for chapter, (label, name, sections) in enumerate(chapters, 1):
        txt(doc,L,y,label,12,TEAL,"BodyBold")
        txt(doc,L+38,y,name,14,INK,"BodyBold")
        doc.linkRect(name, f"chapter-{chapter}", (L,y-5,R,y+14), relative=0)
        if len(sections) == 1:
            txt(doc,R,y,str(page),11,INK,align="right")
            page += 1
        else:
            for section, (title, _) in enumerate(sections, 1):
                y -= 23
                txt(doc,L+38,y,f"{chapter}.{section}",10,MUTED)
                txt(doc,L+72,y,title,11,INK)
                txt(doc,R,y,str(page),11,INK,align="right")
                doc.linkRect(title, f"section-{chapter}-{section}", (L+32,y-5,R,y+13), relative=0)
                page += 1
        y -= 33
    if y+30 < BOTTOM or page != total+1:
        raise ValueError("Check the contents entries and page numbers.")
    page_footer(doc, 1, total)
    doc.showPage()


def build(output_dir):
    data = s.rates()
    chapters = report_chapters(data)
    total = 1 + sum(len(sections) for _, _, sections in chapters)
    glyphs = [FIG_CHARS, HEADER, FOOT, CONTENTS_TITLE, CONTENTS_SUBTITLE, REPORT_DATE, "Contents Chapter Page"]
    for label, name, sections in chapters:
        glyphs.extend([label, name])
        for title, blocks in sections:
            glyphs.append(title)
            for role, value in blocks:
                if role == "table":
                    glyphs.extend(v for row in table_rows(value) for v in row)
                elif role == "link":
                    glyphs.append(value[0])
                elif role == "chart":
                    glyphs.append(value.glyphs())
                elif role != "figure":
                    glyphs.append(value)
    with TemporaryDirectory(dir=output_dir, prefix=".bkms-report-") as temp:
        scratch=Path(temp)
        all_chars=" ".join(glyphs)
        register_fonts(all_chars)
        dst=scratch/"report.pdf"
        doc=Canvas(str(dst),pagesize=A4,pageCompression=1,invariant=1,initialFontName="Body")
        doc.setTitle(TITLE+" | BKMS2 Integrated Experiment Report")
        doc.setAuthor("BKMS2")
        doc.setSubject("Amazon Reviews 2023: accuracy and latency of Exact BPR, HNSW, and popularity by item rarity")
        draw_contents(doc, chapters, total)
        for chapter, (label, name, sections) in enumerate(chapters, 1):
            chapter_title = f"{label}  {name}"
            doc.bookmarkPage(f"chapter-{chapter}")
            doc.addOutlineEntry(chapter_title, f"chapter-{chapter}", level=0)
            for section, (title, blocks) in enumerate(sections, 1):
                heading = title
                if len(sections) > 1:
                    heading = f"{chapter}.{section}  {title}"
                    key = f"section-{chapter}-{section}"
                    doc.bookmarkPage(key)
                    doc.addOutlineEntry(heading, key, level=1)
                txt(doc,L,H-32,chapter_title,10,TEAL,"BodyBold")
                txt(doc,R,H-32,"Contents",9,TEAL,align="right")
                doc.linkRect("Contents", "contents", (R-40,H-38,R,H-19), relative=0)
                line(doc,L,H-41,R,H-41)
                content = [("title",heading), *blocks]
                for scale in (1.08,1.055,1.03,1.0,.98,.95,.92,.90,.88,.86):
                    positioned=[]
                    y=TOP
                    for role,value in content:
                        item,before,after=make_item(role,value,scale,data)
                        _,h=item.wrap(WIDTH,H)
                        y-=before*scale+h
                        positioned.append((item,y))
                        y-=after*scale
                    if y>=BOTTOM:
                        break
                else:
                    raise ValueError(f"Page {doc.getPageNumber()} is too dense ({y=})")
                for item,bottom in positioned:
                    item.drawOn(doc,L,bottom)
                page_footer(doc, doc.getPageNumber(), total)
                doc.showPage()
        doc.save()
        destination = output_dir / FILENAME
        dst.replace(destination)
    return destination
