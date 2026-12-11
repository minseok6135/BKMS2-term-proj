"""Draw category-level measured held-out latency / rare-recall curves."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reportlab.lib import colors
from reportlab.pdfgen.canvas import Canvas

def main():
    out = Path("data/hybrid_path_latency")
    data = defaultdict(list)
    with (out/"test_curves.csv").open() as f:
        for r in csv.DictReader(f):
            data[r["category"],r["arm"],int(r["ef"])].append(
                (float(r["p50_ms"]),100*int(r["rare_count"])/int(r["rare_slots"])))
    labels = {"base":("Baseline","#555B62"), "review":("Reviewers","#BB5C18"),
              "text":("Text","#167E86"), "both":("Both","#64449A")}
    c = Canvas(str(out/"latency_recovery.pdf"),pagesize=(760,585), invariant=1)
    c.setTitle("Search Time and Rare-Item Recovery Against Exact")
    c.setFont("Helvetica-Bold",19)
    c.drawString(37,550,"Search Time and Rare-Item Recovery Against Exact")
    c.setFont("Helvetica",10)
    c.drawString(38,528,"Each point averages three seeds at one search width, using 480 test users per category and seed.")
    for k,(name,color) in enumerate(labels.values()):
        x=39+k*110
        c.setStrokeColor(colors.HexColor(color)); c.setLineWidth(2); c.line(x,503,x+22,503)
        c.drawString(x+29,500,name)
    cats = ["Health_and_Household","Toys_and_Games","Patio_Lawn_and_Garden","Arts_Crafts_and_Sewing"]
    for j,cat in enumerate(cats):
        x0,y0 = 62+(j%2)*370, 315-(j//2)*209
        w,h = 288,133
        ranges = {}
        for arm in labels:
            subset = sorted((k[2],v) for k,v in data.items() if k[:2]==(cat,arm))
            ranges[arm] = [(mean(x for x,y in v),mean(y for x,y in v)) for _,v in subset]
        xmax = max(t for series in ranges.values() for t,y in series)*1.02
        c.setFont("Helvetica-Bold",12); c.drawString(x0,y0+h+15,cat.replace("_"," "))
        for pct in (0,25,50,75,100):
            y=y0+pct*h/100
            c.setLineWidth(.4); c.setStrokeColor(colors.HexColor("#D5D8DB")); c.line(x0,y,x0+w,y)
            c.setFont("Helvetica",8); c.drawRightString(x0-6,y-3,str(pct)+"%")
        c.setFont("Helvetica",8)
        for t in range(5):
            c.drawCentredString(x0+w*t/4,y0-12,f"{xmax*t/4:.2f}")
        c.drawCentredString(x0+w/2,y0-26,"Median search time (ms)")
        for arm,series in ranges.items():
            color=colors.HexColor(labels[arm][1]); c.setStrokeColor(color); c.setFillColor(color)
            last=None
            for t,y in series:
                p=(x0+w*t/xmax,y0+h*y/100)
                if last:
                    c.setLineWidth(1.5); c.line(*last,*p)
                c.circle(*p,1.8,stroke=0,fill=1)
                last=p
        c.setFillColor(colors.black)
    c.setFont("Helvetica",9); c.drawString(39,38,"Query scores and Exact lists are fixed across graphs. The horizontal scale varies by category.")
    c.save()

if __name__=="__main__":
    main()
