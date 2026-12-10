"""Re-layout the archived manuscript figures using 10-point vector labels."""
import csv
from pathlib import Path
import subprocess

import pypdfium2 as pdfium
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCHIVE = 'bbdf18c9e1132f49bed71f033df414c67bf7834b'
WIDTH = 504


def archive_image(name):
    data = subprocess.check_output(['git', 'show', f'{ARCHIVE}:paper/figures/{name}.pdf'], cwd=REPO)
    return pdfium.PdfDocument(data)[0].render(scale=2).to_pil()


def panel(c, image, bounds, x, y, width, height):
    cropped = image.crop(bounds)
    factor = min(width/cropped.width, height/cropped.height)
    w, h = cropped.width*factor, cropped.height*factor
    c.drawImage(ImageReader(cropped), x+(width-w)/2, y+(height-h)/2, w, h)


def cases(name, columns, names, bounds, bar=None):
    src = archive_image(name)
    height = 340 if bar else 310
    c = canvas.Canvas(str(HERE/f'{name}.pdf'), pagesize=(WIDTH, height))
    centers = (125, 230, 335, 440)
    c.setFont('Helvetica-Bold', 10)
    for x, label in zip(centers, columns):
        c.drawCentredString(x, height-14, label)
    for i, ((label, kind), row) in enumerate(zip(names, bounds)):
        y = height-90-70*i
        c.setFont('Helvetica-Bold', 10)
        c.drawString(6, y+36, label)
        c.setFont('Helvetica', 10)
        c.drawString(6, y+22, kind)
        for x, rect in zip(centers, row):
            panel(c, src, rect, x-46, y, 92, 65)
    if bar:
        x, y = 220, 12
        c.drawImage(ImageReader(src.crop(bar)), x, y, 145, 7)
        c.setFont('Helvetica', 10)
        c.drawRightString(x-5, y, '0')
        c.drawString(x+150, y, '0.617')
    c.save()


def capacity():
    with (REPO/'reports/part3/capacity_comparison.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['shot']=='1' and r['variant']=='routed']
    c = canvas.Canvas(str(HERE/'capacity.pdf'), pagesize=(504, 157))
    for x0, title, key, color in [(45,'False-positive rate','I_FPR_fixed','#225782'),
                                   (297,'Recall','I_recall_fixed','#167D78')]:
        ymin, ymax = (0,50) if key=='I_FPR_fixed' else (60,100)
        left, right, bottom, top = x0, x0+171, 42, 123
        to_y = lambda v: bottom+(v-ymin)/(ymax-ymin)*(top-bottom)
        c.setFont('Helvetica-Bold', 10)
        c.drawCentredString((left+right)/2, 141, title+' (%)')
        c.setFont('Helvetica', 10)
        for v in range(ymin,ymax+1,10):
            y = to_y(v)
            c.setStrokeColor('#D8DEE4')
            c.line(left,y,right,y)
            c.drawRightString(left-6,y-3,str(v))
        pts = []
        for i,r in enumerate(rows):
            x = left+9+i*(right-left-18)/4
            value, sd = [100*float(r[f'{key}_{n}']) for n in ('mean','sd')]
            y, lo, hi = to_y(value), to_y(max(ymin,value-sd)), to_y(min(ymax,value+sd))
            c.drawCentredString(x,bottom-14,r['cap_per_round'])
            c.setStrokeColor(color)
            c.line(x,lo,x,hi)
            c.line(x-3,lo,x+3,lo)
            c.line(x-3,hi,x+3,hi)
            pts.append((x,y))
        for a,b in zip(pts,pts[1:]):
            c.line(*a,*b)
        c.setFillColor(color)
        for x,y in pts:
            c.circle(x,y,2.6,stroke=0,fill=1)
        c.setFillColor('black')
    c.setFont('Helvetica',10)
    c.drawCentredString(252, 8, 'Maximum admitted images per category per round')
    c.save()


if __name__=='__main__':
    cases('routed_cases', ('Input','Ground truth','448 map','896 map'),
          [('Candle','090 · NG'),('Cashew','034 · NG'),('Chewinggum','060 · NG'),('Pipe fryum','166 · FP')],
          [[(x,y,a,y+136) for x,a in xs] for y,xs in [
              (79,[(74,219),(328,473),(583,728),(837,982)]),
              (249,[(74,219),(328,473),(583,728),(837,982)]),
              (420,[(65,228),(319,482),(574,737),(828,991)]),
              (590,[(69,223),(323,478),(578,733),(832,987)])]], (124,749,531,759))
    cases('qualitative', ('Input','Ground truth','Anomaly map','Binary mask'),
          [('Candle','0306 · FP'),('Capsules','034 · FN'),('Cashew','054 · FN'),('Pipe fryum','013 · FP')],
          [[(x,y,a,b) for (x,a),(y,b) in zip(xs,ys)] for xs,ys in [
              ([(161,352),(387,578),(613,786),(839,1030)],[(265,438),(265,438),(273,431),(265,438)]),
              ([(161,348),(389,576),(616,785),(844,1030)],[(590,714),(590,714),(596,709),(590,714)]),
              ([(161,348),(389,576),(616,785),(844,1030)],[(868,1040),(868,1040),(877,1031),(868,1040)]),
              ([(161,352),(387,578),(613,786),(839,1030)],[(1170,1338),(1170,1338),(1178,1330),(1170,1338)])]])
    capacity()
