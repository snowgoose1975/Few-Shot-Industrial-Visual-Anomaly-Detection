from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from pathlib import Path
import math

OUT = Path(__file__).resolve().parent / 'pipeline.pdf'
# 7.0 x 2.55 in, to span both manuscript columns.
W, H = 504, 183.6
NAVY = HexColor('#18324A')
BLUE = HexColor('#2D6A9F')
OCHRE = HexColor('#A96C13')
TEAL = HexColor('#167D78')
RED = HexColor('#B44F47')
TEXT = HexColor('#253744')
MUTED = HexColor('#5E6D77')
RULE = HexColor('#CAD3D9')

c = canvas.Canvas(str(OUT), pagesize=(W,H), pageCompression=1)
c.translate(0, -18)
c.setTitle('AnomalyDINO inference and adaptive-resolution routing')
c.setAuthor('AIAA3201 project figure')

# Compact heading and route legend.
c.setFillColor(NAVY); c.setFont('Helvetica-Bold', 11.2)
c.drawString(12, 186, 'Adaptive resolution routing')
c.setFillColor(MUTED); c.setFont('Helvetica', 8.7)
c.drawString(12, 174, 'One frozen DINOv2 backbone at 224, 448, and 896 pixels')
# legend
c.setStrokeColor(BLUE); c.setLineWidth(2.0); c.line(12,162,29,162)
c.setFillColor(TEXT); c.setFont('Helvetica',8.0); c.drawString(33,159.4,'448 score / map path')
c.setStrokeColor(OCHRE); c.setLineWidth(1.25); c.setDash(3,2.2); c.line(145,162,162,162); c.setDash()
c.setFillColor(TEXT); c.setFont('Helvetica',8.0); c.drawString(166,159.4,'candidate control')
c.setStrokeColor(TEAL); c.setLineWidth(1.8); c.line(286,162,303,162)
c.setFillColor(TEXT); c.setFont('Helvetica',8.0); c.drawString(307,159.4,'bank update and feedback')

# Group rules and stage labels.
stages=[(12,132,'A  INITIAL PASS'),(157,371,'B  ADMISSION + RESCORING'),(379,492,'C  FINAL MAP ROUTE')]
for x0,x1,label in stages:
    c.setStrokeColor(RULE); c.setLineWidth(.65); c.line(x0,140,x1,140)
    c.setFillColor(NAVY); c.setFont('Helvetica-Bold',8.8); c.drawString(x0,142,label)

# Card styling: restrained white cards, colored top rule, no decorative backgrounds.
def card(x,y,w,h,head,body,accent,head_size=9.1,body_size=8.25):
    c.setFillColor(white); c.setStrokeColor(HexColor('#AEBBC3')); c.setLineWidth(.75)
    c.roundRect(x,y,w,h,3.2,fill=1,stroke=1)
    c.setStrokeColor(accent); c.setLineWidth(2.0); c.line(x+4,y+h-2,x+w-4,y+h-2)
    c.setFillColor(accent); c.setFont('Helvetica-Bold',head_size); c.drawCentredString(x+w/2,y+h-14,head)
    c.setFillColor(TEXT); c.setFont('Helvetica',body_size)
    if isinstance(body,str): body=[body]
    if len(body)==1:
        c.drawCentredString(x+w/2,y+8,body[0])
    else:
        c.drawCentredString(x+w/2,y+17,body[0])
        c.drawCentredString(x+w/2,y+7,body[1])

def arrow(points,color,width=1.8,dash=None,head=5):
    c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(width)
    if dash: c.setDash(*dash)
    p=c.beginPath(); p.moveTo(*points[0])
    for pt in points[1:]: p.lineTo(*pt)
    c.drawPath(p,stroke=1,fill=0); c.setDash()
    x1,y1=points[-2]; x2,y2=points[-1]; a=math.atan2(y2-y1,x2-x1)
    p1=(x2-head*math.cos(a-math.pi/6), y2-head*math.sin(a-math.pi/6))
    p2=(x2-head*math.cos(a+math.pi/6), y2-head*math.sin(a+math.pi/6))
    q=c.beginPath(); q.moveTo(x2,y2); q.lineTo(*p1); q.lineTo(*p2); q.close()
    c.drawPath(q,stroke=0,fill=1)

# Direct, uninterrupted 448 trunk: A -> B -> C.
card(12,96,120,39,'INITIAL 448 SCORE',['score batch; cache maps', 'and 448 patch keys'],BLUE,9.2,9.0)
card(166,96,194,39,'LATEST 448 SCORES',['keep admitted scores fixed',
    'rescore the remaining images'],BLUE,9.3,9.0)
card(386,96,106,39,'FINAL 448 ALARM',['NG if score > threshold'],NAVY,9.0,8.5)
arrow([(132,115.5),(166,115.5)],BLUE,2.2)
arrow([(360,115.5),(386,115.5)],BLUE,2.2)

# Candidate-only screening branch and growing 448 bank update.
# Branch from latest 448 score into the gate; main 448 trunk remains intact.
arrow([(211,96),(211,83)],OCHRE,1.25,(3,2.2))
c.setFillColor(OCHRE); c.setFont('Helvetica-Bold',8.1); c.drawString(216,88,'Low-score candidates')
card(166,48,96,34,'224 FROZEN GATE',['fixed reference bank'],OCHRE,8.3,9.0)
card(274,48,96,34,'GROW 448 BANK',['add cached 448 keys'],TEAL,8.3,9.0)
# Gate admission transfers cached 448 vectors, never 224 vectors.
arrow([(262,65),(274,65)],TEAL,1.8)
# Updated bank causes only the remaining images to be rescored at 448.
arrow([(322,82),(322,88),(310,88),(310,96)],TEAL,1.8)
c.setFillColor(TEAL); c.setFont('Helvetica',7.6); c.drawString(326,88.5,'remaining set')
# When screening admits nobody (or rounds end), the uninterrupted trunk uses latest scores.
# Loop cap sits beside the lower admission lane.
c.setStrokeColor(OCHRE); c.setLineWidth(.75); c.line(157,42,371,42)
c.setFillColor(MUTED); c.setFont('Helvetica',8.0)
c.drawCentredString(264,31,'Up to three admission rounds. Once the loop stops, keep the latest 448 scores.')

# Final alarm has two distinct map outputs. 896 is computed only for NG and replaces 448.
# Branch arrows terminate beside their explicit text labels.
for x, color, label, first, second in (
    (409, RED, 'NG', '896 replaces', 'the 448 map'),
    (469, BLUE, 'OK', 'Keep the', '448 map'),
):
    arrow([(x,96),(x,82)], color, 1.55)
    c.setFillColor(color); c.setFont('Helvetica-Bold', 9.0)
    c.drawCentredString(x, 70, label)
    c.setFillColor(TEXT); c.setFont('Helvetica', 8.3)
    c.drawCentredString(x, 59, first)
    c.drawCentredString(x, 49, second)

c.showPage(); c.save()
print(OUT)
