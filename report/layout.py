"""Vector artwork and page composition for the course report (US Letter)."""
import os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT=Path(__file__).resolve().parents[1]
TYPE=Path(os.environ.get("PAPER_FONTS","C:/Windows/Fonts"))
for alias,name in [('T','times'),('TB','timesbd'),('TI','timesi'),('TBI','timesbi'),
                   ('S','calibri'),('SB','calibrib'),('SI','calibrii'),('SBI','calibriz')]:
    fm.registerFont(TTFont(alias,str(TYPE/(name+'.ttf'))))
for a in ['T','S']:
    fm.registerFontFamily(a,normal=a,bold=a+'B',italic=a+'I',boldItalic=a+'BI')
ink='#182B3C'
green='#00665D'
dim='#486070'
orange='#AC4225'
light='#E5F2EE'
rule='#C7D6D9'
mist='#F0F4F5'
white='#FFFFFF'
rust='#FBEBE2'
L=55
W=502
R=L+W

class Report:
    def __init__(self,out):
        out.parent.mkdir(exist_ok=True,parents=True)
        self.c=canvas.Canvas(str(out),pagesize=(612,792),invariant=True,pageCompression=True)
        self.c.setTitle("When does routing protect newly learned decisions?")
        self.c.setAuthor("Kevin Yang")
        self.c.setSubject("Sequential reinforcement learning on consumer complaint routing")
        self.i=0
    def box(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,y,w,h,fill=1,stroke=0)
    def dot(self,x,y,r,color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x,y,r,stroke=0,fill=1)
    def line(self,x,y,x2,y2,color=rule,w=.6):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        self.c.line(x,y,x2,y2)
    def t(self,x,y,text,f='S',n=10.5,c=ink,align='l',limit=None):
        s=str(text)
        width=fm.stringWidth(s,f,n)
        if limit and width>limit+.2:raise ValueError(('too wide',s,width,limit))
        self.c.setFont(f,n)
        self.c.setFillColor(HexColor(c))
        {'l':self.c.drawString,'r':self.c.drawRightString,'m':self.c.drawCentredString}[align](x,y,s)
    def p(self,s,n=11.8,lead=15.25,f='T',color=ink,gap=8,x=L,width=W):
        z=Paragraph(s,ParagraphStyle('text',fontName=f,fontSize=n,leading=lead,
                    textColor=HexColor(color),splitLongWords=0,allowWidows=0,allowOrphans=0))
        _,h=z.wrap(width,790)
        self.y-=h
        z.drawOn(self.c,x,self.y)
        self.y-=gap
    def finish(self):
        if self.i:
            print('page',self.i,'bottom',round(self.y,1))
            self.c.showPage()
    def page(self,tag,title=None):
        self.finish()
        self.i+=1
        self.t(L,755,'NYU     /     DEEP LEARNING     /     PROJECT 3','SB',9.4,green)
        self.t(R,755,tag.upper(),'SB',9.4,dim,'r')
        self.line(L,746,R,746,green,1.1)
        self.line(L,43,R,43,rule,.75)
        self.t(L,27,'Kevin Yang     /     Fall 2026','S',9.4,dim)
        self.t(R,27,f'{self.i}   /   7','SB',9.6,green,'r')
        self.c.bookmarkPage('p'+str(self.i))
        self.c.addOutlineEntry(title or tag,'p'+str(self.i))
        self.y=730
        if title:self.p(title,22.2,25.6,'TB',ink,13)
    def sub(self,s):
        self.y-=3
        self.p(s,14.4,17,'SB',green,5)
    def caption(self,s):
        self.p(s,10.4,13.05,'S',dim,11)
    def callout(self,s):
        self.y-=3
        y=self.y
        p=Paragraph(s,ParagraphStyle('box',fontName='S',fontSize=11.7,leading=14.7,textColor=HexColor(ink)))
        _,h=p.wrap(W-26,400)
        self.box(L,y-h-17,W,h+17,light)
        self.box(L,y-h-17,2.7,h+17,green)
        p.drawOn(self.c,L+13,y-h-7)
        self.y-=h+28
    def tab(self,head,rows,widths,em=(),split=(),step=20,body=10.8):
        assert sum(widths)==W
        self.box(L,self.y-step,W,step,ink)
        for i,row in enumerate([head]+list(rows)):
            if i and i in em:self.box(L,self.y-step,W,step,light)
            elif i and i%2==0:self.box(L,self.y-step,W,step,mist)
            if i in split:self.line(L,self.y,R,self.y,green,.85)
            x=L
            for j,(text,w) in enumerate(zip(row,widths)):
                if i==0:f,sz,col='SB',min(body,10.2),white
                else:f,sz,col=('SB' if i in em else 'S'),body,(green if i in em else ink)
                self.t(x+7 if j==0 else x+w-7,self.y-step/2-sz*.32,text,f,sz,col,'l' if j==0 else 'r',w-11)
                x+=w
            self.y-=step
        self.line(L,self.y,R,self.y)
        self.y-=7
    def end(self):
        self.finish()
        assert self.i==7
        self.c.save()
