"""Before modelling: draw calibrated body views and issue the physical fit sheet.

python -B figure.py --out FOLDER --extra 9
No Blender, reference bitmaps, model files or renders are opened.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

import arm_plan
import bodice
import figure_distal
from hand_form import WRIST, digit_plan, LEVELS
from figure_camera import Camera
from figure_view import dressed
from figure_details import STEPS, tailor_card
from figure_structure import construct, joint, INK, RED, TEAL, PENCIL, GUIDE
from foot_plan import EXTRA, PREVIOUS, rails
from paper import Paper, png
from proportions import STANDING, shape

PHASES = [
 ('定尺','地面与视平线','先定脚下的零点。中间的虚线是观察者眼高，不是角色双眼的高度。'),
 ('定尺','站姿动势','连头颈、胸廓中心、骨盆、膝、踝。上下两段不要各自缩放。'),
 ('定尺','颅球与面中线','用同一瞳距定标，画球面经纬，再从鼻根转到颏底。'),
 ('体块','肩盒与髋盒','先找顶面和背面。高于视平线时看到底面，低于视平线时看到顶面。'),
 ('体块','衣身纵弧','白衬从披肩下展开，过胸前再收回腰封。内外两条弧不能混量。'),
 ('关节','肩到肘、肘到腕','在肢段的法平面画环。指向镜头的段显短，端面反而更圆。'),
 ('关节','腿轴与踝','先放膝关节，再偏移小腿最宽处。锁住胫长与足跟。'),
 ('关节','掌盒和五指','从腕向掌弓展开。四指从指蹼量，拇指另有斜轴。'),
 ('关节','足楔与接地','先立脚跟，再放足弓、前掌和脚尖。新长度只沿脚的前方增加。'),
 ('关节','检查肘与腕','肩、肘、腕、掌顺着身体两侧下垂。肘稍靠后，腕与掌回到裙侧，袖褶不牵扯骨轴。'),
 ('衣装','铺出后发','保留中间的透视练习。正、侧画长发时先留住灰头与手腕，逐区撤线。'),
 ('衣装','腰封、裙钟、袜面','腰封盖过白衬的下缘，裙摆遮住上段袜面。两足落在同一地面上。'),
 ('衣装','袖口内衬','先画翻口的背面，别把手掌贴在布料上。'),
 ('衣装','掌根到指尖','让掌根伸入内衬。短线留在指节内弯，指缝按前后遮住。'),
 ('衣装','袖身与白袖前唇','袖身沿前臂轴收褶，接缝高于腕关节。前唇最后盖住手腕。'),
 ('衣装','领与披肩','先填颈影，领口覆盖颈根，白领与铃扣搭在披肩上。'),
 ('面容','耳轮与发根','弯角沿截面分亮暗；近耳从颞部的发束中露出。'),
 ('面容','面颊与睑缘','保留低弧下睑，外眼角拉宽并回圆，颏底留弧。'),
 ('面容','虹膜与十字','目光随头，十字在同一眼球上。侧面没有加宽虹膜。'),
 ('面容','鬓发与外挑','先定近侧发束覆盖的范围，再留眼尾、耳尖与颈侧空隙。'),
 ('面容','银发收锋','沿发流分明暗，长线前重后轻，束腹连接发梢。'),
 ('校核','共轴与足长','读中间的关节线和右侧足长尺。侧视的褶不改变腕心。')
]
FRONT=Camera((242.,637.),1.221)
TURN=Camera((638.,647.),1.18,-28.,4.5,2420.)
SIDE=Camera((1054.,637.),1.221,90.)
VIEWS=(FRONT,TURN,SIDE)
RULE='#d6ccd6'


@lru_cache(maxsize=3)
def _face(style):
    file={'serif':'NotoSerifSC-VF.ttf','sans':'msyh.ttc','numeral':'georgiai.ttf'}[style]
    font=TTFont('C:/Windows/Fonts/'+file,fontNumber=0)
    return font.getGlyphSet(),font.getBestCmap(),font['head'].unitsPerEm


@lru_cache(maxsize=512)
def _glyph(style,char):
    glyphs,cmap,em=_face(style)
    glyph=glyphs[cmap[ord(char)]]
    pen=SVGPathPen(glyphs)
    glyph.draw(pen)
    return pen.getCommands(),glyph.width,em


class Board(Paper):
    """Lettering is a separate key: never counted as brush marks."""
    def __init__(self,phases):
        super().__init__(phases,size=1280,zoom=1.,pivot=(0.,0.))
        self.captions=[]

    def label(self,x,y,text,size=18,tone=INK,align='left',style='sans',start=0):
        letters=[_glyph(style,c) for c in text]
        k=size/letters[0][2]
        span=sum(w for _,w,_ in letters)*k
        x-=span*{'left':0.,'center':.5,'right':1.}[align]
        caption=[f'<g transform="translate({x:.3f} {y}) scale({k:.7f} {-k:.7f})" fill="{tone}">']
        dx=0.
        for path,width,_ in letters:
            if path:
                caption.append(f'<path transform="translate({dx:.1f} 0)" d="{path}"/>')
            dx+=width
        self.captions.append((start,''.join(caption)+'</g>'))

    def svg(self,stage=None,live=False):
        doc=super().svg(stage,live)
        key=''.join(f'<g data-from="{k}">{q}</g>' for k,q in self.captions
                    if live or stage is None or stage>=k)
        return doc[:-6]+key+'</svg>'

    def header(self,title,sub):
        self.label(35,52,title,32,INK,style='serif')
        self.label(1244,50,sub,17,PENCIL,'right')
        self.ink(0,-996,[(35,75),(1244,75)],RULE,1.24,(1.,))
        self.ink(0,-995,[(35,75),(138,75)],RED,3.,(1.,))

    def caption(self,x,i,title):
        self.label(x,108,f'0{i}',20,RED,'right','numeral')
        self.label(x+17,109,title,19,INK)

    def rule(self,step,a,b,tone=RULE,width=1.,dash=None):
        self.ink(step,-950,[a,b],tone,width,(1.,),dash=dash)

    def footnote(self,left,right,start):
        self.rule(0,(36,1207),(1244,1207))
        self.label(36,1246,left,17,PENCIL,start=start)
        self.label(1244,1246,right,17,RED,'right',start=start)


def length_mark(p,view,extra,step,bar,large=False):
    raw=rails(PREVIOUS,previous=True)
    foot=raw[raw[...,2]<=51.]
    y=foot[:,1]
    a,previous=y.max(),y.min()
    b=previous-(extra-PREVIOUS)
    xs=view([[0.,k,0.] for k in (a,previous,b)])[:,0]
    left,old,right=xs
    floor=view([0,0,0])[1]
    for x in (left,right):
        p.ink(step,854,[(x,floor+2),(x,bar+5)],TEAL,1.4,(1.,))
    p.ink(step,854,[(left,bar),(right,bar)],TEAL,1.5,(1.,))
    p.ink(step,855,[(old,bar),(right,bar)],RED,3.6,(1.,))
    if large:
        p.ink(step,855,[(old,floor-128),(old,bar+5)],RED,1.32,(.86,),dash=(5.,5.))
    p.label((left+right)*.5,bar+27,f'{a-b:.2f}',22,TEAL,'center','numeral',step)


def draw(extra):
    p=Board(PHASES)
    p.header('米多岚　／　全身透视','正、侧同尺　　中图视距 2420 格')
    for x,i,title in [(198,1,'正面立绘'),(565,2,'左转 28°　俯视 4.5°'),(996,3,'正侧立绘')]:
        p.caption(x,i,title)
    floor=FRONT([0,0,0])[1]
    p.rule(0,(35,floor+1),(1244,floor+1),GUIDE,1.15)
    for z in (724.,654.,575.,453.,250.,71.):
        y=FRONT([0,0,z])[1]
        p.rule(0,(36,y),(468,y),'#ebe6e9',.94,(4.,6.))
        p.rule(0,(834,y),(1245,y),'#ebe6e9',.94,(4.,6.))
        p.label(1244,y-5,f'{z:g}',15,PENCIL,'right','numeral')
    p.rule(0,(484,TURN.horizon),(817,TURN.horizon),TEAL,.9,(7.,4.))
    p.label(491,TURN.horizon-9,'视平线',16,TEAL)
    for dx in (-90,0,90):
        ground=TURN([[dx,-145.,0.],[dx,153.,0.]])
        p.rule(0,*ground,'#dfd8de',1.)
    for y in (-85.,0.,85.):
        p.rule(0,*TURN([[-98,y,0.],[98,y,0.]]),'#dfd8de',1.)
    for i,view in enumerate(VIEWS):
        construct(p,view,extra,keep=i==1)
    for view in (FRONT,SIDE):
        dressed(p,view,extra)
    # Keep the construction on the mannequin, not over the two clean paintings.
    for mark,name in zip(TURN(arm_plan.JOINTS),('肩','肘','腕','掌')):
        x,y=mark[:2]
        p.ink(21,860,[(x+7,y),(778.,y)],RED,1.,(.18,1.,.6))
        p.label(783,y+6,name,17,RED,start=21)
    length_mark(p,SIDE,extra,21,1169)
    p.footnote('附图　／　红色标出手臂轴与足尖增量，青色为截面和长度尺。刻度为站姿设定格。',
               f'手落在两侧　／　足长 +{extra-PREVIOUS:g}　／　腿长不变',21)
    return p


def plan(extra):
    plain,new=rails(PREVIOUS,previous=True),rails(extra)
    if not np.allclose(plain[:16],new[:16]) or abs(new[...,2].min())>1.e-6:
        raise ArithmeticError('The shin or contact height has moved')
    ref=plain[plain[...,2]<51.,1]
    y=new[new[...,2]<51.,1]
    if not np.isclose(y.max(),ref.max()) or not np.isclose(np.ptp(y)-np.ptp(ref),extra-PREVIOUS):
        raise ArithmeticError('The calibrated heel or extension has moved')
    hand=digit_plan()
    strokes=np.vstack([hand.thumb[None],hand.joints]).reshape(-1,3)
    points=arm_plan.mount_hand(strokes,WRIST)
    finger=shape(np.array(points),'Hands').reshape(5,4,3)
    return dict(schema='midolan.figure/2',finger_axes=finger.tolist(),finger_stations=list(LEVELS),units='2 mm per grid, X right Y back Z up',
                arm=arm_plan.JOINTS.tolist(),binding=arm_plan.BINDING,cuff=arm_plan.HEM,
                eye=STANDING.sheet_eye_z,white_arc=bodice.SAG,foot=dict(extra=extra,
                heel=float(y.max()),toe=float(y.min()),length=float(np.ptp(y)),base=float(np.ptp(ref)),increment=extra-PREVIOUS),
                views=[vars(v) for v in VIEWS])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--extra',type=float,default=EXTRA)
    args=ap.parse_args()
    sheet=plan(args.extra)
    p=draw(args.extra)
    book=p.log('米多岚','全身透视　／　肩、肘、腕与足楔',[857.,395.,368.,192.])
    book['construction']=sheet
    p.export(args.out,'midolan_figure',book,scale=2.)
    inset=Board(STEPS)
    tailor_card(inset,args.extra,length_mark)
    notes=inset.log('米多岚','袖腕与足楔',[669.,916.,561.,281.])
    notes['seconds']=64
    inset.export(args.out,'midolan_details',notes,scale=2.)
    png(p.svg(9),args.out/'midolan_framework.png',p.size,1.5)
    distal=figure_distal.make(Board(figure_distal.STEPS),args.extra)
    notes=distal.log('米多岚','手足透视　／　同一姿态六机位',[478.,791.,330.,170.])
    notes['seconds']=80
    distal.export(args.out,'midolan_distal',notes,scale=2.)
    (args.out/'midolan_plan.json').write_text(json.dumps(sheet,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Figure',len(p.records),[s['count'] for s in book['stages']],sheet['foot'])


if __name__=='__main__':
    main()
