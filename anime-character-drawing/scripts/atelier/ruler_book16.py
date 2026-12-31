"""Draw the standing plate, registered portrait and three moving sheets first.

python -B -X utf8 ruler_book16.py --out FOLDER
"""
import argparse
import json
from pathlib import Path

import ink_paper16
import pattern16 as cut
import ruler_book15
import stride_book15
from figure import PHASES
from figure_camera import Camera
from paper import png
from ruler_book14 import compose, finished


class Board(ink_paper16.Board):
    cut = cut
    head_pens = ink_paper16.HeadPens
    turn_centres = (221.,511.,795.,1085.)


class Costume:
    """Retain the complete under-pattern for v012 -> v014 -> v015 registration."""
    plate_x = 268.
    plate_scale = 1.086
    footnote = '立绘校准　／　地面、腰封、肩线同尺，头部以颏底为锚点。'
    cloth = cut
    locks = staticmethod(cut.locks)
    shirt = staticmethod(cut.fit)

    def __init__(self):
        block=self.block=ruler_book15.Costume()
        self.neck,self.legs,self.skirt=block.neck,cut.stocking(block.legs),cut.skirt()
        self.joints=cut.carriage16.links()[1]
        self.levels=(852.,691.,654.,583.,538.,360.,round(self.skirt[...,2].min()),76.)
        palm,rays=block.hand
        self.hand=cut.hand(palm),[cut.hand(q) for q in rays]
        self.fingers=cut.hand(block.fingers)
        self.portrait,self.ratio=cut.hymme16.portrait,cut.hymme16.HEAD_SCALE

    def ticket(self):
        base=self.block.ticket()
        fields=cut.measurements(base)
        base['cut16']=dict(schema='midolan.ink/16',
                           measurements={key:value.round(6).tolist() for key,value in fields.items()})
        return base


def portrait(costume,yaw=0.):
    page=Board(PHASES)
    camera=Camera((640.,640.),3.98,yaw,height=735.)
    page.portrait_scale=camera.scale
    finished(page,camera,costume)
    return page


def figures():
    page=Board(PHASES)
    page.header('米多岚　／　立绘姿势','合袖与侧首　　同一骨架　　同一地面')
    page.rule(0,(36,1146),(1244,1146))
    for label,x,key in zip(('拢手','侧首'),(322.,902.),cut.cel16.CELS):
        pose=cut.cel16.pose(key)
        yaw,pitch=cut.cel16.VIEWS[key]
        view=Camera((x,1145.),1.162,yaw,pitch,height=0.)
        stride_book15._body(page,view,key,0,pose)
        page.label(x,1184,key+'　／　'+label,21,'#792337','center')
    page.footnote('原画作姿势和比例基准　／　按肩肘腕链分解前后层，双脚投影到同一地面。','一格 = 2 毫米',0)
    return page


def eyelids():
    """An eye-height orthographic chart; compute each state before binding."""
    import numpy as np
    from figure import Board as Pen
    from master import M, frame, ellipse, eyes
    import hymme_lids16 as lids
    import kinetic15
    clock=cut.life16.score()
    page=Pen(PHASES)
    page.header('米多岚　／　眼角与眨眼','正交眼高线　　瞳距 176　　每秒 30 帧')
    def caption(x,y,i,title):
        page.label(x,y,i,20,'#972b45','right','numeral')
        page.label(x+16,y,title,19,'#28202d')
    caption(65,124,'01','待机　／　双眼闭合')
    caption(689,124,'02','比耶　／　单眼闭合')
    band=M.band()

    def record(take,f):
        i=kinetic15.TAKES.index(take)
        return clock[i,f-120*i-1]

    def study(x,y,zoom,take,f,sides):
        data=record(take,f)
        center=0. if len(sides)>1 else 90.
        pen=ink_paper16.HeadPens(page,Camera((0.,0.),1.))
        pen.pivot=np.array((x-center*zoom,y-M.eye_y*zoom))
        pen.zoom=zoom
        rect=np.array([[-170.,-118.],[170.,-118.],[170.,74.],[-170.,74.]])
        if center:
            rect[:,0]=np.clip(rect[:,0],24.,156.)
            rect[:,1]=np.clip(rect[:,1],-61.,60.)
        mask=rect+[0.,M.eye_y]
        pen.fill(34,1,mask,'#fff1f0')
        for sign in sides:
            state=lids.gaze(take,data[:2],data[2 if sign>0 else 3])
            lids._paint(pen,band,sign,frame(band),state,[pen.clip(mask)],True)
        return data[2]

    for x,name,f in ((327.,'Idle',31),(954.,'Peace',306)):
        study(x,359.,1.68,name,f,(-1,1))
        page.label(x,517,'F '+str(f),22,'#792337','center','numeral')
    page.rule(0,(36,549),(1244,549))
    caption(65,592,'03','左眼　／　起、合、停、回')
    for x,f in zip((190.,490.,790.,1090.),(303,305,306,310)):
        b=study(x,740.,2.06,'Peace',f,(1,))
        page.label(x,905,f'F {f}     {b:.0%}',22,'#792337','center','numeral')

    page.rule(0,(36,934),(1244,934))
    caption(65,973,'04','上睑轨迹　／　向下为正')
    active=np.arange(303,313)
    blink=np.array([record('Peace',f)[2] for f in active])
    t=np.array([0.,.5,1.])
    rest=eyes(band,1,t)[0][:,1]-M.eye_y
    shut=lids.meet_line(t)[0]
    X=np.linspace(353.,1183.,len(active))
    for n,v in zip(active,X):
        page.rule(0,(v,969.),(v,1148.),'#e7dee1')
        page.label(v,1180,str(n),18,'#725b66','center','numeral')
    for i,(name,color) in enumerate(zip(('内眼角','上睑中点','外眼角'),('#972b45','#a57738','#1b717e'))):
        Y=1064.+3.*(rest[i]+(shut[i]-rest[i])*blink)
        page.label(49,1034+58*i,name,18,color)
        page.label(284,1034+58*i,f'+ {shut[i]-rest[i]:.2f}',22,color,'right','numeral')
        page.ink(0,1,np.column_stack((X,Y)),color,2.4,(1.,))
        for u,v in zip(X,Y):
            page.fill(0,2,ellipse(u,v,4.,4.,24),color)
    page.footnote('内外眼角和上睑共用闭合进度，另一只眼保持睁开。','比耶　／　F306–307 全闭，F312 重睁',0)
    return page


def draw(out):
    out.mkdir(parents=True,exist_ok=True)
    costume=Costume()
    face=portrait(costume)
    png(face.svg(),out/'midolan_portrait.png',face.size,1.75)
    sheet=compose(costume,'银发与墨衣',board=Board)
    book=sheet.log('米多岚','静姿　／　银发、披肩、垂袖与褶摆',[120.,123.,297.,375.])
    sheet.export(out,'midolan_proportions',book,scale=2.5)
    png(sheet.svg(9),out/'midolan_framework.png',sheet.size,1.75)
    print(f'{len(sheet.records)} marks, {len(book["stages"])} passes',flush=True)
    detail=eyelids()
    png(detail.svg(),out/'midolan_eyelids.png',detail.size,2.)
    poses=figures()
    png(poses.svg(),out/'midolan_cels.png',poses.size,2.5)
    stride_book15.draw(out,board=Board)
    # A failed drawing pass must never issue a partial cut.
    data=json.dumps(costume.ticket(),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (out/'midolan_plan.json').write_text(data+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    draw(parser.parse_args().out)
