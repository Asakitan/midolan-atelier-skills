"""Paper measurements before the mesh: joint line, cloth and heel-to-toe change."""
import numpy as np

import arm_plan
from figure_structure import INK, TEAL, RED, PENCIL, GUIDE, joint, edge
from figure_camera import Camera
from figure_view import arm
from figure_leg import draw as leg, _outline
from foot_plan import PREVIOUS, rails
from sleeve import panels
from proportions import shape

STEPS=[
 ('量尺','共用足线','正侧两条袖子使用相同尺度。以肩为起点，先标出肘、腕和掌。'),
 ('骨轴','沿肘、腕转折','肩到肘、肘到腕、腕到掌各一根骨。袖口的束线不是腕的位置。'),
 ('骨轴','在法平面画截面','沿臂轴传递同一横轴，避免腕部自己转一圈。'),
 ('袖口','里衬','从下缘折回一小段距离。先画手后方的那半圈。'),
 ('袖口','腕与手','按指节段长落笔。弯曲处压暗，让拇指根与掌连起来。'),
 ('衣褶','袖口前缘','黑白两块共用束带，白色前唇盖手。检查褶峰，轴线不跟着折。'),
 ('衣褶','叠合检查','左边把中心线透到画面上，右边保留成衣轮廓。'),
 ('足楔','后跟、跖线与足尖','让脚跟和前掌同时落地，只沿向前的方向延长。'),
 ('足楔','对照脚背和足长','红色虚线是原来的轮廓。保留脚跟与胫高，降低脚背、抬起内弓，再把前缘送远。'),
 ('校核','确认袖腕、足长','保持腿轴、踝高和裙长。两条尺寸均按侧面的实际水平距离读取。')
]


class Inset:
    """Clip an enlarged construction to its own paper window."""
    def __init__(self,p,left,top,right,bottom):
        self.p=p
        self.box=np.array([left,top,right,bottom])
        self.cut=p.clip([[left,top],[right,top],[right,bottom],[left,bottom]])

    def _mark(self,fn,step,layer,points,*args,clip=None,**kw):
        q=np.asarray(points)[:,:2]
        if (q.max(0)<self.box[:2]).any() or (q.min(0)>self.box[2:]).any():
            return
        clips=[self.cut]
        if clip:
            clips.extend([clip] if isinstance(clip,str) else clip)
        fn(step,layer,points,*args,clip=clips,**kw)

    def fill(self,*args,**kw):
        self._mark(self.p.fill,*args,**kw)

    def ink(self,*args,**kw):
        self._mark(self.p.ink,*args,**kw)

    def __getattr__(self,name):
        return getattr(self.p,name)


def tailor_card(p,extra,length_mark):
    p.header('米多岚　／　袖腕与足楔','正侧同尺　·　手部斜视　·　足部侧投影')
    p.caption(108,1,'袖轴')
    p.caption(393,2,'成衣')
    p.caption(856,3,'袖缘与手掌')
    p.rule(0,(615,95),(615,1180))
    p.rule(0,(645,672),(1243,672))
    p.label(856,711,'04',20,RED,'right','numeral')
    p.label(873,712,'足长改线',19)
    A=Camera((181.,612.),2.76,90.,height=505.)
    B=Camera((462.,612.),2.76,90.,height=505.)
    side=-1
    joints=arm_plan.JOINTS*[side,1.,1.]
    lines=A(joints)
    for row in (*joints,arm_plan.spine(arm_plan.BINDING)[0]):
        y=A(row)[1]
        p.rule(0,(40,y),(574,y),'#e3dce4',1.,(6.,4.))
    for view in (A,B):
        p.ink(1,-40,view(joints),RED,2.2,(.85,1.,1.,.84),until=4)
        for point in view(joints):
            joint(p,1,-37,point,7.,RED,until=4)
        for rows,_,_ in panels():
            xyz=shape(rows.reshape(-1,3),'Cuffs').reshape(rows.shape)*[side,1.,1.]
            for ring in xyz[::3]:
                edge(p,2,-32,view(np.vstack([ring,ring[0]])),TEAL,1.3)
        arm(p,view,side,3,0)
    p.ink(6,105,lines,'#fffef8',4.2,(1.,),alpha=.86)
    p.ink(6,106,lines,RED,2.25,(1.,))
    for name,point in zip(['肩','肘','腕','掌'],lines):
        x,y=point[:2]
        p.ink(6,107,[(51.,y),(x,y)],RED,1.,(.97,.7,.52))
        p.label(35,y+6,name,20,RED,'center',start=6)
        joint(p,6,108,point,7.,RED)
    ring=panels()[0][0][-1]
    seam=A(shape(np.vstack([ring,ring[0]]),'Sleeves')*[side,1.,1.])
    edge(p,6,110,seam,TEAL,2.55)
    p.label(43,738,'束带',17,TEAL,start=6)
    p.label(315,1133,'束带高 453　　腕高 432　　袖缘中心高 407',18,INK,'center',start=6)
    p.label(315,1172,'同轴收束，手掌从白袖内衬中伸出。',17,PENCIL,'center',start=6)
    # A mild finite camera: the cut at the top is the paper margin only.
    k=Camera((675.,357.),3.86,-48.,4.,1740.,416.)
    clip=Inset(p,644,139,1240,648)
    arm(clip,k,1,3,180)
    # Orthographic side profile: heel-anchored, no independent axis scales.
    v=Camera((873.,1110.),6.25,90.,height=0.)
    clip=Inset(p,638,744,1248,1188)
    raw=rails(PREVIOUS,previous=True)*[side,1.,1.]
    foot=raw[raw[...,2]<51.]
    lo,hi=foot[:,1].min(),foot[:,1].max()
    q=v([[0.,hi,0.],[0.,hi,19.],[0.,14.,44.],[0.,-1.,38.],
         [0.,lo-(extra-PREVIOUS)+4.,15.],[0.,lo-(extra-PREVIOUS),1.],[0.,hi,0.]])
    p.fill(7,267,q,'#f1edf3',until=7)
    p.ink(7,268,q,TEAL,1.62,(1.,),until=7)
    p.ink(7,269,q[[0,3,5]],RED,1.52,(.65,1.,.4),until=7)
    leg(clip,v,side,8,270,extra=extra)
    original=_outline(v(raw))
    mark=original[:,0]>v([0.,5.,0.])[0]
    for ii in np.split(np.arange(len(mark)),np.flatnonzero(np.diff(mark))+1):
        if mark[ii[0]] and len(ii)>1:
            clip.ink(8,290,original[ii],RED,2.52,(1.,),dash=(6.,4.))
    p.rule(0,(652,1111),(1247,1111),GUIDE)
    length_mark(p,v,extra,9,1143,large=True)
    p.label(1224,826,f'+{extra-PREVIOUS:.2f}',37,RED,'right','numeral',9)
    p.label(1224,860,'沿足尖方向',18,PENCIL,'right',start=9)
    p.label(1224,896,'原长  '+f'{hi-lo:.2f}',17,PENCIL,'right',start=9)
    p.footnote('红线　／　前臂轴与原足尖　　青线　／　束带与新足长','以脚跟为基准　·　原设定格',9)
