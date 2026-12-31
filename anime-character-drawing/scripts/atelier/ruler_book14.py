"""Complete the standing mathematical drawing first, then issue a cut ticket.

python -B ruler_book14.py --out FOLDER
No mesh, raster reference, rig or completed camera is read here.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import blouse14
import bodice
import drape14
import figure
import figure_hand
import figure_leg
import figure_shirt
import figure_sleeve
import figure_view
from figure_camera import Camera
from figure_structure import construct, INK, RED, TEAL, PENCIL, GUIDE
from fit_book14 import _glove, _near, _pleats, _station
from foot_plan import EXTRA, rails
from master import ellipse, spline
from paper import png
from profile_ink import envelope
from proportions import shape
import ruler14 as R


class Pattern:
    cloth = blouse14
    locks = neck = None
    portrait = staticmethod(R.portrait)
    shirt = staticmethod(blouse14.fit)
    ratio = R.HEAD_SCALE

    def __init__(self):
        palm, rays, axes = _glove(True)
        self.hand = (R.carry(palm,'Hands'), [R.carry(q,'Hands') for q in rays])
        self.fingers = R.carry(axes,'Hands')
        self.joints = R.links()[1]
        self.legs = R.legs(rails(EXTRA))
        self.skirt = drape14.design()
        self.panels = self.shirt(np.stack([shape(bodice.section(z),'Torso')
                                           for z in bodice.levels()]))

    def ticket(self):
        source = figure.plan(EXTRA)
        a = source['foot']
        span = float(np.diff(_station(self.legs,a['heel']-.70*a['length']))[0])
        if abs(span-33.29)>.01:
            raise ValueError('The approved ball breadth changed')
        # A measured control surface, not a fingerprint or a second model.
        # The actual fit checks each field before moving a vertex.
        picks = self.legs[::4,::12]
        source['pattern'] = dict(schema='midolan.cut/14',
            plate='midolan_proportions', sheet=R.SHEET, foot_width_70=span,
            scale=self.ratio, pivot=R.PIVOT.tolist(), fingers=self.fingers.tolist(),
            arm=self.joints.tolist(), rotations=R.ARM_ANGLES.tolist(),
            skirt=self.skirt.tolist(), panels=self.panels.tolist(), leg_lines=picks.tolist())
        return source


class _Sleeve:
    def __init__(self, lens, cut):
        self.lens=lens
        self.sleeve=getattr(cut.cloth,'sleeve',None)
        self.scale,self.yaw,self.pitch=lens.scale,lens.yaw,lens.pitch

    def __call__(self, q):
        # The common seam is entirely on the rigid forearm.
        q=R.carry(q,'Sleeves')
        return self.lens(self.sleeve(q) if self.sleeve else q)


class _Ink:
    """Use the same clothing strokes at a different layer of the full figure."""
    def __init__(self,p):
        self.page=p

    def __getattr__(self,name):
        return getattr(self.page,name)

    def ink(self,stage,layer,*args,**kwargs):
        self.page.ink(11,layer-150,*args,**kwargs)

    def fill(self,stage,layer,*args,**kwargs):
        self.page.fill(11,layer-150,*args,**kwargs)


def dress(p, lens, skirt):
    q=lens(skirt)
    front=[_near(row) for row in q]
    left,right=(np.array([row[j] for row in front]) for j in (0,-1))
    last=drape14.HEM
    lp,rp=left[5:last+1],right[5:last+1]
    lip=front[last]
    # Round the two tangent runs independently: the lip is narrower than
    # the greatest span and is not a straight segment beneath the character.
    hem=np.vstack([spline(lp,100),lip[1:-1],spline(rp[::-1],100)])
    wool=np.vstack([front[5],hem[::-1]])
    mask=p.clip(wool)
    p.fill(11,-141,wool,p.wash(front[5].mean(0),lip.mean(0),
            [(0.,'#1d1921'),(.44,'#332e36'),(1.,'#26222c')]))
    _pleats(_Ink(p),q,lens,mask)
    p.ink(11,-136,hem,'#211b26',1.8,(.63,.92,.81,.97,.72))
    belt=np.vstack([front[1],right[2:6],front[5][::-1],left[4:0:-1]])
    p.fill(11,-135,belt,p.wash(left[3],right[3],[(0.,'#1a1721'),(.63,'#39343c'),(1.,'#16141b')]))
    p.ink(11,-134,belt,'#211b27',1.7,(1.,))
    p.ink(11,-133,front[4],'#b198ae',1.12,(.1,.86,.42,.26))
    if not lens.yaw or hasattr(p,'held_linen'):
        for j in (-6,6):
            for t in (.26,.69):
                pt=(1.-t)*q[2,j,:2]+t*q[4,j,:2]
                p.fill(11,-132,ellipse(*pt,3.07,3.15,21),'#14121c')
                p.ink(11,-131,ellipse(*pt,1.83,1.93,21),'#ded2da',1.0,(.33,.88,.23))


def finished(p,lens,cut):
    for side in sorted((-1,1),key=lambda s:lens([s*55.,0.,510.])[2]):
        if side*lens.yaw>0.:
            continue
        figure_leg.draw(p,lens,side,11,-190+side*4,pattern=cut.legs)
        arm=_Sleeve(lens,cut)
        figure_sleeve.draw_lining(p,arm,side,12,-120)
        figure_hand.draw(p,lens,side,13,-110,pattern=cut.hand)
        figure_sleeve.draw(p,arm,side,14,-100)
    figure_shirt.draw(p,lens,0,11,-149,cut=cut.cloth)
    dress(p,lens,cut.skirt)
    a=np.linspace(0.,2*np.pi,37)
    neck=lens(cut.neck if cut.neck is not None else np.array([np.stack((r*np.sin(a),y-r*np.cos(a),np.full_like(a,z)),1)
              for z,r,y in ((712,16,0),(681,13,1),(662,14,-1))]))
    n=envelope(neck)
    p.fill(15,-152,n,p.wash(np.mean(neck[0,:,:2],0),np.mean(neck[-1,:,:2],0),
                       [(0.,'#efcdd0'),(.72,'#fbe9e6'),(1.,'#fff5f1')]))
    p.ink(15,-151,n,'#774750',1.08)
    figure_shirt.draw_collar(p,lens,0,15,-88,fit=cut.cloth.cape)
    figure_view.draw_head(p,lens,ruler=R,locks=cut.locks)


def compose(cut,title='全身定尺',*,board=figure.Board):
    scale=getattr(cut,'plate_scale',1.218)
    centre=getattr(cut,'plate_x',239.)
    front=Camera((centre,638.),scale,pitch=3.5)
    turn=Camera((640.,643.),1.16,-29.,4.,2420.)
    side=Camera((1080.,638.),scale,90.,3.5)
    phases=list(figure.PHASES)
    phases[8]=('关节','踝与足弓','固定原足长和前掌截宽。按足背和承重面之间的厚度，收上脚踝，画出连续弓线。')
    phases[11]=('衣装','白衬、腰封与软褶','白衬环绕至袖下。扣面垂直于当地法线，腰线自然接入垂褶。')
    phases[-1]=('校核','定尺与接缝','含发头高、不含角；同高对齐胸廓、黑色腰封、自由裙边和落地线。')
    p=board(phases)
    p.header('米多岚　／　'+title,'正侧共尺　俯视 3.5°　　中图视距 2420 格')
    for x,i,title in [(184,1,'正面　／　体态'),(546,2,'左转 29°　俯视 4°'),(968,3,'正侧　／　重心')]:
        p.caption(x,i,title)
    floor=front([0.,0.,0.])[1]+3.
    p.rule(0,(35,floor+1),(1244,floor+1),GUIDE,1.15)
    for z in getattr(cut,'levels',(819.,691.,654.,583.,542.,359.,253.,76.)):
        y=front([0.,0.,z])[1]
        for a,b in ((36,448),(851,1244)):
            p.rule(0,(a,y),(b,y),'#e5e1e6',.95,(3.,5.4))
        p.label(1244,y-4,f'{z:g}',14,PENCIL,'right','numeral')
    p.rule(0,(473,turn.horizon),(813,turn.horizon),TEAL,1.04,(6.,4.))
    p.label(481,turn.horizon-7,'视平线',15,TEAL)
    for x in (-90,0,90):
        p.rule(0,*turn([[x,-145.,0.],[x,153.,0.]]),'#dfd8de',1.)
    for y in (-84,0,84):
        p.rule(0,*turn([[-98.,y,0.],[98.,y,0.]]),'#dfd8de',1.)
    for lens in (front,turn,side):
        construct(p,lens,EXTRA,keep=lens is turn,pattern=cut)
    for lens in (front,side):
        finished(p,lens,cut)
    for mark,name in zip(turn(cut.joints),('肩','肘','腕','掌')):
        x,y=mark[:2]
        p.ink(21,860,[(x+7,y),(784.,y)],RED,1.,(.18,1.,.6))
        p.label(790,y+6,name,17,RED,start=21)
    p.label(centre,1188,'肩轴 95.20　／　腕心在两侧',16,TEAL,'center',start=21)
    p.label(640,1188,'胸廓、骨盆、膝踝共用竖尺',16,TEAL,'center',start=21)
    p.label(1040,1188,'足长 86.55　／　前掌 33.29',16,TEAL,'center',start=21)
    p.footnote(getattr(cut,'footnote','站姿定尺　／　含发不含角　　水平虚线为四视图原设高度，红线为骨轴。'),'一格 = 2 毫米',21)
    return p


def main(out, proof):
    out.mkdir(parents=True,exist_ok=True)
    cut=Pattern()
    page=compose(cut)
    book=page.log('米多岚','全身定尺　／　从胸廓到腰封与褶摆',[41.,320.,397.,515.])
    ticket=cut.ticket()
    if proof:
        png(page.svg(),out/'study.png',page.size,1.32)
    else:
        page.export(out,'midolan_proportions',book,scale=2.)
        png(page.svg(9),out/'midolan_framework.png',page.size,1.5)
    (out/'midolan_plan.json').write_text(json.dumps(ticket,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Pressure marks',len(page.records),' / arcs',book['stages'][-1]['count'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--proof',action='store_true')
    args=parser.parse_args()
    main(args.out,args.proof)
