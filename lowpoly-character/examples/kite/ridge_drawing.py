"""Kite-specific paper test of geometry controls, before issuing either mesh."""
from PIL import Image, ImageDraw
import numpy as np
from plates import text, PAPER, TEAL, RED, INK
from charfit.axis_outline import Sections
from reproject import neutral

FAINT='#D7D2CD'
GOLD='#93662D'


def draw(folder,study,field,p,basis,stages,bad):
    page=Image.new('RGB',(2060,1550),PAPER)
    d=ImageDraw.Draw(page)
    def line(path,color,width=3):
        d.line([tuple(k) for k in np.rint(path).astype(int)],fill=color,width=width)
    def dot(q,color):
        d.ellipse((*tuple(q-7),*tuple(q+7)),fill=color,outline=PAPER,width=2)
    text(d,52,36,'KITE    /    THREE CONTOUR RAILS',42)
    text(d,2006,50,'PRE-MESH     +Z UP ON CUTS    /    D = NEUTRAL SPACING',22,TEAL,'ra')
    line([(52,106),(2008,106)],INK,2)
    text(d,52,132,'F    Frontal maximum',24,INK)
    text(d,523,132,'J    Posterior jaw',24,RED)
    text(d,1031,132,'C    Anterior cheek',24,TEAL)
    text(d,1538,132,'A    Original outline',24,GOLD)
    O,D=neutral(study)
    q=p[:,0,1]/p[0,0,1]
    b=p.copy()
    b[:,:,0]+=basis@stages['B']
    for i,h in enumerate([.35,.55,.657,.735]):
        x=50+500*i
        j=np.argmin(abs(q-h))
        mid=p[j,36,2]
        def project(r):
            return (r[:,[0,2]]-[0.,mid])*[214./D,-214./D]+[x+225,401]
        line([(x+225,188),(x+225,619)],FAINT,2)
        line([(x+5,401),(x+445,401)],FAINT,2)
        for curve,color in ((p,GOLD),(b,INK)):
            path=project(curve[j])
            # Missing grid vertices are NOT the cut orbital skin.
            for start in (0,72):
                if p[j,0,1]>-29.:
                    tracks=([0,1,2,3],np.arange(26,73)) if start==0 else (np.arange(72,119),[141,142,143,0])
                else:
                    tracks=(np.arange(start,start+73)%144,)
                for ix in tracks:
                    line(path[ix],color,3)
        for index,name,color in [(36,'F',INK),(58,'J',RED),(20,'C',TEAL)]:
            if name=='C' and q[j]<.506:
                continue
            dot(path[index],color)
            text(d,path[index][0]+13,path[index][1]-10,name,20,color)
        text(d,x+225,647,f'q = {q[j]:.3f}   /   Y {p[j,0,1]:.1f} U',21,INK,'ma')
    line([(52,698),(2008,698)],FAINT,2)
    text(d,52,734,'TAPER     /     J, fixed column',24)
    a=p[:,0,1]>=p[0,0,1]
    a&=q>=0.
    for shape,col in ((p,GOLD),(bad,RED),(b,TEAL)):
        line(shape[a,58,:2]*[7.5,-7.5]+[90,846],col,4)
    text(d,52,1331,'Rejected short taper',21,RED)
    text(d,52,1367,'Selected tangent constraint',21,TEAL)
    levels=-np.linspace(.01,.999,177)*study.plan['design']['calibration']['keys']['chin_drop']
    bins=Sections((study.xyz[study.ordered]-O)/D,study.bind[study.tri[~study.wall]],
                  field/D,levels,[30.,45.,60.])
    text(d,578,734,'VISIBLE SUPPORT     /     YAW ONLY, NO HAIR',24)
    for j,angle in enumerate([30,45,60]):
        x=788+491*j
        for key,col in (('A',GOLD),('B',TEAL)):
            lines=[]
            for row,w in bins.lines:
                pos=row[:,j]+(w@stages[key])*bins.direction[0,j]
                lines.append([pos.min(),pos.max()])
            center=x+69.
            width=183.
            for edges in np.asarray(lines).T:
                line(np.column_stack([center+width*edges,820.-width*levels]),col,3)
            text(d,x,1030,str(angle)+' deg',22,INK,'ma')
        xx=x-185+np.linspace(0.,370.,len(levels))
        a0=bins.base[:,j]
        change=1000.*(bins(stages['B'])[:,j]-a0)
        line([(x-190,1117),(x+190,1117)],FAINT,2)
        line(np.column_stack([xx,1117.-3.*change]),TEAL,3)
        text(d,x,1331,f'Peak change  {change.min():.1f} / 1000 D',20,TEAL,'ma')
        text(d,x,1367,'< eye     /     chin >',18,INK,'ma')
    line([(52,1421),(2008,1421)],INK,2)
    text(d,52,1453,'This drawing isolates X only. No camera or eyelid keys were changed. Width changes are not reference errors.',24)
    text(d,52,1493,'The first transverse drawing omits the replaced orbital patches. Actual projected profiles below use the full neutral skin.',21,TEAL)
    page.save(folder/'draft.png')
