"""Native-size analytic sections and scaled contact sheets of the rendered Kite study."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from charbuild.visibility import section
from windows import poses

PAPER='#F8F6F0'
INK='#1C2538'
RED='#AF323A'
BLUE='#24588D'
TEAL='#007971'


def text(draw, x, y, label, size=20, color=INK, anchor="la"):
    draw.text((round(x),round(y)),label,font=ImageFont.load_default(size=size),
              fill=color,anchor=anchor)


def cut_plate(study,records,dest):
    """Actual line/triangle intersections. Dot and cap are analytic fiducials."""
    image=Image.new('RGB',(1780,1540),PAPER)
    g=ImageDraw.Draw(image)
    text(g,46,36,'KITE    /    ORBITAL SECTIONS',39)
    text(g,1730,44,'UNPOSED GLB     /     SCALE IN U',23,TEAL,'ra')
    text(g,46,106,'SKIN  +  LID',20)
    text(g,230,106,'SOCKET RETURN',20,TEAL)
    text(g,494,106,'GLOBE',20,BLUE)
    text(g,640,106,'PAINTED CAP',20,RED)
    text(g,883,106,'CORNEAL SURFACE',20,'#80509B')
    text(g,1730,106,'+Z   UP THE PAGE      /      ONE SQUARE = 10 U',18,INK,'ra')
    g.line((46,150,1733,150),fill=INK,width=2)
    for row,name in enumerate(('R','L')):
        eye=study.eyes[name]
        v,f=study.rest[study.ids['Globe.'+name]]
        v=v/study.unit
        rec=records[name]
        base=188+664*row
        text(g,46,base,'0%d    /    %s      TRANSVERSE     Y = %.2f'%(row+1,name,eye.center[1]),23,TEAL)
        text(g,925,base,'SAGITTAL     X = %.2f'%eye.center[0],23,TEAL)
        for j in range(2):
            sign=eye.side if not j else 1.
            k=1-j
            plane=np.eye(3)[k]
            a=eye.center[k]
            offset=45+879*j
            window=Image.new('RGB',(800,458),'#FFFEFA')
            p=ImageDraw.Draw(window)
            for i in range(1,16):
                p.line((i*54,0,i*54,458),fill='#E7E2DC')
            for i in range(1,9):
                p.line((0,i*54,800,i*54),fill='#E7E2DC')
            def trans(pt):
                return ((pt[..., [j,2]]-np.array([eye.center[j],40.]))
                        *np.array([sign*5.4,-5.4])+[324.,242.])
            def line(x,y,tone,w=2):
                p.line([tuple(x),tuple(y)],fill=tone,width=w)
            a0=trans(eye.center)
            q,idx=section(study.xyz,study.tri,plane,a)
            for (x,y),i in zip(trans(q),idx):
                line(x,y,TEAL if study.wall[i] else INK,3)
            q,idx=section(v,f,plane,a)
            for xy,(x,y) in zip(q,trans(q)):
                pigment=(xy.mean(0)-eye.center)@eye.mount>=eye.radius-rec['cap_rise']
                line(x,y,RED if pigment else BLUE,4 if pigment else 2)
            surf,idx=study.rest[study.ids['Cornea.'+name]]
            q,_=section(surf/study.unit,idx,plane,a)
            for x,y in trans(q):
                line(x,y,'#80509B',1)
            pole=a0-[0,eye.radius*5.4]
            line(a0,pole,BLUE,1)
            if j:
                m,n=trans(np.array(rec['secant_hits']))
                line(m,n,'#D49235',2)
                for pt in (m,n):
                    p.ellipse((*list(pt-4),*list(pt+4)),fill='#D49235')
                text(p,535,310,'CHEEK TO BROW',17,'#915720')
                text(p,535,343,'Z ref  %.2f'%rec['reference_z'],20)
                text(p,535,374,'C depth  %.2f'%rec['center_setback'],20)
            else:
                cp=trans(np.asarray(rec['chord_center']))
                line(a0,cp,RED,2)
                line(cp,trans(np.asarray(rec['painted_pole'])),RED,2)
                text(p,630,269,'T  %.2f'%rec['corneal_thickness_u'],20,'#80509B')
                text(p,630,303,'R  %.2f'%eye.radius,20)
                text(p,630,337,'Rise  %.2f'%rec['cap_rise'],20)
                text(p,630,371,'Gap  %.2f'%rec['profile_gap'],20)
            p.ellipse((*list(a0-4),*list(a0+4)),fill=INK)
            text(p,*list(a0+np.array([9.,8.])), 'C',20)
            image.paste(window,(offset,base+45))
        text(g,46,base+532,'C (%.2f, %.2f, %.2f)    /    shell Z %.2f    /    profile %.2f'
             %(*eye.center,rec['corneal_front_z'],rec['profile_z']),21)
        text(g,925,base+532,'Base gap  %.2f%% W    /    With shell: clearance bound  %.3f U'
             %(100*rec['profile_gap_ratio'],rec['cap_clearance_lower_u']),21)
        g.line((46,base+598,1730,base+598),fill='#C9BEB6',width=2)
    text(g,46,1480,'T = coating height, not cap rise. Gap = profile minus globe +Z pole. The support line is local; profile is across the head at globe height.',18)
    image.save(dest/'sections.png')


def renders(folder,dest):
    """Look up each named render, no independent fitting or per-shot scaling."""
    folder=Path(folder)
    data={q[0]:q[1:] for q in poses()}
    def layout(name,title,keys,cols,w,h):
        rows=(len(keys)+cols-1)//cols
        paper=Image.new('RGB',(76+cols*w,180+rows*(h+60)),PAPER)
        draw=ImageDraw.Draw(paper)
        text(draw,38,30,'KITE    /    '+title,37)
        text(draw,paper.width-38,41,'DESIGN STUDY      '+name.upper(),19,RED,'ra')
        draw.line((38,96,paper.width-38,96),fill=INK,width=2)
        for i,k in enumerate(keys):
            x=38+i%cols*w
            y=118+i//cols*(h+60)
            f,a,b,c=data[k]
            with Image.open(folder/(k+'.png')) as source:
                if source.mode!='RGBA':
                    raise ValueError("Expected a transparent render for "+k)
                p=source.copy()
            p.thumbnail((w-9,h),Image.Resampling.LANCZOS)
            paper.paste(p,(x+(w-p.width)//2,y+(h-p.height)//2),p)
            label=(f'{k.upper()}     /     F{f:02d}' if name=='acting' else
                   f'{a:+d}   {b:+d}   {c:+d}')
            text(draw,x+w/2,y+h+15,label,18,TEAL,'ma')
        paper.save(dest/(name+'.png'))
    layout('angles','YAW   /   PITCH   /   ROLL',
           ['left','yaw-60','yaw-45','yaw-30','front','yaw+30','yaw+45','yaw+60','right',
            'above','below','tilt'],4,480,526)
    layout('acting','THE LIDS AND THE GAZE',
           ['face','half','wink','open','gaze','turn','shut','wink-R','aim-L','aim-R','aim-up','aim-down'],
           3,615,321)
