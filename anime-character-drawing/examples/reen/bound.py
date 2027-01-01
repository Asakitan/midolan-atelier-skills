"""REEN / Yuji. Transfer a measured design without any Kite or Gentian mesh."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'scripts'))
from charfit.gates import Axes,aperture,latitudes,jaw_width,fair_width
from charfit.limbus import fit_chords
from charfit.marks import _serial


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as fp:
        json.dump(_serial(obj),fp,indent=1,allow_nan=False)
        fp.write('\n')


def rig(data):
    sheet=data['sheet']
    front,turn,side=(sheet[k]['marks'] for k in ('front','oblique','side'))
    centers=[front['pupil.'+s][0] for s in 'RL']
    frame=Axes.from_marks(centers,side['pupil.L'][0],data['style']['profile_origin'],
                          sheet['ground'],sheet['ground'])
    # Equal heights and two comparable eye centres suggest, not prove, pure yaw.
    chord=np.subtract(turn['pupil.L'][0],turn['pupil.R'][0])
    yaw=-np.degrees(np.arccos(np.linalg.norm(chord)/frame.spacing))
    return frame,yaw


def eye_fit(sheet,style,frame,yaw):
    rows=[]
    for k,deg in (('front',0.),('oblique',yaw),('side',-90.)):
        card=sheet[k]
        for label,scans in card['iris'].items():
            sign=1 if label=='L' else -1
            u,v=card['marks']['pupil.'+label][0]
            for y,x1,x2 in scans:
                rows.append([sign*deg,y-v,*sorted([sign*(x1-u),sign*(x2-u)]),1.25])
    D=frame.spacing
    return fit_chords(rows,radius=D*style['globe_D'],
                   relief=D*style['relief_D'],yaw_interval=[10.,48.])


def register(master,frame):
    a,b=[np.array(master['marks']['pupil.'+s][0]) for s in 'RL']
    x=(b-a)/np.linalg.norm(b-a)
    support=np.stack([x,[x[1],-x[0]]])
    gain=frame.spacing/np.linalg.norm(b-a)
    return lambda p:(np.asarray(p)-.5*(a+b))@support.T*gain


def study(data):
    sheet=data['sheet']
    master=data['master']
    s=data['style']
    axes,yaw=rig(data)
    D=axes.spacing
    fit=eye_fit(sheet,s,axes,yaw)
    seat=fit['seat']
    to=register(master,axes)
    primary=lambda k:to(master['marks'][k][0])
    face=lambda k:axes.front(sheet['front']['marks'][k][0])
    profile=lambda k:axes.profile(sheet['side']['marks'][k][0])
    chin=[primary('chin')[1],face('chin')[1],profile('chin')[1]]
    y0=np.dot(chin,[.52,.28,.20])
    widths=jaw_width(*(to(master['traces'][k])for k in ('jaw_L','jaw_R')))
    # Preserve the primary outline's corner, not the hair's V projections.
    t=widths[:,0]+(y0-chin[0])*np.clip((widths[:,0]+18)/(chin[0]+18),0,1)
    y=np.linspace(y0+.7,t[-1],15)
    arc=np.c_[y,np.interp(y,t,widths[:,1])]
    width=np.vstack([[y0,.42],arc,[[-14.,38.5],[-7.,42.7],[0.,46.2],
        [10.,49.9],[22.,53.2],[37.,56.],[51.,56.3],[65.,51.5],[78.,42.6],
        [86.,32.2],[91.,21.5],[95.,6.]]])
    z=profile('chin')[0]
    nasal=profile('nose_tip')
    lip=profile('lip_profile')
    root=nasal[0]-.171*D
    depth=[[y0,z-.18,z,z-.57,0.,2.],[y0+.67,z-3.,z+1.,z-5.,0.,2.5],
        [y0+2.95,z-9.,z+4.,z-18.,0.,4.],
        [-38.,22.,46.,3.,1.8,5.6],[lip[1],14.,lip[0]-3.,-15.,3.,7.],
        [-23.,10.,51.,-22.,3.8,6.5],[nasal[1],6.,50.,-33.,nasal[0]-50.,5.5],
        [-9.,4.,48.6,-37.,3.,4.6],[-3.,2.,root,-40.,.2,4.],
        [4.,1.,49.3,-44.,0.,4.],[14.,-.5,51.,-48.,0.,5.],
        [29.,-1.,55.,-53.,0.,4.],[50.,-.5,55.5,-55.,0.,4.],
        [63.,-.6,50.,-51.,0.,4.],[79.,-.4,39.,-42.,0.,4.],
        [90.,0.,21.,-22.,0.,4.],[95.,0.,6.,-6.,0.,4.]]
    low,mid,high=s['cut']
    levels=np.r_[np.linspace(y0,low,24,endpoint=False),np.linspace(low,mid,9,endpoint=False),
                 np.linspace(mid,high,10),np.linspace(high+2.5,85.,20),87.,89.,91.,93.,94.,95.]
    table=latitudes(width,depth,levels)
    lock=table[:,0]<=14.
    before=table[lock,:2].copy()
    table[lock,1]=fair_width(table[lock,0],table[lock,1],uncertainty=np.where(table[lock,0]<-19.,.68,1.8),turn=.33)
    eyes={}
    for tag,sign in [('R',-1.),('L',1.)]:
        xy=face('pupil.'+tag)
        # Do not mistake the corner of a three-lobed crest for the meeting
        # vertex below it. Markers live in both the paper and the mesh report.
        m=lambda k:primary(k+'.'+tag)
        i=abs(m('in')[0])-.070*D
        o=abs(m('out')[0])-.038*D
        upper=.64*m('up')[1]+.36*face('up.'+tag)[1]
        lower=.64*m('low')[1]+.36*face('low.'+tag)[1]
        center=[*xy,profile('pupil.L')[0]]
        rims=[[i*sign,5.3,profile('in.L')[0]+4.45],
               [o*sign,-1.57,profile('out.L')[0]+6.9],
               [xy[0],upper+.55],[xy[0],lower-.9]]
        eyes[tag]=aperture(int(sign),center,rims,radius=D*s['globe_D'],
                iris=seat['ri'],pupil=D*s['pupil_D'],clearance=D*s['margin_D'],
                paint_tilt_deg=seat['mount'],bend=.096*D,slope=.075,relief=seat['sag'],
                shape=dict(shoulder=[.29,.55],power=.66,bias=.03,plateau=.55,outer_return=s['temple_slope']),
                close=[-6.85,-1.25,-1.18])
    design=dict(axes=asdict(axes),skull=table,cap=sheet['front']['body']['cap'],
        floor=sheet['ground'],iris_relief=seat['sag'],portrait_D=[6.65,.43],full_margin=1.16,
        cut=dict(sides=128,levels=s['cut'],rails=[2,28],rows=21,
                 return_rows=14,release=3.5,cap_steps=16,press=s['press']),
        cornea=s['cornea_D']*D,line=s['stroke_D']*D,
        face_ink={k:primary(k)for k in ('mouth','nose')},
        contours={k:to(row) for k,row in master['traces'].items() if not k.startswith('jaw')},
        patch=to(master['patch']))
    plan=dict(id=data['id'],schema='charfit.plan/1',eyes=eyes,design=design,
              meters_per_unit=data['units'])
    fit=dict(axes=asdict(axes),width=width,depth=depth,iris=fit,chin_Y=chin,combined_Y=y0,
             retained_width=table[lock,:2],traced_width=before,
             yaw_estimate=yaw,height=design['floor']-design['cap'],
             heads_with_cap=(design['floor']-design['cap'])/(axes.v0-y0-design['cap']))
    return _serial(plan),_serial(fit)
