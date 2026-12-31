"""Draw analytic curves at the exact gate used later for an exported head.

No DCC, mesh or reference-image pixels. Grey cross-sections describe the
uncut volume. The colored part is an isolated eye drawing, not a visibility
certificate. Hair, nose and lid depths need the later triangle checks.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from charfit.camera import rotation
from charfit.eyes import iris_frame
from charfit.inverse import camera
from charfit.sections import Portrait
from kite_paint import quill

INK='#252135'
EDGE='#8796A4'
PAPER='#F8F5EF'


def plate(model,v,folder):
    cam=camera(v['pose'])
    center=cam.project([0.,.52,-.72])
    span=3.70*cam.scale
    size,aa=800,2
    screen=(size*aa,)*2
    def xy(p):
        return np.rint((cam.project(p)-center)*size*aa/span+(size*aa-1)*.5).astype(int)
    def pairs(p):
        return [tuple(point) for point in p]
    im=Image.new('RGB',screen,PAPER)
    d=ImageDraw.Draw(im)
    # The union of short consecutive section hulls preserves the nasal
    # recess and jaw return. One global hull would bridge both.
    q=np.r_[np.linspace(model.top,0.,49)[:-1],np.linspace(0.,1.,66)]
    shell=xy(model.rings(q,count=96))
    outlines=[]
    for low,high in zip(shell,shell[1:]):
        pts=np.vstack([low,high])
        if np.linalg.matrix_rank(pts-pts.mean(0))==2:
            outlines.append(pairs(pts[ConvexHull(pts).vertices]))
    for loop in outlines:
        d.polygon(loop,fill=INK,outline=INK,width=3*aa)
        d.line(loop+[loop[0]],fill=INK,width=3*aa)
    for loop in outlines:
        d.polygon(loop,fill='#FDF2EB')
    for ring in shell[4:-2:8]:
        d.line(pairs(ring),fill='#E4DAD8',width=aa)
    for p in (shell[48],shell[:,0]):
        d.line(pairs(p),fill=EDGE,width=aa)
    eye_t=.5-.5*np.cos(np.linspace(0.,np.pi,121))
    closed=1. if v.get('closed') else v.get('closure',0.)
    action=iris_frame(rotation(*v.get('look_deg',[0.,0.]))[:,2])
    for side in (-1.,1.):
        if abs(cam.yaw)>=85. and side*cam.yaw>0:
            continue
        top,bottom=xy(model.aperture(eye_t,side=side,blink=closed))
        if closed<1.:
            region=Image.new('L',screen)
            ImageDraw.Draw(region).polygon(pairs(np.vstack([top,bottom[::-1]])),fill=255)
            pigment=Image.new('RGB',screen,'#FFFDF9')
            pen=ImageDraw.Draw(pigment)
            centre,mount=model.globe(side)
            basis=iris_frame(action@mount)
            a=np.linspace(0.,2*np.pi,128)
            for r,tint in ((model.p['iris'],'#BD7A43'),(.51*model.p['iris'],INK)):
                p=centre+np.sqrt(model.p['radius']**2-r*r)*basis[:,2]
                ring=p+r*np.stack([np.cos(a),np.sin(a)],1)@basis[:,:2].T
                pen.polygon(pairs(xy(ring)),fill=tint)
            im.paste(pigment,(0,0),region)
            d.line(pairs(bottom),width=aa,fill='#B47678')
        # Pressure is attached to the ordered lid curve in this pencil pass.
        edge,wing,_=quill(eye_t)
        for a,b,width in zip(top,top[1:],edge+wing):
            d.line((tuple(a),tuple(b)),width=max(1,round(width*aa*2.)),fill=INK)
    pts=model.landmarks()
    d.line(pairs(xy([pts['mouth.R'],pts['mouth.L']])),fill=INK,width=2*aa)
    for name in ('nose','chin','root'):
        i,j=xy(pts[name])
        d.ellipse((i-3*aa,j-3*aa,i+3*aa,j+3*aa),fill='#B44839')
    im.resize((size,size),Image.Resampling.LANCZOS).save(folder/(v['id']+'.png'))
    return dict(center=center.tolist(),span=float(span),pose=v['pose'],closure=closed,
                look_deg=v.get('look_deg',[0.,0.]))


def draw_curves(folder,params,style,views):
    folder=Path(folder)/'curves'
    folder.mkdir(parents=True,exist_ok=False)
    model=Portrait(params,style)
    records={v['id']:plate(model,v,folder) for v in views}
    (folder/'gates.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n',encoding='utf8')
