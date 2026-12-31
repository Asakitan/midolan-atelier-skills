"""Kite: draw the two fitted orbits, not a photograph of a mesh.

python -B kite_board.py DIRECTORY_WITH_PLAN_AND_FIT
The diagnostic deliberately isolates the eyes. Check the head and hair in 3D.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from charfit.camera import Camera
from charfit.eyes import aim, pigment_samples, painted_basis
from kite_paint import iris_colors, quill
from charfit.marks import unpack

S=2
PAPER, INK, SEA, WINE, GRAY = '#F6F2EA','#17313C','#087D78','#BB482F','#506466'


class Plate:
    def __init__(self):
        self.im=Image.new("RGB",(1720*S,1140*S),PAPER)
        self.g=ImageDraw.Draw(self.im)
        self.counts={}
        self.pens=[]
        self.S=S

    def label(self,x,y,text,size=24,color=INK,anchor="la"):
        self.g.text((S*x,S*y),text,font=ImageFont.load_default(size=round(S*size)),
                    fill=color,anchor=anchor)

    def path(self,q,width=1,fill=GRAY):
        self.g.line([tuple(p) for p in S*np.asarray(q)],fill=fill,width=round(width*S),joint="curve")

    def fill(self,xy,tone):
        self.g.polygon([tuple(p) for p in S*np.asarray(xy)],fill=tone)

    def dot(self,p,r,color):
        self.g.ellipse((*((p-r)*S),*((p+r)*S)),fill=color)

    def stroke(self,xy,pressure,nib,color,key):
        # Keep the inner->outer stroke order even when X decreases.
        n=np.gradient(xy,axis=0)[:,::-1]*[-1.,1.]
        n/=np.linalg.norm(n,axis=1)[:,None]
        edge=n*(pressure*nib*.5)[:,None]
        self.g.polygon([tuple(q) for q in np.vstack((xy+edge,(xy-edge)[::-1]))*S],fill=color)
        self.pens.append(dict(name=key,xy_px=xy.round(4).tolist(),width_px=nib,
                              pressure=pressure.round(5).tolist(),ink=color))

    def pair(self,box,plan,view,*,blink=(0.,0.),target=None,marks=False,window=None):
        x,y,w,h=box
        eyes=[unpack(v) for v in plan["eyes"].values()]
        palette={k:'#'+v for k,v in plan["design"]["palette"].items()}
        t=.5-.5*np.cos(np.linspace(0.,np.pi,121))
        pair=[eye.lids(t,blink=b,**lids) for (eye,lids,_,_),b in zip(eyes,blink)]
        # One shared framing transform for the pair. Diagnostic comparisons
        # against observations use the original camera, never this crop.
        p=Camera(**view)
        q=p.project(np.vstack(pair)).reshape(-1,2)
        scale=min(.89*w/np.ptp(q[:,0]), .78*h/np.ptp(q[:,1]))
        origin=np.array([x+w/2,y+h/2])-scale*.5*(np.min(q,0)+np.max(q,0))
        cam=Camera(scale,origin,**view)
        if window is None:
            self.g.rounded_rectangle(tuple(S*np.array([x,y,x+w,y+h])),26,fill=palette['skin'])
        else:
            cam=window
            scale=cam.scale
        for idx,((eye,_,ri,rp),pts) in enumerate(zip(eyes,pair)):
            tag=f"{len(self.counts)//2} / {('R','L')[idx]}"
            normal=aim(eye.center,target=target) if target is not None else np.array([0.,0.,1.])
            a,b=cam.project(pts)
            if blink[idx] < 1.:
                contour=np.vstack((a,b[::-1]))*S
                left,top=np.floor(contour.min(0)).astype(int)
                width,height=np.ceil(contour.max(0)).astype(int)-[left,top]+1
                patch=Image.new("1",(int(width),int(height)))
                ImageDraw.Draw(patch).polygon([tuple(q) for q in contour-[left,top]],fill=1)
                j,i=np.nonzero(np.asarray(patch))
                pix=np.column_stack((left+i,top+j))
                basis=painted_basis(eye,normal)
                owner,local=pigment_samples(eye,cam,(pix+.5)/S,basis[:,2],ri,rp,up=basis[:,1])
                self.counts[tag]=np.bincount(owner,minlength=4).tolist()
                # In the recessed workflow a missed globe can expose the lining,
                # not an error colour. This is a 2D proxy: audit the real first hit.
                col=np.full((len(owner),3),ImageColor.getrgb(palette['water']),float)
                xx,yy=(local[:,:2]/ri).T
                ink=owner>=2
                col[ink]=iris_colors(xx[ink],yy[ink],rp/ri)*255.
                canvas=np.zeros((height,width,3),np.uint8)
                canvas[j,i]=np.clip(col,0,255).astype(np.uint8)
                self.im.paste(Image.fromarray(canvas),(int(left),int(top)),patch.convert('L'))
                self.stroke(b,.15+.65*t**3,scale*.47,'#AC6C75',tag+' / lower')
            else:
                self.counts[tag]=[0,0,0,0]
            # Lay three true strokes on the same projected support. The wing
            # is a pressure peak, not a decal that stays up during a blink.
            pen=plan['design'].get('lash_pen','compass')
            if pen=='quill':
                edge,wing,paper=quill(t)
                width=1.49*edge
                wing=1.49*wing
            elif pen=='compass':
                width=.39+2.27*(4.*t*(1.-t))**.26*(.84+.33*t)
                wing=1.57*np.maximum(0.,1.-abs(t-.77)/.076)
            else:
                raise ValueError('Unknown eyelid pen')
            h=(width+wing)[:,None]
            pos=cam.project(eye.surface(pts[0,:,:2]+h*.5*[0.,1.]))
            self.stroke(pos,h[:,0]/5.,scale*5.,palette['line'],tag+' / upper')
            if pen=='quill':
                start=t<.125
                self.stroke(pos[start],width[start]/5.,scale*3.0,'#85213A',tag+' / cap')
                pressure=np.maximum(0.,width-.73+.78*wing)*paper
                self.stroke(pos,pressure/5.,scale*5.,'#FFFDFB',tag+' / release')
            else:
                light=(t>.075)&(t<.91)
                self.stroke(pos[light],(h[light,0]-.79)/5.,scale*5.,palette['pearl'],tag+' / fill')
                gold=(t>.73)&(t<.85)
                self.stroke(pos[gold],width[gold]/5.,scale*2.48,palette['accent'],tag+' / aim')
            if marks:
                for pt in a[::60]:
                    self.dot(pt,5.5,SEA)
                self.dot(b[60],5.5,WINE)

    def depth(self,plan):
        self.label(1146,192,"02    DEPTH   /   XZ",23,SEA)
        eye,_,ri,_=unpack(plan["eyes"]["L"])
        r=eye.radius
        def proj(pts):
            return np.array([1395,459])+(pts-eye.center)[...,[0,2]]*[173/r,-173/r]
        phase=np.linspace(0.,2*np.pi,160)
        globe=eye.center+r*np.column_stack((np.cos(phase),0*phase,np.sin(phase)))
        self.path(proj(globe),2,SEA)
        c=proj(eye.center)
        frame=painted_basis(eye,[0,0,1])
        iris=proj(eye.rim(frame[:,2],ri,up=frame[:,1]))
        self.path(iris,6,WINE)
        self.path([c,c+[0,-208]],2,INK)
        self.path([c,proj(eye.center+r*frame[:,2])],2,WINE)
        self.label(1411,253,'gaze',17,INK)
        self.label(1515,298,'mount',17,WINE)
        self.path([c,c+[170,0]],1.5)
        self.dot(c,6,INK)
        self.label(*c+[-24,5],"C",22)
        for name,v in zip(("inner","outer"),proj(eye.surface(eye.corners))):
            self.path([v,c],1.5)
            self.dot(v,5,SEA)
            shift=[-8,-30] if name=="outer" else [-64,3 if v[1]<257 else -32]
            self.label(*(v+shift),name,20)
        self.label(1395,656,"R %.2f     /     iris %.2f     /     shell %.2f U"%
                   (r,ri,plan['design']['cornea_u']),22,INK,"ma")


def draw(folder):
    plan,log=[json.loads((folder/n).read_text("utf8")) for n in ("plan.json","fit.json")]
    if plan['id']!='Kite' or log['id']!=plan['id'] or list(plan['eyes'])!=['R','L']:
        raise ValueError("This layout expects the Kite example in R,L order")
    b=Plate()
    b.label(58,37,"KITE    /    THE EYELID STUDY",50)
    b.label(1660,45,"CHARACTER LAB     01",23,SEA,"ra")
    b.label(1660,83,"HEAD SPACE     +Y UP     /     +Z FRONT",18,GRAY,"ra")
    b.path([[60,132],[1660,132]],2)
    b.label(60,189,"01    OPEN   /   FRONT",23,SEA)
    b.label(1056,189,"FITTED    +    ISOLATED",20,GRAY,"ra")
    b.pair((60,245,995,333),plan,{},marks=True)
    b.label(60,607,"One aperture per eye.    Two fixed pivots.    A shared gaze.",28)
    if 'combined' in log:
        b.label(60,653,"BUNDLE   /   COMMON FACE",21,WINE)
        b.label(1056,653,"SIX ENROLLED VIEWS    +    MIRROR CHECK",17,GRAY,"ra")
    elif 'edition' in log:
        b.label(60,653,"SERIES   /   "+log['edition']+"     /     DESIGN STAGE",21,WINE)
        b.label(1056,653,"TEST VIEWS NOT USED TO SHAPE THIS HEAD",17,GRAY,"ra")
    elif 'calibration' in plan['design']:
        e=log['views']['turnaround']['mark_rms_px']
        b.label(60,653,f"HELD-OUT SHEET     /     LANDMARK RMS {e:.2f} px",21,WINE)
        b.label(1056,653,"DRAWING MEASUREMENTS    /    DESIGN TRANSFER",17,GRAY,"ra")
    else:
        err=log["views"]["witness"]["max_px"]
        b.label(60,653,f"HELD-OUT MARKS     /     MAX {err:.3f} px",21,WINE)
        b.label(1056,653,"SYNTHETIC     /     NOT A PHOTO FIT",18,GRAY,"ra")
    b.depth(plan)
    b.path([[60,721],[1660,721]],1,'#A5B4B1')
    for j,(title,view,params) in enumerate([
        ("03    TURN + TILT",dict(yaw=26.,pitch=10.,roll=-8.),{}),
        ("04    TARGET",{},dict(target=plan['design']['target_head_u'])),
        ("05    UNILATERAL BLINK",{},dict(blink=(0.,1.)))]):
        b.label(60+j*540,760,title,22,SEA)
        b.pair((60+j*540,815,520,176),plan,view,**params)
    b.label(60,1045,"Only the aperture clips these pigments.   Check the nose, fringe and hidden surfaces on the posed mesh.",22,GRAY)
    b.label(1660,1045,"01   /   02",22,SEA,"ra")
    b.im.resize((1720,1140),Image.Resampling.LANCZOS).save(folder/'board.png')
    (folder/'strokes.json').write_text(json.dumps(dict(
        viewport_px=[1720,1140],supersample=S,source="Illustrative pressure, not captured pen data",
        regions=["cup_proxy","sclera","iris","pupil"],coverage_samples=b.counts,pens=b.pens
    ),allow_nan=False,indent=1)+'\n',encoding='utf8')
    print("Samples (cup proxy / sclera / iris / pupil)",b.counts)
    from kite_lines import draft
    draft(folder,plan,Plate)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    draw(parser.parse_args().folder)
