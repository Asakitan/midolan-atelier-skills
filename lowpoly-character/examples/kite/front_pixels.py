"""Measure the 920x1000 frontal web pass; same scale, palette and camera only.

python -B front_pixels.py front.png --out NEW.json
New art requires a manual check of owner colours, eye shadow and the brow ROIs.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Q=(-.30,-.16,0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)


def observe(path):
    im=Image.open(path).convert('RGB')
    if im.size!=(920,1000):raise ValueError('Expected the original 920x1000 web pass')
    rgb=np.asarray(im)
    lum=np.asarray(im.convert('L'))

    def dark(lo,hi):
        coords=[]
        for tol in (0,1,2,3):
            y,x=np.nonzero(np.max(abs(rgb[422:480,lo:hi].astype(int)-[15,14,26]),axis=2)<=tol)
            if len(x)<300:continue
            hull=cv2.convexHull(np.column_stack((x+lo,y+422)).astype('f'))
            coords.append(cv2.fitEllipse(hull)[0])
        if len(coords)<3:raise ValueError('Inspect dark core manually')
        return np.median(coords,0)
    pr,pl=dark(305,414),dark(503,618)
    e=(pl-pr)/np.linalg.norm(pl-pr)
    n=np.array([-e[1],e[0]])
    o=.5*(pr+pl)
    def chin():
        x=np.arange(438,482)
        y=np.arange(590,628)
        strength=np.maximum(0.,212.-lum[y[:,None],x])
        if np.any(strength.sum(0)<70):raise ValueError('Check jaw placement on the new capture')
        ys=(strength*y[:,None]).sum(0)/strength.sum(0).clip(1.)
        down=(x-o[0])*n[0]+(ys-o[1])*n[1]
        keep=down>=down.max()-.15
        return np.array([x[keep].mean(),ys[keep].mean()])
    bottom=chin()
    h=(bottom-o)@n
    def eyes(x,side):
        z=int(x)
        top,bottom=413,440
        a=z-69 if side<0 else z+32
        b=z-32 if side<0 else z+76
        # A narrowed revision can bring a cool strand into this little box.
        crop=rgb[top:bottom,a:b].astype(float)
        dy,dx=np.nonzero((lum[top:bottom,a:b]<158)&(crop[...,0]-crop[...,1]>=9))
        if len(dx)==0:raise ValueError('Check whether the dark wing is covered')
        x0=a+side*np.max(side*dx)
        y0=top+np.max(dy[(dx+a)==x0])
        u=np.arange(x0,x0-side*20,-side)
        y=np.arange(409,435)
        c=rgb[y[:,None],u].astype(float)
        wl=(c[...,1]>148)&(c[...,0]-c[...,1]<11)&(c[...,2]-c[...,0]<9)
        low=np.max(np.where(c[...,1]<100,y[:,None],0),axis=0)
        ys,xs=np.nonzero(wl&(y[:,None]<low)&(y[:,None]>low-10))
        if len(xs)==0:raise ValueError('inspect white wing')
        i=xs.argmin()
        red=rgb[410:427,z-70:z+70].astype(float)
        red=(red[:,:,0]-red[:,:,1]>53)&(red[:,:,1]<106)&(red[:,:,0]>85)
        dy,dx=np.nonzero(red)
        j=dx.argmin() if side>0 else dx.argmax()
        return [(int(x0),int(y0)),(int(u[xs[i]]),float(y[ys[xs==xs[i]]].mean())),(int(z-70+dx[j]),int(410+dy[j]))]

    def sample(im,xy):
        a,b=xy.T
        x,y=np.floor(xy).astype(int).T
        u,v=(a-x)[:,None],(b-y)[:,None]
        return (1-v)*((1-u)*im[y,x]+u*im[y,x+1])+v*((1-u)*im[y+1,x]+u*im[y+1,x+1])

    def runs(mask):
        return np.where(np.diff(np.r_[False,mask,False]))[0].reshape(-1,2)
    def station(q,s):
        seed=o+q*h*n
        step=.05
        dist=np.arange(12.,230.,step)
        xy=seed+dist[:,None]*s*e
        r,g,b=sample(rgb,xy).T
        value=(.299*r+.587*g+.114*b)
        pink=(r>231)&(r-g>8)&(r-b>7)

        if q<.35:
            # Read the outer side of the last warm temple strip, not an overhanging bang.
            temple=[b0 for a,b0 in runs(pink) if (b0-a)*step>=3.5 and dist[b0-1]>128]
            if not temple:return None
            edge=temple[-1]
            dark=next(((a,b0) for a,b0 in runs(value<128.) if a>=edge and (a-edge)*step<3.5),None)
            if dark is None:return None
            a,b0=dark
            tag='hair' if np.median(r[a:b0]-g[a:b0])<9 else 'skin'
            return (xy[a]+xy[b0-1])/2,1.1,tag
        # Distinguish the warm skin-ink run from the adjacent dark-blue rear lock.
        rim=(r<175)&(r-g>16)&(b-g>8)
        if q>.65:
            first=next(((a,b0) for a,b0 in runs(rim) if (b0-a)*step>.7),None)
            if first is None:return None
            a,b0=first
            return np.average(xy[a:b0],axis=0,weights=180.-value[a:b0]),1.3,'skin'
        field=next((a for a,b0 in runs(r<213.) if (b0-a)*step>1.2),None)
        if field is None:return None
        edge=next(((a,b0) for a,b0 in runs(value<135.) if 0<=a-field<=1.5/step),None)
        if edge is not None:
            a,b0=edge
            tag='hair' if np.median(r[a:b0]-g[a:b0])<9 else 'skin'
            return (xy[a]+xy[b0-1])/2,1.4,tag
        # A fine exposed transition to the flat cold under-hair; no solid keyline.
        return xy[field],1.7,'skin'


    def tail_ray(tip,sign):
        # Independent fine-gap witness, not a relaxed station detector.
        # Follow outward one native pixel at a time: warm skin, dark ink,
        # cool lock. Never turn a missing broad station into a fit point.
        pts=np.asarray(tip)+np.arange(1,50)[:,None]*sign*e
        r,g,b=sample(rgb,pts).T
        warm=(r>231)&(r-g>8)&(r-b>7)
        black=(r<128)&(g<128)&(b<128)
        cool=(b>r+9)&(g>r)
        for i in np.flatnonzero(black):
            if not cool[i+1:i+5].any():
                continue
            if not warm[:i].any():
                return None
            return dict(ink_step_px=int(i+1),warm_samples=int(warm[:i].sum()),
                        ink_xy=pts[i].round(3).tolist())
        return None

    def mark(xy,radius,meaning):
        return [np.round(xy,3).tolist(),radius,meaning]


    def centre(box,level):
        a,b,c,d=box
        x,y=np.meshgrid(np.arange(a,c),np.arange(b,d))
        w=np.maximum(0.,float(level)-lum[b:d,a:c])
        if w.sum()<15:return None
        return np.array([(w*x).sum(),(w*y).sum()])/w.sum()


    def brow(x,y):
        # Centre station of a visible fragment, excluding its framing dark hair edges.
        y0=np.arange(y-3,y+4)
        pts=np.column_stack((np.full_like(y0,x,dtype=float),y0))
        rr,gg,bb=sample(rgb,pts).T
        ink=np.maximum(0.,189.-gg)*(rr-gg>8)
        if ink.sum()<55:return None
        return mark([x,ink@y0/ink.sum()],2.,'Visible brow fragment midpoint; remaining brow hidden by the fringe.')


    def read():
        m={}
        clearance={}
        rays={}
        for key,p,s in [('R',pr,-1),('L',pl,1)]:
            def put(k,xy,r,memo):m[k+'.'+key]=mark(xy,r,memo)
            put('pupil',p,1.0,'Dark core centre, ignoring the off-axis bright star.')
            tail,white,tip=eyes(p[0],s)
            rays[key]=tail_ray(tail,s)
            put('in',tip,1.5,'Nasal return of white upper blade, including its short red end cap.')
            put('out',white,1.6,'Outer end of white blade before the dark tapered extension.')
            put('lash',tail,1.2,'Farthest dark stroke tip.')
            m['brow.'+key]=brow(p[0]-31.3,389 if key=='R' else 393)
            for label,direction in [('up',-1),('low',1)]:
                t=np.arange(22.,49.,.025)
                pts=p+direction*t[:,None]*n
                y=sample(rgb,pts)@np.array([.299,.587,.114])
                loc=1+np.flatnonzero((y[:-1]<=137)&(y[1:]>137))
                m[label+'.'+key]=None if not len(loc) else mark(pts[loc[-1] if direction>0 else loc[0]],1.1,
                    'White blade to dark pigment at pupil.' if direction<0 else 'Bottom of dark limbus, not sclera.')
            for label,xy in [('lash',tail),('out',white)]:
                row=station((np.array(xy)-o)@n/h,s)
                if row:
                    limit,radius,role=row
                    clearance[label+'.'+key]=dict(edge=mark(limit,radius,role),
                        width_px=round(float((limit-xy)@e*s),2))
        for k,roi,level,r,msg in [('nose',(457,494,467,502),227,2.,'Small warm tip stroke; not broad blush.'),
                                  ('mouth',(447,547,473,554),221,1.,'Centre of the ink smile.')]:
            point=centre(roi,level)
            m[k]=mark(point,r,msg) if point is not None else None
        m['chin']=mark(bottom,1.5,'Lowest jaw ink bisector along the eye-line normal.')
        rows=[]
        for q in Q:
            section=dict(q=q)
            for key,s in [('R',-1),('L',1)]:
                hit=station(q,s)
                section[key]=mark(*hit) if hit else None
            rows.append(section)
        return dict(id='f6',image=list(im.size),marks=m,rows=rows,tail_clearance=clearance,tail_rays=rays,
            axes=dict(origin=o.round(5).tolist(),e=e.round(7).tolist(),n=n.round(7).tolist(),
                      height_px=round(float(h),5),pupil_spacing_px=round(float(np.linalg.norm(pl-pr)),5)),
            notes=[
            'Design input only: Aster web front, native pixel centres; R is screen left. Original coordinates; bilinear readings along the eye axes.',
            'Pupils are ellipse centres from the hull of the dark RGB 15,14,26 pigment (median channel tolerances 0..3). Not the star centre, iris bounding box or eye aperture.',
            'Use the lateral face edge, excluding the short forehead locks. Hair is censored width; skin is exposed against background, neck or rear lining.',
            'The original outer skin ink and dark-blue framing blade separate around q=.4 and rejoin on image right near q=.5. Inspect those ownership changes on any new capture.',
            'Thin warm-to-grey skin edges are taken before any separate cold framing stroke. uncertain edges marked ± radius.',
            'Clearance is along the pupil axis at each outer tip, not a horizontal distance to an eye-level station.'])
    return read()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    result = observe(args.image)
    with args.out.open('x', encoding='utf8') as fp:
        json.dump(result, fp, indent=2, allow_nan=False, ensure_ascii=False)
        fp.write('\n')
    print(result['axes'])
    for row in result['rows']:
        if row['L'] and row['R']:
            span = np.array(row['L'][0])-row['R'][0]
            print(row['q'], round(float(span @ result['axes']['e']), 3), 'px')
