"""Editable patterned parts in a right-handed orthographic drawing chart.

Input is (front u, common v, left-facing profile u) in the SAME units.
The importer's two sign changes preserve face winding. No reference or body
dimensions here. These helpers are also usable in the usual XYZ frame.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Piece:
    name: str
    points: np.ndarray
    faces: list
    color: object                     # swatch name or one swatch per face
    pen: float = 0.                   # model units; no silhouette if zero
    tone: str = 'carbon'
    pressure: object = 1.             # constant or one value per vertex
    joint: str = 'Base'
    uv: object = None                 # optional list of face-corner UV arrays


def sample(keys, count, *, along=None):
    """Shape preserving cubic in native coordinates, count samples per interval.

    'along' gives a strictly increasing parameter; for strokes uniform by
    control point is convenient, for horizontal slices use their v coordinates.
    """
    a=np.asarray(keys,float)
    n=len(a)
    s=np.arange(n) if along is None else np.asarray(along,float)
    if (a.ndim!=2 or n<2 or s.shape!=(n,) or not isinstance(count,int) or count<1 or
            not np.isfinite(a).all() or not np.isfinite(s).all() or np.any(np.diff(s)<=0)):
        raise ValueError('Use ordered finite controls and a positive subdivision count')
    h=np.diff(s)[:,None]
    d=np.diff(a,axis=0)/h
    m=np.empty_like(a)
    m[0],m[-1]=d[0],d[-1]
    x,y=d[:-1],d[1:]
    first,second=h[:-1]+2*h[1:],h[1:]+2*h[:-1]
    m[1:-1]=0.
    np.divide((first+second)*x*y,first*y+second*x,out=m[1:-1],where=x*y>0)
    t=np.arange(count)[None,:,None]/count
    out=(a[:-1,None]+t*t*(3.-2*t)*np.diff(a,axis=0)[:,None]
         +h[:,None]*t*(1.-t)*((1.-t)*m[:-1,None]-t*m[1:,None]))
    return np.concatenate([out.reshape(-1,a.shape[1]),a[-1:]])


def skin(rings, *, ends=True):
    """Connect complete ordered rings; optional centre caps. No duplicate seam.

    Rings circumnavigate the tube once; ring and station order may be reversed.
    Winding is chosen once on the virtual closed solid. This is not a test for
    triangle overlaps. Returns (points, faces); side quads first in row order.
    """
    a=np.asarray(rings,float)
    if (a.ndim!=3 or a.shape[-1]!=3 or a.shape[0]<2 or a.shape[1]<3
            or not np.isfinite(a).all()):
        raise ValueError('Expected rings[stations,sides,3]')
    r,n,_=a.shape
    i=np.arange((r-1)*n).reshape(-1,n)
    j=np.roll(i,-1,axis=1)
    quads=np.stack((i,j,j+n,i+n),axis=2).reshape(-1,4)
    v=a.reshape(-1,3)
    p=np.vstack([v,a[0].mean(0),a[-1].mean(0)])
    u=np.arange(n)
    w=(u+1)%n
    c=np.concatenate([np.column_stack((0*u+len(v),w,u)),
                      np.column_stack((0*u+len(v)+1,len(v)-n+u,len(v)-n+w))])
    f=np.vstack([quads[:,[0,1,2]],quads[:,[0,2,3]],c])
    v0,v1,v2=(p[f]-p.mean(0)).transpose(1,0,2)
    volume=np.sum(np.cross(v0,v1)*v2)
    if volume==0.:
        raise ValueError('No volume or mixed winding')
    if volume<0:
        quads,c=quads[:,::-1],c[:,::-1]
    return (p,quads.tolist()+c.tolist()) if ends else (v,quads.tolist())


def lathe(rows, *, sides=32, steps=3, power=2., ends=True):
    """Horizontal chart rows [v, left, right, anterior, posterior]."""
    a=np.asarray(rows,float)
    if a.ndim!=2 or a.shape[1]!=5 or sides%4 or power<1:
        raise ValueError('Use five-column rows, fourfold resolution and power >= 1')
    v,l,r,f,b=sample(a,steps,along=a[:,0]).T
    if np.any(l>=r) or np.any(f>=b):
        raise ValueError('Inverted section')
    t=np.arange(sides)*2*np.pi/sides
    sx,sz=np.sin(t),-np.cos(t)
    def signed(x):
        return np.sign(x)*abs(x)**(2./power)
    x=.5*((r+l)[:,None]+(r-l)[:,None]*signed(sx))
    z=.5*((b+f)[:,None]+(b-f)[:,None]*signed(sz))
    return skin(np.stack((x,np.broadcast_to(v[:,None],x.shape),z),-1),ends=ends)


def tube(path, radius, *, sides=8, steps=3, ends=True):
    """Pipe on a smooth centre line with a transported transverse axis."""
    p=np.asarray(path,float)
    r=np.broadcast_to(radius,(len(p),))
    if np.any(r<=0.) or p.shape!=(len(r),3):
        raise ValueError('Tubular strokes need positive widths, including the tip')
    c=sample(np.c_[p,r],steps)
    q=c[:,:3]
    def unit(a):
        n=np.linalg.norm(a,axis=-1,keepdims=True)
        if n.min()<1.e-10:
            raise ValueError('Repeated centreline point or reversal')
        return a/n
    t=unit(np.gradient(q,axis=0))
    e=np.eye(3)[abs(t[0]).argmin()]
    u=np.empty_like(q)
    for i,d in enumerate(t):
        e=unit(e-d*(d@e))
        u[i]=e
    v=np.cross(t,u)
    phi=(2.*np.pi/sides)*np.arange(sides)[:,None]
    return skin(q[:,None]+c[:,None,3:]*(np.cos(phi)*u[:,None]+np.sin(phi)*v[:,None]),ends=ends)
