"""Sample unlit charts in sRGB. Values are fields, not image postprocessing."""
import numpy as np


def span(x,a,b):
    u=np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)


def line(distance,radius,edge):
    return span(radius-abs(distance),-edge,edge)


def lay(paper,tone,amount):
    paper+=(np.asarray(tone)-paper)*np.asarray(amount)[...,None]


def pigment(swatches,x):
    return np.broadcast_to(swatches,(*x.shape,3)).copy()


def face_xy(data,u,v):
    y0,w,*_=np.asarray(data['skull']).T
    D=data['axes']['spacing']
    y=y0[0]+np.ptp(y0)*(v-.025)/.95
    x=np.interp(y,y0,w)*np.sin((u-.5)*np.pi*2)
    front=span(abs(u-.5),.248,.21)
    return x/D,y/D,front


def polar(u,v,eye,ri):
    a=(1.-v)*np.pi
    r=(eye.radius/ri)*np.sin(a)
    t=u*(2*np.pi)
    return r*np.cos(t),r*np.sin(t),r,a
