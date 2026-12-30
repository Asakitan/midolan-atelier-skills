"""Midolan: one curved shirt, in standing sheet units. No image inputs.

The side-view readout is the *visible outer ruffle seam*, not bare body depth.
The transverse section, depth of the hidden back and size of the stand-off
are design decisions. We invert the fit before returning mesh/brush points.
"""
from functools import lru_cache

import numpy as np

from master import _slopes, interpolate, ease
from proportions import bands, design_z, height, neutral

# Front: cubic least-squares fit to 53 rows of the white panel, Z=586..638.
# Transfer the waist-to-cape interval to the actual standing model.
WHITE = (22.9284,39.7305,-37.3537,8.49393)
WAIST, SHOULDER = 574.,634.
# Profile: reference at the ruffle edge, lower end, upper end, sag.
LO,HI = 578.,624.
LOWER,UPPER,SAG = -42.5,-43.3,7.8
ROUND = .28
# Width of the *entire* shirt and the hidden back, in the work chart.
_BLOCK = np.array([
    [494,39.,22.], [503,40.,23.], [511,44.,26.],
    [530,50.,29.], [548,54.,31.], [566,57.,34.], [584,60.,37.],
    [600,62.,39.], [611,52.,36.], [620,36.,30.], [628,23.,23.]])
# The dark side seam, read from the two side views and registered at the belt.
_EDGE = np.array([[568,-30.7],[578,-31.],[586,-28.6],[596,-24.9],
                  [602,-22.8],[612,-19.5],[624,-16.1],[643,-10.],[672.5,-4.]])
# Continue under the belt and cape with shared end tangents, not flat clamps.
_JOIN = np.array([[568.,-37.7],[573.,-39.7],[LO,LOWER],[HI,UPPER],
                  [634.,-36.45],[649.,-28.3],[664.,-22.3],[673.,-18.5]])
_D_BLOCK,_D_EDGE,_D_JOIN = map(_slopes,(_BLOCK,_EDGE,_JOIN))
_D_JOIN[2:4,0] = (UPPER-LOWER+4*SAG*np.array([-1.,1.]))/(HI-LO)


def extent(up):
    z=design_z(up)
    sx,sy=bands(z)
    w,b=np.moveaxis(interpolate(z,_BLOCK,_D_BLOCK),-1,0)
    return w*sx,1.+(b-1.)*sy


def width(up):
    t=np.clip((np.asarray(up)-WAIST)/(SHOULDER-WAIST),0.,1.)
    return np.polynomial.polynomial.polyval(t,WHITE)


def cross(u):
    """Flat enough for a woven band, round at the centre, steep at its sides."""
    return u*u*(ROUND+(1.-ROUND)*u*u)


def chart(up):
    up=np.asarray(up)
    w,back=extent(up)
    edge=interpolate(up,_EDGE,_D_EDGE)[...,0]
    seam=interpolate(up,_JOIN,_D_JOIN)[...,0]
    # The central Hermite interval has second derivative 8*SAG/(HI-LO)^2.
    # Lock the observed seam half-way out on the white panel. The white edge
    # is a dye/cloth boundary, not the silhouette of the whole torso.
    half=np.minimum(width(up)+.28,.83*w)
    front=(seam-cross(.5)*edge)/(1.-cross(.5))
    return w,back,half,edge,front


def surface(x,up):
    """World-facing coordinates, used for the white cloth and its trim."""
    _,_,half,edge,front=chart(up)
    return front+(edge-front)*cross(x/half)


def outward(x,up):
    """Unit normal to (x,F(x,Z),Z) pointing towards the front (-Y)."""
    x,up=np.broadcast_arrays(x,up)
    _,_,half,edge,front=chart(up)
    u=x/half
    a=(edge-front)*(2*ROUND*u+4*(1-ROUND)*u**3)/half
    b=(surface(x,up+.035)-surface(x,up-.035))/.07
    return np.stack((a,-np.ones_like(a),b),-1)/np.sqrt(1.+a*a+b*b)[...,None]


def attached(x,z,lift=0.):
    """Return a trim point to atelier space after a real normal displacement."""
    up=height(z)
    side=x*bands(z)[0]
    q=np.stack(np.broadcast_arrays(side,surface(side,up),up),-1)
    q=q+np.asarray(lift)[...,None]*outward(side,up)
    return neutral(*np.moveaxis(q,-1,0))


def _half_section(up):
    w,back,b,e,f=chart(up)
    # Twelve steps across the white field, shared vertex at the lateral seam.
    u=np.linspace(0.,1.,13)
    face=np.column_stack((b*u,f+(e-f)*cross(u)))
    # The shoulder has a different depth from the frontal shirt. Match the
    # slope at the seam and arrive tangent to the rear half-ellipse.
    m=(4.-2.*ROUND)*(e-f)/b
    # Tuck the rear quarter under the waist stay. The centre line, the
    # measured white seam and the width of the panel stay put.
    cy=.13*back-10.*ease(up,600.,576.)
    k=min(.51*(w-b),.53*(cy-e)/m)
    t=np.arange(1,7)[:,None]/6.
    side=((1-t)**3*[b,e]+3*t*(1-t)**2*[b+k,e+k*m]
          +3*t*t*(1-t)*[w,cy-.31*(cy-e)]+t**3*[w,cy])
    theta=np.linspace(0.,np.pi/2,11)[1:]
    rear=np.column_stack([w*np.cos(theta),cy+(back-cy)*np.sin(theta)])
    return np.vstack([face,side,rear])


def section(z):
    """Cyclic mesh ring; the same coordinates also draw the two-dimensional study."""
    up=height(z)
    a=_half_section(up)
    ring=np.vstack([a,a[-2:0:-1]*[-1.,1.]])
    return neutral(*ring.T,np.full(len(ring),up))


@lru_cache(maxsize=1)
def levels():
    # Adapt to combined transverse/vertical curvature. Bound the measured
    # midpoint sag of the projected cloth, not just that of the placket.
    def refine(a,b):
        mid=(a+b)*.5
        sag=np.linalg.norm(_half_section(mid)-.5*(_half_section(a)+_half_section(b)),axis=1).max()
        if sag>.15 and b-a>1.:
            yield from refine(a,mid)
            yield from refine(mid,b)
        else:
            yield b
    knots=np.unique(np.r_[height(_BLOCK[:,0]),LO,HI,WAIST,SHOULDER])
    row=[knots[0]]
    for a,b in zip(knots,knots[1:]):
        row.extend(refine(a,b))
    return design_z(np.array(row)[::-1])


# Central band and four raised discs. The same pivots drive projected buttons,
# the three-dimensional rim, the tiny glint, and the shadow on the placket.
def _arc(z0,z1,depth,stations):
    up=np.linspace(z0,z1,513)
    center=np.column_stack((np.zeros(len(up)),surface(0.,up),up))
    line=center+depth*outward(0.,up)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    return design_z(np.interp(np.asarray(stations)*s[-1],s,up))


BAND = 2.12
BUTTON_PROFILES=((1.10,1.48),(2.10,2.62),(2.70,2.88),(2.54,3.61),(1.65,3.93))
BUTTONS=_arc(625.45,581.7,3.61,np.linspace(0.,1.,4))
PLEATS=_arc(634.7,572.,1.25,[0.,.16,.325,.495,.665,.84,1.])
BAND_LEVELS=_arc(636.,571.,BAND,np.linspace(0.,1.,19))


def button(z,radius,rise,angle):
    up=height(z)
    n=outward(0.,up)
    axis=np.array([0.,n[2],-n[1]])
    center=np.array([0.,surface(0.,up),up])+rise*n
    q=center+radius*(np.sin(angle)[...,None]*np.array([1.,0.,0.])+np.cos(angle)[...,None]*axis)
    return neutral(*np.moveaxis(q,-1,0))


def fold(x,z,u,v):
    """One raised leaf; the tucked ends have to pass under the bindings."""
    billow=np.sin(np.pi*v)**.7
    depth=.74+u*(2.6*v+2.1*billow)+2.4*np.sin(np.pi*u)*billow
    depth*=np.minimum(np.clip((z-499.)/10.,.15,1.),np.clip((587.-z)/6.,.15,1.))
    return attached(x,z,.885*depth)
