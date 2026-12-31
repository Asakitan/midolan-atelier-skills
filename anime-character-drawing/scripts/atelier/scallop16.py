"""Temple relief on the E grids after hymme16.fit. No view-space offsets."""
import numpy as np
from ruler14 import rise


# Neutral handle (|x|, -y, z), directional radii and signed grid displacement.
_HANDLES=(
    (31,49,705,10,8,7,-1.02,-0.03,1.18),
    (35,46,712,11,10,8,-0.91,1.91,-2.56),
    (40,39,705,11,11,8,0.28,-0.25,3.14),
    (48,32,713,12,10,10,0.51,-0.75,0.51),
    (49,28,699,12,10,9,-0.63,2.26,1.23),
    (30,36,670,11,9,9,-0.66,3.03,-1.85),
    (41,33,675,12,11,9,2.92,2.06,2.21),
    (49,28,686,14,11,11,-2.46,0.12,-0.77),
    (54,25,672,11,9,11,-0.25,0.16,-0.88),
    (58,25,664,10,7,8,-1.62,4.82,2.36),
    (63,23,675,10,9,10,0.82,2.61,-1.1),
    (67,17,687,12,11,10,-2.01,0.08,0.44),
    (72,12,670,11,9,10,-1.18,1.06,1.21),
    (61,14,661,10,9,7,2.27,-1.25,-0.29),
)


def reshape(name,points):
    p=np.asarray(points,dtype=float)
    q=p.copy()
    if name not in ('HairFront','HairSilk'):
        return q
    x,y,z=np.moveaxis(p,-1,0)
    u,s=abs(x),np.sign(x)
    # Shape both sides of the cheek-facing leaf and lift the returning edge.
    front=rise(y,0.,-20.)*rise(z,708.,682.)*rise(u,18.,27.)
    outer=rise(u,34.,67.)
    tip=rise(z,681.,663.)
    hook=rise(u,24.,37.)*rise(u,73.,43.)*rise(z,664.,690.)
    q[...,0]+=s*front*(2.85*(1.-outer)-4.25*outer*tip+7.72*hook)
    q[...,1]+=front*(1.8+2.5*outer)
    lip=rise(u,32.,66.)*rise(z,661.,674.)
    q[...,2]+=front*(3.4*np.exp(-((u-26.)/11.)**2)+7.05*lip)

    # Fold the two ear-side hooks together above the collar.
    back=rise(y,-12.,10.)*rise(z,692.,670.)*rise(u,30.,56.)*rise(u,112.,103.)
    q[...,0]-=s*back*.43*(y-4.)
    q[...,1]-=back*.27*(y+10.)
    q[...,2]+=back*.48*(687.-z)
    # Round the cheek tips and the turning edge, keeping both lips together.
    x,y,z=np.moveaxis(q.copy(),-1,0)
    u,s=abs(x),np.sign(x)
    keep=rise(z,726.,714.)*rise(-y,4.,16.)*rise(u,85.,74.)*rise(u,20.,27.)
    for a,b,c,rx,ry,rz,dx,dy,dz in _HANDLES:
        w=keep*np.exp(-((u-a)/rx)**2-((y+b)/ry)**2-((z-c)/rz)**2)
        q[...,0]+=s*dx*w
        q[...,1]+=dy*w
        q[...,2]+=dz*w
    return _swept(q)


def _swept(points,depth=21.6,lift=6.4,inner=4.75):
    """Seat the wing and the jaw return behind the far cheek in profile."""
    p=np.asarray(points)
    x,y,z=np.moveaxis(p,-1,0)
    a=np.abs(x)
    fade=rise(z,718.,733.)*rise(z,783.,757.)*rise(y,12.,-13.)
    sweep=rise(a,69.,101.)*fade
    bias=rise(a,66.,82.)*rise(a,106.,84.)*rise(y,-5.,-32.)*fade
    jaw=rise(-y,28.,44.)*rise(a,18.,28.)*rise(z,695.,700.)*rise(z,708.,704.)
    out=p.copy()
    out[...,1]+=depth*sweep+inner*bias+jaw*(5.6-1.6*rise(a,34.,28.))
    out[...,2]+=lift*sweep
    return out
