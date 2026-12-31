"""On-paper arm transport. Bring the resting cuff forward on a fixed chain.

Angles act in the chest-local drawing frame. No scale or skin sliding:
the wrist is shared and a third rotation rolls the loose fingers into view.
"""
from functools import lru_cache

import numpy as np
import motion_plan as M
import ruler14 as R


# The pivots, not the apparent sleeve breadth, define the approved shoulders.
# Elbow and wrist are hidden on the sheet; interpolate the two silhouettes
# subject to a free inner cuff and a relaxed, almost vertical hand.
FALL = np.array([(-8.1,4.2,0.), (-5.5,2.45,0.), (-2.9,-2.6,-10.8)])
NAMES = ('UpperArm','Forearm','Hand')
REST = R.links()[1]


@lru_cache(maxsize=2)
def links(sign=1):
    reflect = np.array([sign,1.,1.])
    rotations = np.array([M.rxyz(*(a*[1.,sign,sign])) for a in FALL])
    span = np.einsum('rij,rj->ri', rotations, np.diff(REST,axis=0)*reflect)
    chain = np.vstack([REST[0]*reflect, REST[0]*reflect+np.cumsum(span,axis=0)])
    return rotations,chain


def drop(part,points):
    """Rest sketch and later skin share the same 40-point black/white seam."""
    p = np.asarray(points,dtype=float)
    sign = np.sign(p[...,:1])
    flip = np.concatenate((sign,np.ones_like(p[...,1:])),axis=-1)
    q = p*flip
    rot,arm = links()
    def rigid(i):
        return arm[i]+(q-REST[i])@rot[i].T
    z = q[...,2:]
    if part=='Sleeves':
        seat = q+(rigid(0)-q)*R.rise(z,654.,624.)
        position = seat+(rigid(1)-seat)*R.rise(z,553.,503.)
    elif part=='Cuffs':
        position = rigid(1)
    elif part=='Hands':
        position = rigid(2)+(rigid(1)-rigid(2))*R.rise(z,435.,464.)
    else:
        raise ValueError(part)
    return position*flip


def release(name, f, side):
    """Free up the return swing, but never flare the opposite arm in greeting."""
    if name in ('Walk','Run','Turn'):
        return M.window(f,0.,15.,104.,120.)
    if name=='Wave' and side=='R':
        return M.window(f,2.,26.,94.,119.)
    if name=='Peace' and side=='L':
        return M.window(f,2.,32.,91.,119.)
    if name=='Step':
        return M.window(f,9.,34.,87.,115.)
    return 0.


def pose(name,f,world):
    """Change basis once, then re-seat the tail in its animated parent.

    The v015 arm rotations are already absolute, not additive. At take-off
    recover those world rays; at joins the new bind is exactly neutral.
    """
    arms=[]
    for side,sign in (('L',1.),('R',-1.)):
        rot,chain=links(sign)
        gain=release(name,f,side)
        parent=world['Clavicle.'+side]
        line=[M.transform(parent,chain[0])]
        for key,r,start,end in zip(NAMES,rot,chain,chain[1:]):
            bone=key+'.'+side
            transform=world[bone].copy()
            basis=transform[:3,:3]@M.partial(r.T,gain)
            transform[:3,:3]=basis
            transform[:3,3]=line[-1]-basis@start
            line.append(M.transform(transform,end))
            world[bone]=transform
        arms.append(line)
    return np.array(arms)


def frame(name,f):
    """A single drawing trajectory for the three walking sheets and the rig."""
    import kinetic15
    d=kinetic15.frame(name,f)
    d['arms']=pose(name,f,d['world'])
    return d
