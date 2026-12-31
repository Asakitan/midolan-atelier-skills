"""Paired cheek hooks and a slanted collar return on the I portrait."""
import numpy as np
from ruler14 import rise

# Outward, depth and lift for the sampled jaw, cheek and collar stations.
_TURN=np.array([
    (-0.055, -0.337, 0.846),
    (-0.115, -0.328, -0.159),
    (-0.22, 0.613, 0.3),
    (-0.46, 0.719, -0.874),
    (-0.32, 0.55, -.81),
    (-0.568, -0.316, -0.776),
    (1.552, -2.266, -0.379),
    (-0.476, 0.471, -0.147),
    (0.43, -0.085, -0.267),
    (-1.066, 1.2, 0.463),
    (-2.167, 1.076, 2.388),
    (0.498, 0.857, -0.334),
])


def _turn(p):
    x,y,z=np.moveaxis(p,-1,0)
    a,d=abs(x),-y
    # Under the cheek: enclose two faces of the narrow lower tip.
    jaw=rise(d,26.,35.)*rise(z,698.,701.)*rise(z,709.2,706.7)
    lip=rise(d,43.9,45.3)*rise(z,705.5,707.8)*rise(z,714.,710.)
    # Collar: front-facing inner boundary and a slight slant toward the shoulder.
    leaf=rise(a,61.8,54.)*rise(d,20.6,25.5)*rise(z,700.,689.)
    return np.stack([
        jaw*rise(d,39.5,44.6),
        jaw*np.exp(-((a-34.)/5.)**2),
        jaw*np.exp(-((a-40.)/6.)**2),
        jaw*np.exp(-((a-46.)/7.)**2),
        lip*rise(d,45.,49.),
        lip*np.exp(-((a-33.)/4.)**2),
        leaf*rise(a,39.,30.),
        leaf*np.exp(-((a-35.)/6.)**2-((z-669.)/6.)**2),
        leaf*np.exp(-((a-42.)/8.)**2-((z-669.)/6.)**2),
        leaf*np.exp(-((a-41.)/8.)**2-((z-679.)/6.)**2),
        leaf*np.exp(-((a-49.)/9.)**2-((z-687.)/10.)**2),
        leaf*np.exp(-((a-51.)/8.)**2-((z-673.)/7.)**2),
    ],axis=-1)


def reshape(name,points):
    p=np.asarray(points,dtype=float)
    if name not in ('HairFront','HairSilk'):
        return p.copy()
    v=_turn(p)@_TURN
    x,y,z=np.moveaxis(p,-1,0)
    a=abs(x)
    # A shorter return rises out of the belly, not out of a flat chord.
    w=rise(a,42.,35.)*rise(z,676.,669.)*rise(-y,24.,31.)
    v[...,2]+=w*(.31*rise(a,34.,30.)-.08)
    if name=='HairSilk':
        # Tuck the guide strand just inside the lower leaf at its thinnest point.
        w=rise(z,673.,684.)*rise(z,726.,715.)*rise(-y,24.,26.)*rise(a,59.,53.)
        w*=rise(abs(x)-.42*(z-680.),35.4,38.)
        v[...,0]+=2.5*w
        v[...,1]+=2.8*w
    v[...,0]*=np.sign(p[...,0])
    return p+v
