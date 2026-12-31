"""Position the linen and the top of the waist stay on one vertical ruler."""
import numpy as np

from ruler14 import rise


def level(z):
    # Stand lip 578.62 -> 582.52, outer seam 541.60 -> 543.52.
    # A uniform patch leaves the lowest stud round; roll the gain off
    # *between* the other studs, keeping the front crest registered.
    z=np.asarray(z)
    change=1.92*rise(z,509.,541.)+1.98*rise(z,542.,572.)
    gain=1.-.38*rise(z,587.,594.)-.34*rise(z,601.,609.)-.28*rise(z,616.,624.)
    return z+gain*change


def lift(points):
    p=np.array(points,dtype=float,copy=True)
    p[...,2]=level(p[...,2])
    return p


# Keep the old paint coordinates attached to the cloth, especially the
# four fastenings. Strictly ordered samples; no per-pixel root solving.
_AXIS=np.linspace(495.,640.,2901)
_LIFTED=level(_AXIS)


def raw(points):
    p=np.array(points,dtype=float,copy=True)
    z=p[...,2]
    p[...,2]=np.where((z>495.) & (z<640.),np.interp(z,_LIFTED,_AXIS),z)
    return p
