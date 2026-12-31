"""Hymme cel acting. No edits to the four eyelid bones or their neutral weights."""
import numpy as np

import hymme16
from ink_eyes16 import chart, closed_ribbon
from master import M, ease, orbital
from proportions import STANDING


def _contact(q, head, triangles):
    """Sample the actual shut lid, not the undeformed corneal sphere."""
    tri = head[triangles]
    keep = ((tri[:, :, 2].max(1)>70.) & (tri[:, :, 1].min(1)<108.) &
            (tri[:, :, 1].max(1)>34.) & (tri[:, :, 0].min(1)<170.) &
            (tri[:, :, 0].max(1)>34.))
    a, b, c = tri[keep].transpose(1, 0, 2)
    u, v = b-a, c-a
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    good = np.abs(det)>1.e-9
    det[~good] = 1.
    x = q[:, 0, None]-a[:, 0]
    y = q[:, 1, None]-a[:, 1]
    s = (x*v[:, 1]-y*v[:, 0])/det
    t = (y*u[:, 0]-x*u[:, 1])/det
    active = good & (s>=0.) & (t>=0.) & (s+t<=1.)
    z = np.where(active, a[:, 2]+s*u[:, 2]+t*v[:, 2], -np.inf).max(1)
    if not np.isfinite(z).all():
        raise ValueError('Closed lash lost its supporting socket')
    return z


def closed_delta(head, triangles, lashes, blink):
    """Return a Lashes-only, pre-armature key delta in standing grids.

    Inputs: neutral Head and Lashes vertex arrays in the enlarged grid,
    Head loop triangles (indices), and the existing blink_rig module.
    Apply Basis + delta*SCALE at I00 only, with full ordinary blink. The
    lid controls translate, so subtract their already-bound sweep once.
    """
    face = STANDING.local(hymme16.inverse(head))
    wing = STANDING.local(hymme16.inverse(lashes))
    ids, move = blink._skin(face, 1, taper=True)
    face[ids] += move
    ids, move = blink._lashes(wing, 1, socket=(face, triangles))
    x, v, back = chart('Lashes')[ids].T
    goal = orbital(M.band(), np.column_stack(closed_ribbon(x, v)))
    # Wide outer sweep clears the temporal fold; embed the black return.
    goal[:, 2] = _contact(goal, face, triangles)
    goal[:, 2] += np.tile([1.5,2.45,2.93,2.5,1.56,-1.3,-1.55,-1.3], len(ids)//8)
    goal[:, 2] += 6.6*(1.-back)*ease(x, 120., 142.)
    delta = goal-wing[ids]-move
    both = np.vstack((delta, delta*[-1.,1.,1.]))
    return both[:, [0,2,1]]*[1.,-1.,-1.]*(STANDING.k*hymme16.HEAD_SCALE)
