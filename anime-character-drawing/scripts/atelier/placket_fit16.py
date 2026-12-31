"""Widen the central linen rail; trim the discs on their own tangents."""
from functools import lru_cache

import numpy as np


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


@lru_cache(maxsize=1)
def _pivots():
    import blouse14
    import bodice as B
    import yoke_fit15
    rows = []
    for z in B.BUTTONS:
        # Match the drawing and the original stud's slightly pitched seat.
        ends = blouse14.disc(z, .25, B.BAND, np.array([0., np.pi]))
        a, b = yoke_fit15.reshape('Placket', ends)
        t = (a-b)/np.linalg.norm(a-b)
        rows.append(((a+b)*.5, t, np.cross([1., 0., 0.], t)))
    return rows


def reshape(name, points):
    """After the v015 cut. Same field for a single mark and a whole UV block."""
    p = np.asarray(points, dtype=float)
    q = p.copy()
    if name != 'Placket':
        return q
    x = p[..., 0]
    a = np.abs(x)
    # 20/54 on the portrait, 4.5/12 on the sheet. Keep the free lips still.
    q[..., 0] += .40*np.sign(x)*_rise(a, 3.7, 5.5)*_rise(a, 12., 6.65)
    for centre, tangent, normal in _pivots():
        rel = p-centre
        v = rel@tangent
        gate = _rise(np.hypot(x, v), 4.25, 2.82)*_rise(np.abs(rel@normal), .20, .43)
        # Shrink only in the plane. The shank retains its full seating depth.
        radial = x[..., None]*[1., 0., 0.] + v[..., None]*tangent
        q -= (1.-4.7/5.4)*gate[..., None]*radial
    return q
