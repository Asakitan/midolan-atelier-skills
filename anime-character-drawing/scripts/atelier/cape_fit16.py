"""Turn up the outer corner of each front petal, not the shoulder joint."""
import numpy as np


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def bell(points, *, inverse=False):
    """Project a 39-grid bell from the knot. Undo this for sewn lining strokes.

    The farther rim descends below the collar but its back still has to
    clear the centre placket. A coupled fall and forward sweep achieves
    that without moving the clasp or lifting the whole yoke.
    """
    x,y,z=np.moveaxis(np.asarray(points),-1,0)
    drop,reach=.304,.272
    delta=np.maximum(0.,676.-z)/(1.+drop if inverse else 1.)
    scale=1.+.207*_rise(delta,.6,15.2)
    if inverse:
        return np.stack((x/scale,y+reach*delta,z+drop*delta),-1)
    return np.stack((x*scale,y-reach*delta,z-drop*delta),-1)


def reshape(name, points):
    """One common field over the standing patterns, before the sleeve recut."""
    p = np.asarray(points, dtype=float)
    if name=='Jabot':
        return bell(p)
    if name not in ('Collar', 'Torso', 'Placket'):
        return p.copy()
    x, y, z = np.moveaxis(p, -1, 0)
    a = np.abs(x)
    # Leave the flared bell and the point of the bust alone. Soften the
    # slope through the first scallop; release the second before the arm.
    span = _rise(z, 630., 643.)*_rise(z, 664., 649.)
    turn = _rise(a, 17., 34.)*_rise(a, 52., 34.)*_rise(-y, 20., 32.)*span
    lift = _rise(a, 18., 35.)**2*_rise(a, 56., 41.)*_rise(-y, 17., 24.)*span
    return p + np.stack((-2.65*np.sign(x)*turn, .54*turn, 3.08*lift), axis=-1)
