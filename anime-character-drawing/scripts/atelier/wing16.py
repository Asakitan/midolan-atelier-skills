"""Front linen volume after waist16.lift, shared by the shirt and placket."""
import numpy as np


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _rail(z):
    return 3.25*_rise(z, 583., 610.)*_rise(z, 634., 617.)


def reshape(name, points):
    """In standing coordinates. The sleeve seat, belt and neckline keep their axes."""
    q = np.array(points, dtype=float, copy=True)
    if name not in ('Torso', 'Placket'):
        return q
    x, y, z = np.moveaxis(q, -1, 0)
    a, d = np.abs(x), -y
    # Sweep the return round the armhole on a sloping meridian. The broader
    # dome and short dart meet without opening the side of the waist stay.
    # Keep the width broad across the top of the darts. A single
    # peaked radial bump pinches the silhouette at a three-quarter view.
    sweep = _rise(z,571.,610.)*_rise(z,647.,622.)
    depth = d+.385*(z-612.)*_rise(d,5.,15.)
    wing = _rise(a,18.,32.2)*_rise(depth,5.,24.)
    wing *= (1.-.18*_rise(d,28.,41.))*(1.-.23*_rise(z,617.,603.)*_rise(d,34.,21.))
    dart = _rise(z,582.,595.)*_rise(z,610.,595.)*_rise(a,19.,34.)*_rise(d,10.,24.)
    roll = _rise(a,14.,32.)*_rise(depth,5.,20.)*(10.+5.*_rise(depth,42.,18.))
    q[...,0] += np.sign(x)*(14.4*sweep*wing+1.28*dart)
    q[...,1] -= sweep*roll*(1.-.59*_rise(d,17.5,32.5))+_rail(z)*_rise(d,17.,39.)
    return q


def register(name, points):
    """Restore the narrow central stud seats before waist16.raw; side ink uses U."""
    if name != 'Placket':
        return points
    q = np.array(points, dtype=float, copy=True)
    q[..., 1] += _rail(q[..., 2])*_rise(np.abs(q[..., 0]), 10., 7.)
    return q
