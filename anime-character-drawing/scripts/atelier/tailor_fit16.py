"""One standing-sheet field for blouse, cape and sleeves, before arm posing."""
import numpy as np


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def reshape(name, p, strength=1.):
    """Tuck the cloth, not the shoulder joint. Strength 0..1; 2 mm per unit."""
    out = np.array(p, dtype=float, copy=True)
    if name not in ('Sleeves', 'Torso', 'Collar'):
        return out
    x, y, z = np.moveaxis(out, -1, 0)
    a = np.abs(x)
    # Start tangent to the arm's outer half at the approved shoulder pivot.
    axis = 47.6 + (654.37-z)*(24.8/125.64)
    cap = _rise(a-axis, 0., 18.)
    # Below the cap take up ease over the whole flank, not a single meridian.
    chest = _rise(a, 27., 71.)
    shift = cap + (chest-cap)*_rise(z, 654.37, 612.)
    # The relaxed forearm turns in and forward. Take the extra allowance
    # from the side dart, and release the opposing inner sleeve over it.
    if name == 'Torso':
        dart = _rise(a, 27., 41.)*_rise(np.abs(y), 29., 9.)
        shift += .36*dart*_rise(z, 577., 600.)*_rise(z, 635., 611.)
    elif name == 'Sleeves':
        inner = _rise(axis-a, 0., 11.)
        shift *= 1.-.55*inner*_rise(z, 553., 592.)*_rise(z, 630., 603.)
    weight = _rise(z, 510., 604.)*_rise(z, 685., 654.)
    out[..., 0] = x - np.sign(x)*(6.8*strength)*weight*shift
    return out
