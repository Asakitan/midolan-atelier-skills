"""Left-foot greeting step, 30 Hz. Input frames 0..120, XYZ grids and degrees."""
from math import cos, radians, sin, sqrt

import numpy as np


# Supporting points on the fitted sole, heel to toe. Each transition angle
# is where consecutive points have equal world height under leg_rig.pose.
# (down-pitch in degrees, resting XYZ in standing grids, Toe.L weight)
_CONTACTS = (
    (0.,       (17.933736, -29.864306, 0.),       .51766163),
    (7.457577, (16.787685, -32.550290, .301713),  .76033133),
    (8.312579, (15.674837, -32.667365, .324243),  .74308956),
    (9.152028, (14.694275, -49.256526, 2.368161), 1.),
)


def _pivot(p, weight, down):
    """Point relative to the ankle after the toe lag and whole-foot roll."""
    x, y, z = p
    angle = radians(down)
    # Transverse normal to the oblique metatarsal axis (1, .27, 0).
    n = 1. / sqrt(1. + .27**2)
    along = n * (y + 29.46555 - .27 * (x - 18.8))
    s, c = sin(-.24 * angle), cos(-.24 * angle)
    sweep = weight * n * ((c - 1.) * along - s * (z - 8.))
    rise = weight * (s * along + (c - 1.) * (z - 8.))
    y, z = y - 15. + sweep, z - 31.5 + rise
    s, c = sin(angle), cos(angle)
    return np.array([x - 20.6 - .27 * sweep, c*y - s*z, s*y + c*z])


def _roll(down):
    # Each new support inherits the preceding support's final translation:
    # never snap the newly loaded toe back to its unrolled XY coordinates.
    delta = np.zeros(3)
    for start, point, weight in reversed(_CONTACTS):
        if down > start:
            delta += _pivot(point, weight, start) - _pivot(point, weight, down)
            down = start
    return delta


def _ease(f, start, end):
    t = min(1., max(0., (f - start) / (end - start)))
    return t**3 * (10. + t * (6.*t - 15.))


def step(f):
    """Ankle offset relative to rest; positive pitch raises the toes."""
    if f <= 30 or f >= 88:
        return np.zeros(3), 0.
    # First rock onto the ball, then briefly onto the toe. Return with a
    # shallower pitch so the ball, not the toe tip, takes the initial load.
    up = _ease(f, 44., 59.)
    settle = _ease(f, 59., 76.)
    # A cubic push puts the last support change (9.15 degrees) at frame
    # 40, instead of bridging the ball and toe between two baked samples.
    heel = min(1., (f - 30.) / 13.5)
    down = (11. * heel**2 * (3. - 2.*heel) * (1. - up)
            + 5.1 * settle * _ease(f, 88., 76.))
    pitch = 8. * up * (1. - settle) - down
    planted = _roll(down)
    # Only the airborne arc travels. Elevation leads pitch and forward
    # reach; the knee is already returning as the ankle finishes its sweep.
    arc = np.array([_ease(f, 41.5, top) * _ease(f, 79., top)
                    for top in (53., 61., 56.)])
    return planted + arc * (np.array([1.5, -28., 22.]) - planted), pitch
