"""Rolling contact of the v014 sock mesh. Pitch in degrees; one grid = 2 mm."""
from bisect import bisect_right
from math import cos, radians, sin

import numpy as np


# Lower envelope of Legs' left Foot/Toe vertices through a pitch sweep.
# Entry angle, neutral x/y/z in grids and actual Toe weight. At flat stance
# forefoot and heel share z=0; the sign of the tilt picks the active end.
_PATCHES = np.array([
    (-60.0000000000, 10.4418694973, -54.3930865824, 5.4643051699, 1.0000000000),
    (-58.9571166364, 10.2318096906, -53.2349832356, 4.3037864380, 1.0000000000),
    (-37.9894044245, 14.7041743621, -50.8616454899, 2.7999749873, 1.0000000000),
    (-19.6028132597, 14.6942753345, -49.2565259337, 2.3681614548, 1.0000000000),
    ( -9.1520295402, 15.6748369336, -32.6673649251, 0.3242432722, 0.7430895567),
    ( -8.3126672881, 16.7876854539, -32.5502902269, 0.3017130657, 0.7603313327),
    ( -7.4575784257, 17.9337356240, -29.8643056303, 0.0000000000, 0.5176616311),
    (  0.0000000000, 19.2286018282,  19.3002689630, 0.0000000000, 0.0000000000),
    (  9.8633558320, 19.2288514227,  21.4996263385, 0.3824000014, 0.0000000000),
    ( 20.5765947285, 19.2289464176,  23.5368702561, 1.1472000042, 0.0000000000),
    ( 27.6321350343, 19.2289818078,  25.4435092211, 2.1453287918, 0.0000000000),
])
_START = _PATCHES[:, 0].tolist()
_REST = _PATCHES[:, 1:4]
_ANKLE = np.array((20.6, 15., 31.5))
_BALL = np.array((18.8, 31.54957 - .705 * 86.54625803129767, 8.))
_AXIS = np.array((1., .27, 0.))
_AXIS /= np.linalg.norm(_AXIS)
_ARM = _REST - _BALL
_RADIAL = _PATCHES[:, 4:] * (_ARM - np.outer(_ARM @ _AXIS, _AXIS))
_TANGENT = _PATCHES[:, 4:] * np.cross(_AXIS, _ARM)


def _posed(i, pitch):
    """Skin the active material point about the oblique toe axis, then ankle."""
    a = radians(pitch)
    point = _REST[i] + (cos(.24*a) - 1.) * _RADIAL[i] + sin(.24*a) * _TANGENT[i]
    x, y, z = point - _ANKLE
    c, s = cos(a), sin(a)
    return _ANKLE + (x, c*y + s*z, c*z - s*y)


def _anchors():
    # At a changeover the two points simultaneously touch. Fix the incoming
    # point where the outgoing pose put it, not where it was in rest space.
    fixed = _REST.copy()
    flat = _START.index(0.)
    for step in (-1, 1):
        for i in range(flat + step, len(fixed) if step > 0 else -1, step):
            prev = i - step
            angle = _START[max(i, prev)]
            fixed[i] = fixed[prev] + _posed(i, angle) - _posed(prev, angle)
    fixed[:, 2] = 0.
    return fixed


_FIXED = _anchors()


def support(pitch, sign=1):
    """Ankle displacement from flat stance, before yaw. +pitch lifts toes.

    +1 is left and -1 right. Apply the same Rz(yaw) to this displacement
    and the foot, holding the flat world anchor and world yaw while planted.
    """
    if not -60. <= pitch <= 35.:
        raise ValueError("Pitch outside the measured sole envelope [-60, 35]")
    if pitch == 0.:
        return np.zeros(3)
    i = bisect_right(_START, pitch) - 1
    offset = _FIXED[i] - _posed(i, pitch)
    offset[0] *= sign
    return offset
