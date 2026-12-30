"""Ten alternating steps through one positive turn; grids and 30 Hz frames.

Plan each foot on the floor first. Only the unweighted foot changes its
placement; its ankle and heading are then pulled back into the moving root.
"""
from math import cos, pi, radians, sin, sqrt

import numpy as np

from sole15 import support


_BEATS = (6., 19., 31., 41., 51., 60., 69., 79., 89., 101., 114.)
_SIDES = (('L', 1), ('R', -1))
_LENGTH = sqrt(3.**2 + 12.**2 + 215.**2) + sqrt(4.4**2 + 21.**2 + 203.5**2)


def _ease(f, a, b):
    u = min(1., max(0., (f-a)/(b-a)))
    return u*u*(3.-2.*u)


def _heading(f):
    # Integrate a smooth angular velocity, with a small acceleration through
    # the back view. The first and last support intervals are deliberately long.
    start, end = _BEATS[0], _BEATS[-1]
    lead = 24.
    t = max(0., min(f-start, end-f))
    u = min(1., t/lead)
    area = lead*u**3*(1.-.5*u) + max(0., t-lead)
    angle = 360.*area/(end-start-lead)
    angle -= 4.*sin(radians(angle))
    return angle if f <= 60. else 360.-angle


def _phase(f):
    # Hermite phase: crossing a beat must not snap the lateral hip speed.
    i = min(9, max(0, int(np.searchsorted(_BEATS, f))-1))
    a, b = _BEATS[i:i+2]
    u = min(1., max(0., (f-a)/(b-a)))
    p = 2.*(b-a)/(b-_BEATS[i-1]) if i else 0.
    q = 2.*(b-a)/(_BEATS[i+2]-a) if i < 9 else 0.
    return i + u*u*(3.-2.*u) + u*(1.-u)*((1.-u)*p-u*q)


def _rotate(angle, x, y):
    c, s = cos(radians(angle)), sin(radians(angle))
    return c*x-s*y, s*x+c*y


def _landing(i, sign):
    # Aim at the middle of the next support, with a small turnout to clear
    # the opposing great toe. The final two steps recover the original stance.
    if i >= 8:
        return 360., 20.6
    mid = .5 * (_BEATS[i+1] + _BEATS[i+2])
    return _heading(mid) + sign, 39.


def _foot(f, sign, heading):
    angle, span = 0., 20.6
    pitch = lift = 0.
    grounded = True
    for i in range(0 if sign > 0 else 1, 10, 2):
        # One full frame of double support. An integer lift and landing
        # preserve the keyed plant even when this take is sampled at 30 Hz.
        a, b = _BEATS[i]+1., _BEATS[i+1]
        if f <= a-3.:
            break
        dest, width = _landing(i, sign)
        if f >= b+2.5:
            angle, span = dest, width
            continue
        t = min(1., max(0., (f-a)/(b-a)))
        step = _ease(t, 0., 1.)
        arc = 16.*t*t*(1.-t)**2
        angle += (dest-angle)*step
        span += (width-span)*step + 2.5*arc
        # Release on the ball; lead the next contact with the heel. The
        # support map rotates with the flat footprint, not the moving body.
        pitch = (-8.*_ease(f, a-3., a+.45)*_ease(t, .60, .12)
                 + 4.5*_ease(t, .60, .95)*_ease(f, b+2.5, b-.2))
        lift = arc * (11.5 + .65*(b-a-8.))
        grounded = not a < f < b
        break
    yaw = angle-heading
    dx, dy, dz = support(pitch, sign)
    x, y = _rotate(yaw, sign*span+dx, 15.+dy)
    return np.array([x-sign*20.6, y-15., lift+dz]), pitch, yaw, grounded


def _cap(delta, tilt, feet, drive):
    """Lower the hip only if the actual rolled ankle needs extra slack."""
    for label, sign in _SIDES:
        y, z = _rotate(tilt[0], 2., 15.)
        z, x = _rotate(tilt[1], z, sign*28.)
        x, y = _rotate(tilt[2], x, y)
        ankle = feet[label][0] + (sign*20.6, 15., 31.5)
        dx = x + delta[0] - ankle[0]
        dy = y + delta[1] + 4. - ankle[1]
        reach = _LENGTH - (.55 + .55*drive)
        limit = ankle[2] + sqrt(reach*reach-dx*dx-dy*dy) - 435. - z
        gap = max(0., .7-abs(limit-delta[2]))
        delta[2] = min(delta[2], limit) - gap*gap/2.8


def sample(name, f):
    """Ankle offsets, pelvic motion and counter-swing in the root's frame."""
    if name != 'Turn':
        raise ValueError('Expected Turn')
    heading = _heading(f)
    drive = _ease(f, 1., 11.)*_ease(f, 119., 109.)
    phase = pi*_phase(f-.5)
    gather = _ease(f, 1., 8.)*_ease(f, 22., 8.)
    catch = _ease(f, 103., 114.)*_ease(f, 119., 114.)
    load = -sin(phase+.18*pi)*drive
    stride = -sin(phase)*drive
    bend = cos(2.*phase-.22*pi)*drive
    feet = {label: _foot(f, sign, heading) for label, sign in _SIDES}
    # Shorten the lateral transfer at peak cadence, easing back out on exit.
    sway = 7.2 + 1.65*cos(radians(heading))
    p = np.array([sway*load - 3.*gather, -2.25*drive - 1.5*bend,
                  -4.6*drive - 1.45*bend - 1.9*gather - 2.*catch])
    tilt = np.array([1.25*drive+.38*bend, -.84*load,
                     .85*drive + 2.14*stride - 2.7*gather + 1.4*catch])
    _cap(p, tilt, feet, drive)
    return dict(p=p, tilt=tilt, heading=heading, distance=0., feet=feet,
                swing=.74*stride, drive=drive)
