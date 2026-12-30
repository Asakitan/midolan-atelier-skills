"""Walk and Run in a translating frame, 30 Hz, +Z up, forward = -Y.

Distance is the position of the travelling origin, not a joint offset. Only
a free foot can change its flat-foot world mark. The measured sole supplies
the local ankle correction for a rolling contact. Units: 2 mm; angles: deg.

Timing and compression reference, adapted to the silhouette:
https://pmc.ncbi.nlm.nih.gov/articles/PMC13245910/ (Fig. 1, I-J)
https://pmc.ncbi.nlm.nih.gov/articles/PMC8375508/ (Fig. 6)
"""
from math import cos, pi, radians, sin, sqrt
from typing import NamedTuple

import numpy as np

from sole15 import support


# Lengths from leg_rig.HIP, KNEE, ANKLE. Keep this module importable without
# the DCC; the drawing, cloth driver and the two-bone solver use one path.
_REACH = sqrt(3.**2+12.**2+215.**2) + sqrt(4.4**2+21.**2+203.5**2)
_GRAVITY = 9.81 / (.002 * 30.**2)


def _unit(t):
    return max(0., min(1., t))


def _ease(t):
    t = _unit(t)
    return t*t*(3.-2.*t)


def _gate(t, a, b, c, d):
    return _ease((t-a)/(b-a))*_ease((d-t)/(d-c))


def _integral(f, start, end):
    """Exact integral of a cubic velocity ramp, including its steady tail."""
    t = _unit((f-start)/(end-start))
    return (end-start)*t**3*(1.-.5*t) + max(0., f-end)


def _distance(run, f):
    if run:
        return 34.*(_integral(f, 7., 27.) - _integral(f, 86., 111.))
    return 17.*(_integral(f, 5., 29.) - _integral(f, 88., 114.))


class _Mark(NamedTuple):
    hit: float
    off: float
    distance: float
    heel: float
    toe: float


def _marks(run):
    """Absolute footprints. The last two land at the same station."""
    if run:
        start, step, count, support_time = 21., 10., 9, 7.6
        lead, heel, toe = 94., 7., 33.
        left, right, last = 18.6, 9., 112.
    else:
        start, step, count, support_time = 24., 14., 6, 17.2
        lead, heel, toe = 127., 13., 31.
        left, right, last = 27.2, 11.5, 110.
    tracks = [[_Mark(0., right, 0., 0., 13.)], [_Mark(0., left, 0., 0., toe)]]
    for i in range(count):
        f = start+step*i
        anchor = _distance(run, f)+lead
        off = f+support_time
        if run and i == count-2:
            off = f+11.1   # Return to double support while braking.
        if i == count-1:
            anchor, off = _distance(run, 120.), 120.
        tracks[i%2].append(_Mark(f, off, anchor, heel, toe if off < 120. else 0.))
    tracks[count%2].append(_Mark(last, 120., _distance(run, 120.), 4., 0.))
    return tracks


_TRACKS = (_marks(False), _marks(True))


def _swing(u, rise, heel, rate_out, rate_in, sign):
    """Continue toe-off, dorsiflex through passing, lower into heel strike."""
    low, high = 1.31*rise, 1.23*heel
    if u < .17:
        v = u/.17
        angle = -rise-(low-rise)*_ease(v)-rate_out*.17*v*(1.-v)**2
    elif u > .85:
        v = (1.-u)/.15
        angle = heel+(high-heel)*_ease(v)+rate_in*.15*v*(1.-v)**2
    else:
        # Carry the ankle between the two roll extrema, not along the
        # ground envelope: its toe/heel slope switch would kink free flight.
        w = _ease((u-.17)/.68)
        rear, front = support(-low,sign), support(high,sign)
        offset = rear*(1.-w) + front*w
        offset[2] -= rear[2]*w*(1.-w)
        return -low+(low+high)*w, offset
    return angle, support(angle,sign)


def _foot(run, f, station, sign):
    marks = _TRACKS[run][int(sign > 0)]
    settle, push, roll = (2.3, 3.8, 1.8) if run else (3.6, 6.8, 1.45)
    for i, a in enumerate(marks):
        if f <= a.off:
            h = _unit(1.-(f-a.hit)/settle)
            t = _unit(1.-(a.off-f)/push)
            angle = a.heel*h*h*(2.4-1.4*h) - a.toe*t*t*(3.-roll-(2.-roll)*t)
            offset = support(angle, sign)
            offset[1] += station-a.distance
            return offset, angle, 0., True
        b = marks[i+1]
        if f >= b.hit:
            continue
        span = b.hit-a.off
        u = (f-a.off)/span
        angle, offset = _swing(u, a.toe, b.heel, roll*a.toe*span/push, .6*b.heel*span/settle, sign)
        # Leave and reacquire a stationary ground mark. Skew the sweep late:
        # early heel recovery should fold the shin, not throw the knee forward.
        step = b.distance-a.distance
        q = u**3*(10.-15.*u+6.*u*u)
        q += (.46 if run else .48)*(_ease(u)-q)-(2.7 if run else 1.8)*u**4*(1.-u)**2
        offset[1] += station-a.distance-step*q
        gain = min(1., step/(680. if run else 476.))
        offset[0] += sign*(4.5 if run else 3.)*16.*u*u*(1.-u)**2
        # Recovery is high soon after release; skim ahead for the next plant.
        if run:
            recovery = (u/.3)**3*((1.-u)/.7)**7
            offset[2] += 51.*(.20+.80*gain)*recovery
            # Both soles clear the floor on the two baked flight frames.
            # Zero value and slope at each contact preserve the measured roll.
            release = _gate(f-a.off,0.,.8,1.,5.)
            arrival = _gate(b.hit-f,0.,1.7,1.7,5.5)
            offset[2] += _gate(f,14.,18.,91.,96.)*(10.*release+7.*arrival)
        else:
            recovery = (729./16.)*u*u*(1.-u)**4
            offset[2] += 23.*(.35+.65*gain)*recovery
        offset[2] += (6. if run else 8.)*(.5+.5*gain)*(729./16.)*u**4*(1.-u)**2
        return offset, angle, 0., False


def _bounce(time):
    """Run: ballistic flight, then a C2 elastic stance through compression."""
    half, air = 3.8, 1.2
    t = time % 10.
    if t > 2.*half:
        return -16.+.5*_GRAVITY*(air**2-(t-2.*half-air)**2)
    # Match height, velocity and acceleration of the two flight arcs.
    h = 16.
    v = _GRAVITY*air*half
    a = -_GRAVITY*half**2
    c6 = (a-v)/8.-(v/2.-h)
    c4 = v/2.-h-2.*c6
    c2 = h-c4-c6
    u = ((t-half)/half)**2
    return -16.-h+u*(c2+u*(c4+u*c6))


def _soft_min(a, b, width):
    return min(a,b)-max(0.,width-abs(a-b))**3/(6.*width**2)


def _constrain(p, tilt, feet, drive):
    """Limit pelvis height, never drag a planted foot to shorten its reach."""
    x,y,z = map(radians,tilt)
    # Rz Ry Rx of (sign*28, 2, 15) about the pelvis head.
    u, v = 2.*cos(x)-15.*sin(x), 2.*sin(x)+15.*cos(x)
    reach = _REACH-(.7+1.15*drive)
    for side,sign in (('L',1.),('R',-1.)):
        d = sign*28.*cos(y)+v*sin(y)
        hx = p[0]+d*cos(z)-u*sin(z)
        hy = p[1]+4.+d*sin(z)+u*cos(z)
        hz = 435.+v*cos(y)-sign*28.*sin(y)
        ax,ay,az = feet[side][0]
        vertical = sqrt(reach**2-(hx-sign*20.6-ax)**2-(hy-15.-ay)**2)
        limit = 31.5+az+vertical-hz
        p[2] = _soft_min(p[2],limit,.01+2.5*drive)


def sample(name, f):
    """Evaluate a fractional 30 Hz frame. Positive swing leads with the right leg."""
    if name not in ('Walk','Run'):
        raise ValueError('Expected Walk or Run')
    f = max(0.,min(float(f),120.))
    run = name=='Run'
    station = _distance(run,f)
    feet = {'L':_foot(run,f,station,1.), 'R':_foot(run,f,station,-1.)}
    if run:
        phase = pi*(f-21.)/10.
        drive = _gate(f,3.,22.,88.,112.)
        swing = cos(phase+pi/10.)*_gate(f,13.,24.,84.,103.)
        load = sin(phase-.10)
        x = -7.2*load*drive+11.*_gate(f,3.,11.,13.,21.)
        z = (_bounce(f-21.)*_gate(f,13.,21.,91.,102.)
             -11.*_gate(f,3.,11.,14.,20.)-11.*_gate(f,92.,98.,102.,114.))
        tilt = np.array([3.0,2.0*load,5.3*cos(phase+.25)])*drive
    else:
        phase = pi*(f-24.)/14.
        drive = _gate(f,3.,21.,96.,116.)
        swing = cos(phase+pi/14.)*_gate(f,13.,26.,85.,103.)
        load = sin(phase-.30)
        x = -14.2*load*drive+6.*_gate(f,3.,11.,14.,23.)
        z = -(10.+7.8*cos(2.*phase-.57))*_gate(f,4.,19.,97.,113.)
        tilt = np.array([1.1,2.7*load,4.6*cos(phase+.11)])*drive
    p = np.array([x,0.,z])
    _constrain(p, tilt, feet, drive)
    return dict(p=p,tilt=tilt,feet=feet,heading=0.,distance=station,
                drive=drive,swing=swing)
