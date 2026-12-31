"""Two anchored figure-study marks. Feet follow leg_rig.pose(offset, pitch, yaw)."""
import numpy as np


# Pelvis delta, pelvis XYZ degrees, left and right ankle XYZ deltas + yaw.
# Pitch stays zero: keep both the heel and the ball of each stocking grounded.
_MARKS={
    'I00': ((-4.,0.,-.7), (0.,1.,2.),
             (35.,-1.,0.,-19.5),(-9.2,-2.2,0.,26.)),
    'I04': ((4.,-1.,-.9), (0.,-2.,7.),
             (18.2,-6.5,0.,15.2),(-44.8,-14.5,0.,35.5)),
}
_POLES={'I00':(14.,30.),'I04':(-15.,30.)}


def knee(name,hip,ankle,sign):
    """Roll the knee pole around the hip-ankle line, not around the ankle."""
    import motion_plan as M
    angle=np.deg2rad(_POLES[name][int(sign<0)])
    rest=M.leg_guide(hip,ankle,sign)
    return hip+M.axis_angle(M.unit(ankle-hip),angle)@(rest-hip)


def _bridge(p):
    from ruler14 import rise
    # Let the two malleoli ease into the instep. Seat, toes and ball stay put.
    x,y,z=np.moveaxis(p,-1,0)
    outside=rise(np.abs(x),18.,31.)
    bone=rise(z,14.,29.+5.*outside)*rise(z,74.,30.+8.*outside)*rise(y,-26.,-9.)
    x=x+.163*bone*(x-np.sign(x)*20.8)
    return np.stack((x,y,z),-1)


def stocking(p):
    """Asymmetric calf sweep, easing to zero above the two ankle folds."""
    from ruler14 import rise
    x,y,z=np.moveaxis(np.asarray(p),-1,0)
    sign=np.sign(x)
    core=rise(z,76.,158.)*rise(z,253.,172.)
    bulge=rise(z,83.,168.)*rise(z,259.,198.)
    across=x+.113*bulge*(x-26.9*sign)+4.12*core*sign
    return _bridge(np.stack((across,y+.096*bulge*(y-15.),z),-1))


def stance(name):
    p, tilt, left, right = _MARKS[name]
    feet = {s: (np.array(mark[:3]), 0., mark[3])
            for s, mark in (('L', left), ('R', right))}
    return dict(p=np.array(p), tilt=np.array(tilt), feet=feet)
