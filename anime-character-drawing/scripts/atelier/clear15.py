"""Optional chest-local arm rotations for the three v015 movement studies.

Input arm=(Q,U,F,H,curls,fan) contains four absolute rest-to-chest rotations.
No mesh, Blender state, previous frame or body-space translations are used.
"""
from math import pi, sin
from motion_plan import rxyz


def _ease(x, a, b):
    t = min(1., max(0., (x-a)/(b-a)))
    return t*t*(3.-2.*t)


def angles(name, f, stride, side):
    """X (forward is negative), reflected Y (adduction is positive), Z."""
    sign = 1. if side == 'L' else -1.
    swing = sign*stride['swing']
    drive = stride['drive']
    if name == 'Run':
        phase = sign*drive*sin(pi*(f-20.)/10.)
        rear = _ease(-swing+.13*phase,0.,1.)
        return ((-2.4*rear, sign*3.2*rear, 0.),
                (.5*rear, -sign*1.3*rear, 0.),
                (0., 0., 0.))
    if name == 'Walk':
        phase = sign*drive*sin(pi*(f-23.)/14.)
        rear = _ease(-swing+.08*phase,0.,1.)
        return ((-3.05*rear, sign*4.55*rear, 0.),
                (-2.6*rear, sign*1.0*rear, 0.),
                (1.0*rear, 0., 0.))
    if name == 'Turn':
        rear = drive*_ease(-swing,-.21,.71)
        return ((-.55*rear, sign*2.25*rear, 0.),
                (.2*rear, -sign*1.6*rear, 0.),
                (0., 0., 0.))
    return ((0.,0.,0.),)*3


def arm(name, f, stride, side, chain):
    """Rotate a fixed-length upper arm, forearm and wrist in that order."""
    q, u, v, h, curls, fan = chain
    a, b, c = angles(name, f, stride, side)
    fore = rxyz(*b)
    return q, rxyz(*a)@u, fore@v, fore@h@rxyz(*c), curls, fan


def adjust(name, f, stride, upper):
    return dict(upper, arms={s: arm(name,f,stride,s,chain)
                             for s,chain in upper['arms'].items()})
