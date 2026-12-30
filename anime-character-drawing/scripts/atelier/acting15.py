"""Analytic upper-body tracks on the v014 rest. One sample, no past state.

Angles are degrees in the body frame (+X=L, -Y=forward, +Z=up).
spine/chest/neck/head are relative to their parents. Q,U,F,H are *total*
rotation deltas in the chest frame, for Clavicle, UpperArm, Forearm, Hand.
Each acts on its own v014 segment; do not multiply Q into U/F/H again.

Phrasing, not captured motion: gait-specific elbow bend (doi:10.1242/jeb.197228),
head/shoulder damping (doi:10.1242/jeb.024927), gaze-led turns (PMID 28884336).
All amplitudes and timings below are tuned for this dress and its long hair.
"""
from functools import lru_cache
from math import atan2, cos, degrees, hypot, pi, radians, sin

import numpy as np
import motion_plan as M


@lru_cache(maxsize=1)
def _rest():
    from ruler14 import links
    # Sagittal inclination and lateral spread of the actual three rest rays.
    return tuple((degrees(atan2(-y,-z)), degrees(atan2(x,hypot(y,z))))
                 for x,y,z in np.diff(links()[1],axis=0))


def _ray(index, side, pitch, flare, roll):
    """Carry a rest ray in a sagittal arc; roll in the moving ray frame."""
    if pitch==flare==roll==0.:
        return np.eye(3)
    p,a = _rest()[index]
    frame = M.rxyz(x=-p-pitch) @ M.rxyz(y=-side*(a+flare))
    rest = M.rxyz(x=-p) @ M.rxyz(y=-side*a)
    return frame @ M.rxyz(z=side*roll) @ rest.T


def _angles(m):
    return np.degrees((atan2(m[2,1],m[2,2]),atan2(-m[2,0],hypot(m[2,1],m[2,2])),
                       atan2(m[1,0],m[0,0])))


def _phrase(name, f, stride):
    """Swing is keyed to the planted foot. Quadrature staggers the soft parts."""
    d,s = float(stride['drive']),float(stride['swing'])
    h = radians(stride['heading'])
    if name=='Turn':
        q = .70*d*cos(5.*h)
    else:
        first, step = (20.,10.) if name=='Run' else (23.,14.)
        q = d*M.window(f,11.,24.,85.,105.)*sin(pi*(f-first)/step)
    return d,s,q,h


def _trunk(name, f, d, s, q, h):
    """Target the ribcage and skull in heading space; let the neck stabilise."""
    pulse = s*s-q*q
    breath = M.window(f,0,26,91,120)*(.63+.28*sin((f-9.)*pi/36.))
    if name=='Turn':
        # The first glance precedes the skull, then ribs, then the supporting
        # foot. Reacquire the destination before the last planted step.
        glance = M.window(f,.5,6.,9.,21.)
        look = M.window(f,2.5,15.,80.,107.)
        lead = M.window(f,5.,19.,81.,109.)
        settle = M.nod(f,94.,107.,119.)
        track = sin(3.*h)*d
        chest = (1.5*d+.42*pulse+.94*settle, -1.3*d+.5*q, 4.6*lead-1.6*s-.9*settle)
        head = (1.3*look-.66*track+1.3*settle, -2.1*look+.66*track,
                12.6*look+1.9*track-2.4*settle)
        gaze = (9.*glance+2.3*look+2.4*d*cos(3.*h)-3.4*settle, .4*look-.86*track)
        peaks = (32.,92.)
    elif name=='Run':
        launch = M.nod(f,2.,15.,33.)
        coast = M.nod(f,88.,104.,119.)
        aim = M.window(f,3.,12.,91.,113.)
        chest = (9.9*d+2.6*launch-1.8*coast+.84*pulse, 1.35*q+.68*s, -7.6*s+1.38*q)
        head = (2.7*d+2.2*launch+.6*coast-.56*pulse, .43*q-.45*s, -1.5*s-.68*q)
        gaze = (.85*s+.35*q, 1.6*aim-.75*pulse+.62*coast)
        peaks = (12.,98.)
    elif name=='Walk':
        # A glance to the side, led by the eyes and not by the shoulders.
        glance = M.window(f,34.,40.,49.,64.)
        look = M.window(f,38.,53.,59.,77.)
        land = M.nod(f,93.,107.,119.)
        chest = (2.6*d+.4*pulse+land, .88*q+.38*s, -3.95*s+.67*q+.5*look)
        head = (.86*d-.56*look+.95*land-.27*pulse, .36*q+.85*look,
                4.6*look-.85*s-.41*q)
        gaze = (4.7*glance-2.3*M.nod(f,57.,63.,74.)+.63*s, .5*d-.68*look-.32*pulse)
        peaks = (23.,82.)
    else:
        raise ValueError(name)
    return np.array(chest),np.array(head),np.array(gaze),sum(M.eyelids(f,t) for t in peaks),breath


def _fingers(name, f, side, d, s, q):
    """Ulnar fingers gather first, thumb follows. Unfold with a softer tail."""
    run = name=='Run'
    turn = name=='Turn'
    target = ((.665,.681,.713,.758,.792) if run else
              (.11,.056,.106,.157,.217) if turn else (.14,.09,.138,.193,.246))
    fan = (.035 if run else .21 if turn else .105)*d*(.86-.16*s)
    values=[]
    for i,lag in enumerate((3.6,2.7,1.8,.9,0.)):
        shift = lag+(.6 if side<0 else 0.)
        active = M.window(f,2.+shift,17.+shift,96.+shift,115.+shift)
        a = (lag+.44)*(.20 if run else .155)
        trail = s*cos(a)+q*sin(a)
        values.append(target[i]*active*(.72+.25*d+(.058 if run else .106)*trail))
    return tuple(values),fan


def _arm(name, f, side, d, swing, quad, h):
    """Clavicle leads, humerus follows, wrist trails the elbow reversal."""
    s,q = side*swing,side*quad
    if name=='Run':
        lift = M.window(f,2.,21.,93.,117.)
        fold = M.window(f,4.,22.,95.,118.)
        # Elbow gathers at the forward catch, opens during the pass.
        pull = 2.3*lift + 1.24*s-.66*q
        lead = 4.1*s-1.24*q+1.44*lift
        high = 1.2*d+19.7*s-2.5*q
        wide = 3.05*lift-1.0*s+.46*q
        fore = 70.1*fold+29.9*s+4.6*q+3.35*(s*s-q*q)
        inside = -13.5*fold-6.5*s-1.6*q
        pronate = -8.2*fold+2.7*s+1.36*q
        trail = .85*fold+1.46*q-1.12*s
    elif name=='Turn':
        # The moving right glove leads across the waist. The other hand
        # opens away from the skirt, then settles after the ribcage.
        lead_hand = side<0
        sweep = M.window(f,4. if lead_hand else 9.,23. if lead_hand else 31.,
                         76. if lead_hand else 87.,111. if lead_hand else 117.)
        catch = sweep*sin(h-.45)
        pull = 1.45*sweep+.46*s-.24*q
        lead = (2.6 if lead_hand else -.35)*sweep+1.05*s-.3*q
        high = (5.4 if lead_hand else -1.6)*sweep+3.6*s+.55*q+1.6*catch
        wide = (4.6 if lead_hand else 9.1)*sweep-.75*s+.73*catch
        wide += 3.9*d*(1.-.86*sweep)
        fore = (27. if lead_hand else 4.5)*sweep+3.2*s+1.6*q-3.*catch
        inside = (-7. if lead_hand else 3.4)*sweep-1.2*s
        pronate = (-5.6 if lead_hand else 3.5)*sweep+1.32*q
        trail = (-2.8 if lead_hand else .66)*sweep+1.35*q+1.23*catch
    else:
        lift = M.window(f,3.,20.,97.,116.)
        pull = 1.1*lift+.53*s-.26*q
        lead = 2.15*s-.71*q+.45*lift
        high = -1.45*d+12.4*s-1.2*q
        wide = 2.24*lift-1.15*s+.37*q+.98*d
        fore = 1.1*d+17.6*s+3.6*q
        inside = 1.2*lift-4.7*s-1.3*q
        pronate = -2.5*lift+2.45*s+.88*q
        trail = -1.1*lift+2.4*q+.74*s
    Q = M.rxyz(y=-side*pull,z=-side*lead)
    # The wrist gets a small local turn, not the full shoulder roll.
    U = _ray(0,side,high,wide,-.36*lead)
    F = _ray(1,side,fore,inside,pronate)
    H = F @ M.rxyz(trail, side*(.9*s-.57*q), side*(1.85*q-1.3*s))
    curls,fan = _fingers(name,f,side,d,s,q)
    return Q,U,F,H,curls,fan


def upper(name, f, stride):
    """Return the upper half of Walk, Run, Turn for any real frame 0..120."""
    f=float(f)
    d,s,q,h = _phrase(name,f,stride)
    chest,head,gaze,blink,breath = _trunk(name,f,d,s,q,h)
    pelvis = M.rxyz(*stride['tilt'])
    ribs = M.rxyz(*chest)
    skull = M.rxyz(*head)
    spine = _angles(pelvis.T@ribs)*[.53,.38,.44]
    neck = _angles(ribs.T@skull)*[.45,.43,.44]
    arms = {k:_arm(name,f,side,d,s,q,h) for k,side in (('L',1.),('R',-1.))}
    # As the hand closes, bring the thumb across the radial border of the
    # index, not away from it. Release it before the fingers open.
    opposition={k:16.5*M.ramp(arms[k][-2][0],.14,.57) if name=='Run' else 0. for k in arms}
    return dict(opposition=opposition,spine=spine,chest=_angles(M.rxyz(*spine).T@pelvis.T@ribs),
                neck=neck,head=_angles(M.rxyz(*neck).T@ribs.T@skull),
                gaze=gaze,blink=blink,breath=breath,arms=arms)
