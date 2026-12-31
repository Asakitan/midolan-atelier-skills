"""Kite's cropped haircut: a shallow undercut, an offset part and a windward return."""
import numpy as np


def _rise(x, low, high):
    t = np.clip((x-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def _crown(plan, close):
    # The part leans towards the roots of the fastened forelock.
    top = float(plan['design']['head_sections'][-1][0]) + 15.
    a = 2.*np.pi*np.arange(80)/80.
    forward, side = np.cos(a), np.sin(a)
    # End behind the free temple rails, including at oblique angles.
    brow = _rise(forward, .10, .71)
    nape = -63. + 4.3*np.sin(3.*a+.26) + 3.4*np.cos(6.*a-.44)
    fringe = 44. + 7.*np.cos(3.*a+1.6) - 3.*np.sin(6.*a-.5)
    bottom = nape + (fringe-nape)*brow
    v = np.sin(np.linspace(0., 1.55, 33))[:, None]
    y = bottom + v*(top-bottom)
    high = _rise(y, 57., top)
    shoulder = np.clip((y-13.)/(top-13.), 0., 1.)
    r = np.sqrt(1.-shoulder**2)*(1.+.074*shoulder**3)
    taper = _rise(-y, 4., 74.)
    # Keep the back light at the neck; the long planes take over before the rim.
    spread = 1. + .018*np.sin(3.*a+.8*v) - .011*np.cos(5.*a-1.2*v)
    base = 6.*high - .8*taper
    x = base + 89.5*side*r*spread*(1.-.20*taper)
    z = -10. + (93.-2.5*forward)*forward*r*spread*(1.-.15*taper)
    if plan['design'].get('calibration'):
        z+=_rise(forward,.28,.89)*8.*r
        x*=.974
    part = 9. + .075*z
    y -= 8.5*np.exp(-np.hypot(x-part, 2.)/9.)*_rise(y, 67., 97.)
    y += high*np.min((top-y)[high>0.]/high[high>0.])
    shell = np.stack((x, y, z), axis=-1)
    lining = shell.copy()
    lining[..., 0] = base + .934*(x-base)
    lining[..., 2] = -10. + .934*(z+10.)
    lining[..., 1] += 1.1 - 4.2*_rise(y, 8., 98.)
    return close(np.concatenate((lining[::-1], shell)))


def locks(plan, lock, layer):
    """Reuse the approved paper tangents and extents; do not eyeball new tips."""
    for guide in plan['design']['guides']:
        if guide['layer']==layer:
            data=np.asarray(guide['stations'],float)
            yield lock(guide['id'],guide['tint'],data[:,:3],data[:,3],data[:,4],guide['across'])


def bob(plan, lock, close):
    yield 'Crown', 'Head', 'cap', _crown(plan, close)
    yield from locks(plan,lock,'rear')
