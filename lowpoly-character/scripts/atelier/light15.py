"""Silent 28 s lens plan; no scene, model, drawing or I/O dependencies.

Same shot(i, f) return contract as atelier/motion_reel.py. In either aperture
call lens.camera(pose, region=(centre, h*viewport_width/1080, h), pixels=1080).
With contiguous backgrounds the two portrait apertures need no visible split.
"""
from math import cos, radians, sin

W, H, LEFT = 1920, 1080, 748
NAMES = ('Idle', 'Wave', 'Peace', 'Step', 'Walk', 'Run', 'Turn')
STILLS = (('正面', 0), ('斜侧', 42), ('侧面', 90), ('背面', 180))


def ease(f, a, b):
    u = min(1., max(0., (f-a)/(b-a)))
    return u*u*u*(10. + u*(6.*u-15.))


def lens_basis(pose):
    # World sheet -> drawing x, y-down, depth. Roll intentionally zero.
    a, b, _ = map(radians, pose)
    c, s, q, t = cos(a), sin(a), cos(b), sin(b)
    return (c, -s, 0.), (-s*t, -c*t, -q), (-s*q, -c*q, t)


def wide(a, b, lead=0.):
    # A positive lead leaves space at screen right. No automatic recentering
    # on a bouncing pelvis, changing hem or moving tip of the hair.
    x, y, _ = lens_basis((a, b, 0))[0]
    return (a, b, 0.), (lead*x, lead*y, 419.), 990.


def still_lens(yaw):
    # A separate four-view pose on a 1:2 rectangle. Neutral frame, zero pitch.
    return (yaw, 0., 0.), (0., 33., 419.), 930.


def _apertures(i, f):
    t = ease(f, 5., 115.)
    if i == 0:
        a = -3.*ease(f, 48., 115.)
        return wide(a, 5.), ((39.-28.*t, 1.5, 0.), (0., -10., 647.+24.*t), 445.-64.*t)
    if i == 1:
        k = ease(f, 5., 38.) * ease(f, 116., 84.)
        return wide(-3.-9.*t, 5.), ((-19.+11.*t, 2., 0.),
                                     (-24.-37.*k, -43., 593.+53.*k), 555.-68.*k)
    if i == 2:
        k = ease(f, 9., 45.) * ease(f, 115., 87.)
        return wide(-12.+26.*t, 5.), ((17.-11.*t, 1., 0.),
                                       (19.+22.*k, -45., 595.+62.*k), 553.-111.*k)
    if i == 3:
        k = ease(f, 4., 44.) * ease(f, 115., 76.)
        return wide(14.+48.*t, 5.+2.*t, 27.*t), ((45.+17.*t, 7., 0.),
                                                 (-8., -5., 249.-25.*k), 605.-72.*k)
    if i == 4:
        arc = ease(f, 1., 49.)
        return wide(23.+39.*arc, 4.+3.*arc, -12.*arc), ((147., 3., 0.), (0., 35., 531.), 698.)
    if i == 5:
        return wide(84., 6.5, -9.), ((43., 2., 0.), (0., 18., 518.), 722.)
    if i == 6:
        # Neither view tracks heading. At local 60 the left is a true reverse.
        return wide(0., 5.), ((39., 1.5, 0.), (0., 12., 535.), 686.)
    raise IndexError(i)


def shot(i,f):
    """Leave headroom for the actual animated locks, not just the arm joints."""
    left,(p,c,h)=_apertures(i,f)
    if i==0:
        shift=-52.+29.*ease(f,5.,115.)
    elif i==1:
        shift=36.+37.*ease(f,16.,41.)*ease(f,110.,82.)
    elif i==2:
        shift=-32.-37.*ease(f,15.,47.)*ease(f,111.,83.)
    elif i==3:
        shift=-53.
    else:
        shift=-18. if i in (4,5) else 0.
    return left,(p,tuple(a+shift*x for a,x in zip(c,lens_basis(p)[0])),h)


def xy(point, lens, width=LEFT, pixels=H):
    pose, centre, height = lens
    r, d, _ = lens_basis(pose)
    v = tuple(x-y for x, y in zip(point, centre))
    u, y = (sum(a*b for a, b in zip(axis, v)) for axis in (r,d))
    return width*.5 + pixels*u/height, pixels*.5 + pixels*y/height


def glints(lens, distance):
    """Broad alternating inlays lie flat on z=0. No screen-space scrolling.

    'distance' is the real scalar cumulative travel, not the pelvis shift.
    Keys do not change when passing the repeat boundary; offstage spans may
    be culled. Fade the floor to zero at the right edge of the wide view.
    """
    period = 435.
    for k in range(-5, 6):
        j = k-int(distance//period)
        y = j*period + distance
        for sign in (-1., 1.):
            x = 113.*sign
            mid = y + (82. if sign < 0 else -47.)
            span = 58. if j%2 else 94.
            yield tuple(xy((x+dx, mid+dy, 0.),lens) for dx,dy in
                        ((-33., -span+11.), (33., -span-11.), (33., span-11.), (-33., span+11.)))
