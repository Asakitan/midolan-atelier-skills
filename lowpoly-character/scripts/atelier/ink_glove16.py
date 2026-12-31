"""Two whites on the standing sheet. The atlas supplies only the short creases."""
from functools import cache

import numpy as np

from ruler14 import rise


def _wash(base, ink, coverage):
    """Mix sRGB brush swatches in byte space, one pressure per sample."""
    return base + (np.asarray(ink) - base) * coverage[:, None]


@cache
def _frame():
    """Measure the shared wrist, four knuckles and six-flute lip in palm space."""
    from arm_plan import PALM, mount_hand
    from carriage16 import drop, links
    from cuff_fit16 import reshape
    from grace import refine_axes
    from hand_fit14 import fitted_axes, warp
    from hand_form import WRIST, digit_plan
    from motion_plan import unit
    from proportions import shape
    from ruler14 import carry
    from sleeve import panels

    plan = digit_plan()
    raw = np.vstack([plan.thumb[None], plan.joints])
    seated = mount_hand(raw.reshape(-1, 3), WRIST)
    a = fitted_axes(shape(np.asarray(seated), 'Hands').reshape(raw.shape))
    axes = refine_axes(warp(a, a, PALM))
    roots = drop('Hands', carry(axes, 'Hands'))[1:, 0]
    wrist, palm = links()[1][2:]
    down = unit(palm-wrist)
    back = unit(np.cross(down, roots[-1]-roots[0]))
    frame = np.column_stack((back, np.cross(back, down), down))
    lip = shape(panels()[1][0][-1], 'Cuffs')
    rim = drop('Cuffs', reshape('Cuffs',carry(lip,'Cuffs')))
    return wrist, frame, (roots-wrist) @ frame, (rim-wrist) @ frame


def _project(q):
    # Both coordinates are invariant along the local key (a, b, -.32).
    a, b = .85, -np.sqrt(1.-.85**2)
    x, y, z = q.T
    return -b*x+a*y, z+.32*(a*x+b*y)


def _cast(q, rim):
    """Follow the light-facing arcs, never the return behind the glove."""
    t, h = _project(q)
    u, v = _project(rim)
    edge = np.full_like(h, -np.inf)
    for i in np.flatnonzero(u > np.roll(u, 1)):
        hit = (u[i-1] <= t) & (t <= u[i])
        f = (t[hit]-u[i-1])/(u[i]-u[i-1])
        edge[hit] = np.maximum(edge[hit], v[i-1]+f*(v[i]-v[i-1]))
    return edge-h


def _hands(p, n, pigment):
    wrist, frame, roots, rim = _frame()
    mirror = np.column_stack((np.sign(p[:, 0]), np.ones_like(p[:, 1:])))
    q = (p*mirror-wrist) @ frame
    back, across, down = (n*mirror @ frame).T
    roll = rise(.96*across + .19*down - .11*back, .45, .64)
    # A short pocket between each adjacent pair; no marks on an opening shaft.
    web = np.zeros_like(down)
    for _, y, z in .5*(roots[1:]+roots[:-1]):
        pocket = rise(abs(q[:, 1]-y), 2.35, .5)*rise(abs(q[:, 2]-z-1.25), 4.6, 1.9)
        web = np.maximum(web, pocket)
    white = _wash([255.,249.,248.], [239.,232.,235.], roll)
    white = _wash(white, [216.,205.,214.], web*rise(pigment, 211., 182.))
    return _wash(white, [222.,220.,228.], rise(_cast(q, rim), -1., 1.)) / 255.


def shade(name, rgb, p, n, *fields):
    if name not in ('Hands', 'Legs'):
        return rgb
    # G separates the old dark tucks from white satin without passing on its glints.
    pigment = 255. * rgb[:, 1]
    if name == 'Hands':
        return _hands(p, n, pigment)

    x, y, z = p.T
    outer = np.sign(x) * n[:, 0]
    u = np.abs(x)
    # Keep the shin clear; the narrow cool return folds away behind the calf.
    hem = 241. - .06*(y-8.) + .005*(u-27.)**2
    roll = rise(.86*n[:, 1] - .46*outer - .18*n[:, 2], .42, .59) * rise(z, 24., 53.)
    white = _wash([244.,240.,244.], [235.,230.,237.], roll)
    white = _wash(white, [225.,223.,230.], rise(z-hem, -1.4, 1.4))

    # Follow the arch with the downward normal. Retain the four original tuck
    # accents on the leading turn, never a stripe from the instep to the sole.
    sole = rise(n[:, 2], -.25, -.57) * rise(z, 11., 7.)
    edge = rise(-y + .43*(u-18.), 35., 42.) * rise(z, 14., 8.)
    tuck = edge * rise(z, 2.5, 4.5) * rise(pigment, 218., 171.) * rise(u, 31.5, 29.)
    white = _wash(white, [244.,237.,241.], edge)
    white = _wash(white, [226.,220.,227.], sole)
    return _wash(white, [197.,181.,190.], tuck) / 255.
