"""Obsidian irises and white enamel lashes, in the standing eye master's frame."""
import numpy as np

from master import OPEN_IN, OPEN_OUT, M, TIP_X, TIP_RX, LASH_IN, LASH_OUT, blade, ease, ribbon
from proportions import STANDING
from ruler14 import HEAD_SCALE


# Shared by the vector study and the atlas. Record both ends of each arc
# in degrees and unit-disc radii, then the half-width and sRGB swatch.
ARCS = ((28., 148., .78, .85, .096, [19, 24, 39]),
        (34., 92., .807, .886, .047, [33, 46, 72]),
        (46., 70., .846, .871, .018, [77, 99, 135]),
        (75., 82., .858, .875, .013, [112, 125, 155]),
        (109., 144., .879, .814, .015, [63, 61, 83]))
# Unequal fans: outer angle and inward lean in degrees, two radii, pen, tint.
FIBRES = ((37., 1.8, .742, .845, .007, [67, 92, 127]),
          (42., 2.6, .688, .885, .011, [81, 122, 171]),
          (46., 1.2, .714, .856, .006, [147, 179, 214]),
          (55., -3., .611, .876, .009, [90, 115, 160]),
          (59., -2., .737, .899, .012, [144, 171, 208]),
          (67., -1., .694, .884, .006, [89, 105, 142]),
          (75., 1.5, .605, .870, .008, [103, 131, 180]),
          (82., 2., .750, .898, .006, [146, 159, 182]),
          (106., 2., .714, .891, .009, [101, 93, 135]),
          (113., 3., .646, .878, .007, [110, 93, 142]),
          (124., -2., .731, .851, .012, [152, 127, 158]),
          (131., -3., .672, .865, .006, [83, 79, 118]))
GLINTS = ((-.432, -.361, .048, .065, -.24, [249, 249, 253]),
          (-.325, -.484, .016, .019, 0., [212, 217, 233]),
          (.483, .456, .027, .035, .28, [238, 247, 254]),
          (.593, .383, .015, .018, .04, [215, 226, 244]),
          (.316, .741, .013, .016, .12, [206, 225, 246]))
CROSS = ((.954, .039), (.94, .043))
CROSS_COLOR = [255, 254, 251]


def meet(t):
    """Free canthi in D176, y down. Interpolate the two corners under the arc."""
    arch = 4.*t*(1.-t)
    return 11.+4.4*t+7.8*arch, arch


def blink_ribbon(x, v):
    """Carry both round caps with their corner. Lean only the tall white nib."""
    t = np.clip((x-OPEN_IN)/(OPEN_OUT-OPEN_IN), 0., 1.)
    down, arch = meet(t)
    root = ribbon(np.clip(x, 45., TIP_X))[0]
    height = down+1.4+(1.-.13*arch)*(v-root)
    return x-.14*np.maximum(root-v-11.5, 0.), height


def closed_ribbon(x, v):
    """I00, before projection. Each edge shares one root and one crest station."""
    u = np.clip((x-45.)/(TIP_X-45.),0.,1.)
    arc = 4.*u*(1.-u)
    base = ribbon(np.clip(x,45.,TIP_X))[0]
    return x+4.8+2.6*u, 17.4+5.3*u+2.8*arc+(1.36+.28*arc)*(v-base)


def _over(c, tint, opacity):
    c += (np.asarray(tint) - c) * opacity[:, None]


def sclera(down):
    """Same white on the moving globe and the orbital cup. Input in drawing units."""
    c = np.broadcast_to([255., 249., 247.], (len(down), 3)).copy()
    _over(c, [234., 219., 224.], ease(down, -9., -22.))
    _over(c, [255., 244., 243.], ease(down, 22., 39.))
    return c / 255.


def iris(u, v):
    """Pressure paths in unit chord coordinates. Neither pen direction is mirrored."""
    c = np.broadcast_to([11., 11., 15.], (len(u), 3)).copy()
    r = np.hypot(u, v)
    _over(c, [8., 8., 11.], ease(np.hypot(u/.48, (v+.105)/.68), 1., .91))

    # A broken blue reflection confined to the bottom of the black disc.
    # The short strokes drift independently of the rim, never making a ring.
    angle = np.degrees(np.arctan2(v, u))
    for a, b, r0, r1, width, tint in ARCS:
        t = np.clip((angle-a)/(b-a), 0., 1.)
        pressure = 4.*t*(1.-t)
        gap = np.abs(r-r0-(r1-r0)*t)
        _over(c, tint, ease(pressure*width-gap, -.007, .007)*ease(pressure, 0., .1))
    for end, lean, r0, r1, half, tint in FIBRES:
        t = np.clip((r-r0)/(r1-r0), 0., 1.)
        gap = r*np.abs(np.radians(angle-end-lean*(1.-t)**2))
        pressure = (4.*t*(1.-t))**.7
        _over(c, tint, ease(pressure*half-gap, -.007, .007)*ease(pressure, 0., .14))
    _over(c, [8, 8, 11], ease(r, .923, .941))

    # One shared light, not mirrored gems. Hard marks without a bloom pass.
    for x, y, a, b, lean, tint in GLINTS:
        d = np.hypot((u-x-lean*(v-y))/a, (v-y)/b)
        _over(c, tint, ease((1.-d)*a, -.007, .007))
    # White cross measured on the drawing, before the meridian turns away.
    for (x, y), (length, half) in zip(((u, v), (v, u)), CROSS):
        t = np.abs(x)/length
        pen = half*np.sqrt(np.maximum(0., 1.-t*t))
        _over(c, CROSS_COLOR, ease(pen-np.abs(y), -.006, .006)*ease(t, 1., .987))
    return c / 255.


def _globe(side, p):
    # v014+ vertices are already pivot-relative, prior to the mounted cant.
    # Invert M.pigment once; the parallax term vanishes at the chord ring.
    x, back, up = p.T / (STANDING.k*HEAD_SCALE)
    inset = -back-M.arm
    cap = inset >= 0.
    c = sclera(-up)
    u = (x[cap]+side*M.reflection*M.rest_ratio*inset[cap])/M.iris_radius
    c[cap] = iris(u, -up[cap]/M.iris_radius)
    return c


# Column knots of orbits.lashes, including both elliptical end caps.
_X = np.r_[45.-5.*np.cos(np.linspace(.045, np.pi/2, 10)),
           np.linspace(45., 83., 14)[1:], 85.,88.,90.,91.,92.,93.,94.,96.,99.,
           np.linspace(101., TIP_X, 16),
           TIP_X+TIP_RX*np.sin(np.linspace(0., np.pi/2-.085, 9)[1:])]
_, _LOW, _HIGH = blade((_X-LASH_IN)/(LASH_OUT-LASH_IN))


def chart(name):
    """Meridian, height and back-face flag; both eyes share the lash shape."""
    if name == 'Lashes':
        across = np.array([0., .08, .5, .93, 1., 1., .5, 0.])
        y = _LOW[:, None] - (_LOW-_HIGH)[:, None]*across
        sheet = np.column_stack((_X.repeat(8), y.ravel(),
                                 np.tile([0.,0.,0.,0.,0.,1.,1.,1.], len(_X))))
        return np.tile(sheet, (2, 1))


def _distance(x, y, contour):
    """Perpendicular pen width even on the steep sides of the white crest."""
    # The rounded inner return can exceed 2 sheet units. The search
    # margin must cover the broadest pen plus the anti-aliased edge.
    margin = 3.1
    d2 = np.full_like(x, margin**2)
    for i in range(len(_X)-1):
        j = np.flatnonzero((x > _X[i]-margin) & (x < _X[i+1]+margin))
        a, b = x[j]-_X[i], y[j]-contour[i]
        dx, dy = _X[i+1]-_X[i], contour[i+1]-contour[i]
        t = np.clip((a*dx+b*dy)/(dx*dx+dy*dy), 0., 1.)
        d2[j] = np.minimum(d2[j], (a-t*dx)**2 + (b-t*dy)**2)
    return np.sqrt(d2)


def lashes(x, y, back):
    foot = _distance(x, y, _LOW)
    crest = _distance(x, y, _HIGH)
    pressure = 1.23*np.interp(x, [40., 52., 78., 92., 115., 133., 150.],
                            [1.54, 1.67, 1.39, 1.28, 1.46, 1.13, 1.29])
    line = np.minimum(foot-.12, crest)-pressure
    fill = ease(line, -.26, .26)*(back == 0.)
    c = np.broadcast_to([21., 16., 25.], (len(x), 3)).copy()
    _over(c, [255, 254, 253], fill)
    _over(c, [233, 231, 239], fill*ease(foot, 2., 1.6))
    arc = 52.2+.026*(y+26.)**2
    _over(c, [79, 24, 38], fill*ease(x, arc+1.2, arc+.67))
    _over(c, [141, 37, 48], fill*ease(x, arc+.13, arc-.34))
    glint = np.hypot((x-46.6)/3.1, (y+26.7+.19*(x-46.6))/.48)
    _over(c, [234, 140, 136], fill*ease(glint, 1.4, .65))
    return c / 255.


def shade(name, rgb, p, n, *fields):
    if name == 'Lashes':
        return lashes(*fields)
    if name in ('EyeLeft', 'EyeRight'):
        return _globe(-1 if name == 'EyeLeft' else 1, p)
    return rgb
