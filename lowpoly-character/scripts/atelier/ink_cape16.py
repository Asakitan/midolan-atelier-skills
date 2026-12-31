"""Trace the white collar, scalloped yoke and linen bell in their own sewn charts."""
import numpy as np

from linen import BELL, rim
from cape_fit16 import bell as facing

PAPER = np.array([254., 253., 252.])
FOLD = np.array([236., 234., 237.])
CAST = np.array([210., 205., 215.])
INK = np.array([32., 29., 36.])
WOOL = np.array([13., 12., 16.])
PLANE = np.array([24., 23., 29.])
SILK = np.array([197., 194., 201.])


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _mix(a, b, t):
    return a+(b-a)*t[:, None]


def chart(name):
    """Four values per standing vertex, interpolated by surface14._blocks."""
    if name == 'Collar':
        v, u = np.divmod(np.arange(96) % 48, 6)
        wings = np.column_stack((0.*u, u/5., v/7., 0.*u))
        i, j = np.divmod(np.arange(720), 80)
        # Interpolate the orbit on the circle, not through a 2-pi wrap.
        cuts = np.array([0., .042, .15, .31, .50, .69, .85, .958])
        a = (j//8+cuts[j % 8])*(np.pi/5.)
        return np.vstack((wings, np.column_stack((1.+0.*i, i, np.sin(a), np.cos(a)))))
    if name == 'Jabot':
        # The folded wings (48 vertices) and clasp (16) share a white facing.
        closure = np.zeros((64, 4))
        closure[:48, 0], closure[48:, 0] = 2., 3.
        # Keep the cross in the original linen drawing, not a camera plane.
        bell = [(np.cos(a), i, x, z) for i, row in enumerate(BELL)
                for a in np.arange(28)*(np.pi/14.) for x, _, z in (rim(row, a),)]
        return np.vstack((closure, bell))


def _slit(p):
    # A common edge for the two rear turns and the white band beneath them.
    z = p[:, 2]
    half = 3.82-.126*np.clip(z-645.5, 0., 8.7)+2.53*_rise(z, 645.5, 641.5)
    return np.abs(p[:, 0])-half


def _collar(p, section, row, s, c):
    y = p[:, 1]
    a = np.arctan2(np.abs(s), c)
    phase = (a*(5./np.pi)) % 1.
    crown = np.sqrt(4.*phase*(1.-phase))
    # One small turned facet per lobe. A line with slightly stronger pressure
    # at the belly follows the entire folded edge including both side returns.
    t = np.clip((row-3.47-.26*np.cos(3.*a))/2.48, 0., 1.)
    d = phase-.33-.239*t-.059*np.sin(2.*a)
    radius = .15*(4.*t*(1.-t))**.78
    blade = _rise(d+radius, -.021, .021)-_rise(d-radius, -.021, .021)
    blade *= np.where(a < np.pi/5., .86, .56)*_rise(y, 38., 8.)
    wool = _mix(WOOL, PLANE, .31*blade)
    # The side station spacing is shorter; compensate the stitch's footprint.
    width = (.059+.024*crown)*(1.+.35*_rise(a, .84, 1.3)*_rise(a, 2.3, 1.7))
    thread = _rise(np.abs(row-6.49), width+.055, width-.055)
    # Lift the thread before the tangent. A bright return here otherwise
    # makes a disconnected hook on both shoulders in the front silhouette.
    pressure = 1.-.98*_rise(a, 1.15, 1.247)*_rise(a, 1.88, 1.64)
    # Lift the silver thread over white linen; bring it back over dark sleeves.
    pressure *= .105+.895*_rise(a, .50, .91)
    wool = _mix(wool, SILK, thread*pressure)
    # The white strip behind the open bell continues to the placket.
    end = _rise(-y, 32., 36.)*_rise(p[:, 2], 649.5, 648.6)
    band = _mix(PAPER, CAST, .54*_rise(p[:, 2], 646.8, 644.3))
    wool = _mix(wool, band, end*_rise(_slit(p), -.20, -.51))
    stand = _mix(PAPER, FOLD, .24+.76*_rise(y, -21., 4.))
    stand = _mix(stand, INK, _rise(row, .31, .14))
    wool = _mix(stand, wool, _rise(row, 1.88, 1.97))
    u, v = row, s
    lapel = _mix(PAPER, FOLD, .46*_rise(v-.26*u, .19, .12))
    edge = np.minimum(np.minimum(u, 1.-u)*(11.6-4.5*v), 16.*np.minimum(v, 1.-v))
    lapel = _mix(lapel, INK, _rise(edge, .8, .40))
    return np.where((section < .5)[:, None], lapel, wool)


def _jabot(p, face, row, x, z):
    # face = cos(azimuth) on the cone. Disjoint tags 2 and 3 denote bow and clasp.
    bell = _mix(PAPER, FOLD, .40*_rise(face, .56, .47))
    bell = _mix(bell, CAST, _rise(face, -.12, -.19))
    bell = _mix(bell, FOLD, .54*_rise(row, 2.20, 2.12))
    # Keep the stem open through the crossbar and leave air under the clasp.
    stem = np.maximum(np.abs(x)-1.02, np.abs(z-607.30)-5.75)
    bar = np.maximum(np.abs(x)-3.86, np.abs(z-609.13)-.92)
    d = np.minimum(stem, bar)-.13*_rise(np.abs(stem-bar), .44, .0)
    cross = _mix(INK, PAPER, _rise(d, -.48, -.69))
    bell = _mix(bell, cross, _rise(d, .20, -.061)*(face > .48))
    bell = _mix(bell, INK, _rise(np.abs(row-4.24), .222, .091))
    bell = _mix(bell, PAPER, _rise(row, 4.45, 4.63))
    bell = _mix(bell, INK, _rise(row, 5.12, 5.34))
    bell = _mix(bell, FOLD, _rise(row, 5.9, 6.12))

    # The opening exposes two charts: the reverse of the cone (rows 3-4)
    # and its turned lining (7 down to 6). Carry one stroke across both.
    a, height = np.abs(p[:, 0]), p[:, 2]
    lining = _mix(PAPER, FOLD, .15+.12*_rise(height, 651.8, 654.1))
    turn = height-(645.98+.000062*a**4)
    hem = _rise(np.abs(turn), .264, .085)*_rise(a, 15., 14.3)*_rise(row, 5.95, 6.04)
    gap = _slit(p)
    # Paired outer stitches continue the opening around a single tapered tuck.
    # End them on the hem, clear of the two original placket rails below.
    edge = gap-2.36-.025*(height-649.)
    outer = _rise(np.abs(edge), .31, .10)*_rise(turn, -.13, .12)
    tuck = p[:, 0]+.39-.042*(height-648.)
    pull = _rise(height, 647.6, 651.8)*_rise(height, 655.4, 653.1)
    crease = _rise(np.abs(tuck), .12+.17*pull, .09)*pull
    lining = _mix(lining, PAPER, _rise(gap, .07, -.08))
    ink = np.maximum(_rise(np.abs(gap), .375, .135), hem*_rise(edge, -.18, .08))
    lining = _mix(lining, INK, np.maximum(ink, np.maximum(.89*outer, .80*crease)))
    bell = _mix(bell, lining, _rise(face, .11, -.12)*_rise(height, 657., 655.))

    # A white facing over the folded wings and the raised knot. The two
    # lapels meet in a single peak tangent to the small curved bell cap.
    flap = height-678.31+1.21*np.hypot(a, .42)
    cap = (height-675.14+.144*a*a)/np.hypot(1., .288*a)
    ridge = _rise(np.abs(flap), .51, .21)*_rise(a, 6.65, 4.65)
    arc = _rise(np.abs(cap), .35, .116)*_rise(a, 5.44, 4.21)
    facing = _mix(PAPER, FOLD, .29*_rise(flap, .2, .56))
    facing = _mix(facing, INK, np.maximum(ridge, arc))
    return np.where((face < 1.5)[:, None], bell, facing)


def shade(name, rgb, p, n, *fields):
    """A flat sewn wash replaces the old highlights, with no view-space relighting."""
    if name == 'Collar':
        out = _collar(p, *fields)
    elif name == 'Jabot':
        out = _jabot(facing(p,inverse=True), *fields)
    else:
        return rgb.copy()
    return (out/255.).astype(rgb.dtype, copy=False)
