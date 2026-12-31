"""Porcelain, warm ink and the shared eye cup on the neutral v015 portrait."""
import numpy as np

from cast16 import keylight
from familiar import ear_rings
from ink_eyes16 import sclera
from master import BROW, FRECKLES, M, OPEN_IN, OPEN_OUT, TIP_TILT, TIP_X, ease, lids, ribbon, spline
from proportions import STANDING
from ruler14 import inverse


PAPER = np.array([252., 242., 245.])
_BROW = M.band().project(spline(BROW, 72))[:, :2]
_MARKS = M.band().project(FRECKLES)[:, :2]


def chart(name):
    """Continuous across cuts; only the sign of the cup coordinate matters."""
    if name == 'Head':
        # orbits.socket: four skin rings, eighteen white rings and a pole.
        # Zero on their common lip. Interpolating unsigned material IDs across
        # this shared loop would draw an extra pale stripe during a blink.
        n = 2 * (16 + 20)
        socket = np.repeat([-1., 0., 1.], [3*n, n, 18*n + 1])
        return np.r_[-np.ones(4430), socket, socket][:, None]
    if name == 'Ears':
        rows, cols = ear_rings()[1].shape[:2]
        i, j = np.indices((rows, cols))
        a = (j - 14.) * (2.*np.pi/cols)
        uv = np.stack((i/rows, np.sin(a), np.cos(a)), -1).reshape(-1, 3)
        return np.tile(np.vstack((uv, [1., 0., 1.])), (2, 1))


def _ink(c, tone, weight):
    c += (np.asarray(tone) - c) * weight[:, None]


def _fringe(c, x, y, depth, p):
    # Interpolate a receiver above the aperture, not a rectangle between
    # the brows. No cup point, white eyelash or iris is painted in this pass.
    u=x*M.band().section/np.sqrt(np.maximum(1., M.radius**2-y*y))
    foot=ribbon(np.clip(u,45.,TIP_X))[0]
    gap=M.eye_y+foot-1.4-4.*ease(u,45.,0.)+TIP_TILT*np.maximum(u-TIP_X,0.)-y
    lid=.34*ease(gap,1.5,9.)+.49*ease(gap,5.,20.)+.17*ease(gap,14.,50.)
    zone=ease(u,184.,149.)*ease(depth,47.,98.)*ease(y,141.,110.)
    receive=(1.-zone*(1.-lid))*ease(y,123.,72.)
    ids=np.flatnonzero(receive>0.)
    if not len(ids):
        return
    shadow,near=keylight().fall(p[ids])
    pressure=.78*shadow+.22*ease(shadow,.10,.94)
    ink=[218.,182.,195.]-near[:,None]*[32.,31.,35.]
    c[ids]+=np.minimum(ink-c[ids],0.)*(pressure*receive[ids])[:,None]


def _paint_face(c, horizontal, y, depth, p):
    """Positions and stroke widths on the 176-unit pupil ruler, not in UVs."""
    x = np.abs(horizontal)
    _fringe(c,x,y,depth,p)
    u, v = _BROW.T
    pen = np.sqrt(np.maximum(0., 1. - ((2.*x-u[0]-u[-1])/(u[-1]-u[0]))**2))
    _ink(c, [37, 30, 38], ease(np.abs(y-np.interp(x, u, v))-1.36*pen, .45, -.45)*pen**.28)

    # The pink cheek reads as one shape even at full-body scale. Leave
    # the six staggered grain strokes barely visible on the large portrait.
    r = np.hypot((x-96.)/44., (y-119.+.07*(x-96.))/32.)
    _ink(c, [251, 216, 224], ease(r, 1.09, .34))
    for a, b, length, lean, opacity in (
            (88.8,124.9,2.4,.41,.065), (95.2,123.5,3.7,.47,.105),
            (98.6,124.5,3.1,.55,.077), (104.7,123.8,4.6,.56,.123),
            (111.2,121.4,3.6,.68,.091), (115.1,122.9,2.9,.61,.066)):
        tap = ease(np.abs(y-b), length, .09*length)
        _ink(c, [223, 173, 188], opacity*tap*ease(abs(x-a+lean*(y-b)), 1.03, .10))

    # The lower arc is an interrupted peach line. The socket, freckles,
    # and iris all use the same inverse projection as the original eyelid.
    down = y-M.eye_y
    meridian = x*M.band().section/np.sqrt(M.radius**2-y*y)
    t = np.clip((meridian-OPEN_IN)/(OPEN_OUT-OPEN_IN), 0., 1.)
    _, _, lower, crease = lids(t)
    # Only two dry touches above the lid. The backing stretches about
    # threefold on closure; a continuous arc here becomes a second eyelid.
    inner = ease(t, .16, .24)*ease(t, .40, .32)
    outer = ease(t, .55, .65)*ease(t, .86, .76)
    _ink(c, [169, 93, 106], (.018*inner+.026*outer)*ease(abs(down-crease+2.2), .76, .01))
    # Keep the weight against the lower lip so the closing ribbon covers it.
    active = ease(t, .08, .27)*ease(t, .92, .69)
    _ink(c, [183, 103, 113], .23*active*ease(abs(down-lower-.65), 1.08, .23))
    for a, b in _MARKS:
        _ink(c, [31, 24, 31], ease(np.hypot(x-a, y-b), 2.46, 1.57))

    # A low-contrast flush, not a dark mark on the ridge or a second lip.
    _ink(c, [252, 231, 237], ease(np.hypot(horizontal/14., (y-111.)/13.), 1., .17))
    lip = np.hypot(np.maximum(0., x-5.54), y-165.-.0034*x*x)
    _ink(c, [27, 23, 29], ease(lip+.002*x*x, 1.9, 1.14))


def _ear(c, along, sine, cosine):
    # The bowl narrows beyond row eleven, short of the rising helix. A cyclic
    # coordinate keeps the opposite side of the ear free of a duplicate crease.
    j = 14. + np.arctan2(sine, cosine)*(10./np.pi)
    root = ease(along, .56, .26)
    _ink(c, [235, 201, 211], .59*root)
    fold = np.clip((along-.475)/.39, 0., 1.)**3
    hi, lo = 16.35 - 2.19*fold, 11.98 + 2.18*fold
    depth = np.minimum(hi-j, j-lo)
    active = ease(along, .11, .32)*ease(along, .879, .852)
    # A continuous rose inset instead of a white well outlined in black.
    return_light = ease(along, .40, .84)*ease(hi-j, .28, 1.42)
    _ink(c, [181, 147, 157], (.97-.13*return_light)*active*ease(depth, -.12, .12))
    _ink(c, [158, 116, 131], .24*active*ease(hi-j, .93, .16)*ease(depth, .01, .22))
    width = .101 + .064*ease(along, .47, .75)
    _ink(c, [48, 29, 39], (.71-.31*fold)*active*ease(abs(hi-j)/width, 1.61, .39))


def shade(name, rgb, p, n, *fields):
    """Absolute sRGB repaint. No new UVs and no view or pose dependency."""
    c = np.broadcast_to(PAPER, rgb.shape).copy()
    if name == 'Head':
        raw, y, depth = STANDING.local(inverse(p)).T
        cup = fields[0] > 0.
        c[cup] = 255.*sclera(y[cup]-M.eye_y)
        _ink(c, [239, 216, 226], .56*ease(depth, 93., 23.)*(~cup))
        face = (~cup) & (depth > 17.) & (np.abs(raw) < 184.) & (y > -144.) & (y < 180.)
        paper = c[face]
        _paint_face(paper, raw[face], y[face], depth[face], p[face])
        c[face] = paper
    elif name == 'Neck':
        x, y, z = p.T
        # Follow the 681.19 to 686.04 stand. Keep the pale bounce separate
        # from the short chin shadow and release its weight at the nape.
        jaw = 691.07 + .026*x*x + .20*np.maximum(y, 0.)
        cast = ease(z-jaw, -4.0, -.8)
        side = ease(y, -5., 12.)
        stand = 681.19 + 4.85*ease(abs(x), .1, 9.58)
        warmth = (.04+.16*ease(z-stand, .20, 4.45)+.03*side)*(1.-cast)
        _ink(c, [224, 151, 168], warmth)
        _ink(c, [181, 150, 161], (.63-.08*side)*cast + .12*side)
    elif name == 'Ears':
        _ear(c, *fields)
    else:
        return rgb
    return c/255.
