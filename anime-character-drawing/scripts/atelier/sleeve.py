"""A hanging bishop sleeve: one meridian frame from the shoulder through the cuff.

Sheet units, x right, y back, z up. The cloth can bias forward of the arm
without moving the skeleton. The black gather and the white return share a
ring, not two intersecting tubes. Param.v measures arc length on each panel.
"""
from functools import cache
from math import tau

import numpy as np

from master import _slopes, ease, interpolate
from arm_plan import BINDING, ELBOW_Z, HEM, SHOULDER, WRIST_Z, spine
from proportions import neutral, shape

# Standing Z, lateral radius and fore/aft radius. Fullness belongs to
# radii around the forearm; it must never drag the arm or the wrist back.
_CUT = np.array([
    (SHOULDER[2], 6., 10.), (650., 9.6, 14.2), (643., 12.5, 18.2),
    (632., 13.1, 19.1), (614., 13.9, 19.6), (596., 14.6, 20.5),
    (569., 15.9, 21.9), (ELBOW_Z, 17.6, 23.6), (500., 19.0, 26.4),
    (480., 20.3, 27.8), (469., 20.8, 28.1), (461., 19.1, 25.2),
    (BINDING, 14.9, 19.55), (448., 15.65, 20.9), (WRIST_Z, 20.6, 28.3),
    (420., 24.2, 33.1), (HEM, 28., 38.8)])
_HEIGHTS = np.union1d(_CUT[:,0], [624,605,584,550,517,490,475,465,457,
                                  455,451,444,438,426,414])[::-1]
_N = 40


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _reflect(x, normal):
    return x - (2 * np.dot(x, normal) / np.dot(normal, normal)) * normal


def _axis(z):
    """Carry one frame through shoulder, elbow, binding, wrist and cuff."""
    point, direction = spine(z)
    tangent = _unit(direction)
    # Integrate speed per unit of drop. No extrapolation through a loose
    # fold or quarter-turned cuff, and no restarts at material changes.
    xi, weight = np.polynomial.legendre.leggauss(4)
    half = -np.diff(z)/2.
    sample = z[:-1] - (xi[:,None]+1.)*half
    speed = np.linalg.norm(spine(sample)[1],axis=-1)
    arc = np.r_[0.,np.cumsum(half*(weight@speed))]

    # Double reflection on the common spine (Wang et al., 2008, Table I).
    # Restarting a local frame at the cuff would rotate its front seam.
    across = np.empty_like(point)
    across[0] = _unit(np.cross(tangent[0], (0., 1., 0.)))
    for i, chord in enumerate(np.diff(point, axis=0)):
        correction = tangent[i+1] - _reflect(tangent[i], chord)
        across[i+1] = _reflect(_reflect(across[i], chord), correction)
    return point, across, np.cross(across, tangent), arc


def _phase(cuff, a, t):
    if cuff:
        return 6*a + .41*np.sin(2*a+.36*t) + .28*t*np.sin(3*a-.2) - .42*t
    return 5*a + .44*np.sin(a+.67*(1-t)) + .27*np.sin(2*a-2*t) + .27*t*np.sin(2.) - .48*(1-t)


def _length(grid):
    return np.linalg.norm(np.roll(grid, -1, axis=1) - grid, axis=2).sum(axis=1, keepdims=True)


def _normal(grid, stations):
    along = np.gradient(grid, stations, axis=0)
    around = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)
    return _unit(np.cross(along, around))


def _panel(cuff, centres, across, back, arc, cut):
    levels = (arc - arc[0]) / (arc[-1] - arc[0])
    t = levels[:, None]
    a = tau * np.arange(_N)[None, :] / _N
    width, depth = cut.T[:, :, None]
    A, B = across[:, None], back[:, None]
    x, y = np.sin(a), -np.cos(a)
    plain = (width * x)[..., None] * A + (depth * y)[..., None] * B
    radial = _unit((x / width)[..., None] * A + (y / depth)[..., None] * B)
    wave = np.cos(_phase(cuff, a, t))
    pleat = wave + (.32 if cuff else .19) * (1 - wave**2)
    if cuff:
        extra = .081 * ease(t)**2
        # Ease the tilted opening into a sloped, slightly scalloped cut.
        plain[:, :, 2] += t**2 * (8.5*x - 3.6*y + .8*np.sin(3*a) - plain[:, :, 2])
        kink = -3.3*t**2*pleat
    else:
        gather = ease(t, .72, .94) * ease(t, 1., .94)
        extra = .0018*np.sin(np.pi*t)**2 + .023*gather**2
        kink = -1.5*gather*wave

    # For a small-slope sinusoid, extra length ≈ (pi*amplitude/wavelength)^2.
    # Use that only to suggest the nib amplitude. Renormalise the finished
    # polygon, including the uneven hem, to the selected cloth allowance.
    length = _length(plain)
    amp = length * np.sqrt(extra) / (np.pi * (6 if cuff else 5))
    ripple = radial * (amp * pleat)[..., None]
    ripple[:, :, 2] += kink
    folded = plain + ripple - ripple.mean(axis=1, keepdims=True)
    folded *= (length * (1 + extra) / _length(folded))[..., None]
    # Keep the carrier fixed. Only the free hem fans very slightly outward.
    offset = centres[:, None]
    if cuff:
        offset = offset + (4.4*t**2)[...,None]*A
    rows = offset + folded
    # Keep broad light planes on the sleeve, sharper ridges on the pale fan.
    normals = _normal(rows, arc)
    field = _unit(normals + (.32 if cuff else .64) * _normal(offset + plain, arc))
    return neutral(*np.moveaxis(rows,-1,0)), levels, field


@cache
def panels():
    """Return the black and white outer panels, their local v and light normals."""
    centre, across, back, arc = _axis(_HEIGHTS)
    cut = _CUT.copy()
    cut[:, 0] = np.interp(-cut[:, 0], -_HEIGHTS, arc)
    profile = interpolate(arc, cut, _slopes(cut))
    seam = np.searchsorted(-_HEIGHTS, -BINDING)
    pieces = []
    for cuff, sl in ((False, slice(0, seam + 1)), (True, slice(seam, None))):
        pieces.append(_panel(cuff, centre[sl], across[sl], back[sl], arc[sl], profile[sl]))
    return tuple(pieces)


def cuff_shadow(x, y, z):
    """Height above the cuff's projected lower edge in the fitted pose.

    Use the actual forty edges, not a fixed band across the hand. Projection
    along the key light leaves both r and h invariant. At the same r the
    lowest crossing is the outer limit of the fabric's cast shadow.
    """
    rim = shape(panels()[1][0][-1], 'Cuffs')
    hand = shape(np.column_stack((np.abs(x),y,z)), 'Hands')
    a, b, slope = .85, -np.sqrt(1.-.85**2), .48

    def project(points):
        X,Y,Z=points.T
        return -b*X+a*Y, Z-slope*(a*X+b*Y)

    r,h=project(hand)
    u,v=project(rim)
    edge=np.full_like(h,np.inf)
    for i in range(len(u)):
        hit=(u[i-1] <= r) != (u[i] <= r)
        if np.any(hit):
            t=(r[hit]-u[i-1])/(u[i]-u[i-1])
            edge[hit]=np.minimum(edge[hit],v[i-1]+t*(v[i]-v[i-1]))
    return h-edge


def _sleeve(cuff):
    # Local imports allow the same numerical panels to be read without Blender.
    from lowpoly import Shape
    from tailor import _finish, _sew

    shape = Shape('Cuffs' if cuff else 'Sleeves')
    panel, levels, _ = panels()[int(cuff)]
    if cuff:
        # Turn the cloth up the previous pleat. The radial inset follows the
        # actual hem rather than a constant plane through the glove.
        edge = panel[-1]
        step = panel[-2] - edge
        inner = edge.mean(axis=0) - edge
        rows = [*panel, edge + .047 * inner + .10 * step, edge + .080 * inner + .82 * step]
        ids = _sew(shape, rows, lambda i, j: 'white' if i < len(panel)-1 else
                   ('trim' if i == len(panel)-1 else 'shade'), levels=[*levels, 1., 1.])
        _finish(shape, ids[-3])
    else:
        ids = _sew(shape, panel, 'black', levels=levels)
        shape.ladder(ids[0], 'black')
        # The other end is precisely the cuff opening. A closing disk would
        # intersect the wrist and create a black stripe on the inner cloth.
    return shape.mirror()


def _light(cuff, x, u, v):
    """Interpolate the swept normal field in the same coordinates as the dye."""
    _, stations, field = panels()[int(cuff)]
    row = np.interp(v, stations, np.arange(len(stations)))
    col = _N * u
    i, j = np.minimum(row.astype(int), len(stations)-2), np.floor(col).astype(int)
    left, right = j % _N, (j+1) % _N
    a, b = (row-i)[:, None], (col-j)[:, None]
    N = _unit((1-a)*((1-b)*field[i, left] + b*field[i, right])
              + a*((1-b)*field[i+1, left] + b*field[i+1, right]))
    return -.24*np.sign(x)*N[:, 0] - .78*N[:, 1] + .57*N[:, 2]


def seam_u(v):
    """The same meridian is followed by the ink and the bent-sleeve cage."""
    return .824 - .018*np.sin(np.pi*v) + .018*v**2


def _satin(c, m, x, y, z, u, v, *, mobile=False):
    from tailor import _FACET, _INK, _SATIN, _THREAD, _WOOL, fade, soft, wash
    a = tau*u
    light = _light(False, x, u, v)
    phase = _phase(False, a, v)
    ridge = .5 + .5*np.cos(phase)
    gather = fade(v, .72, .95)
    c[:] = _WOOL
    wash(c, _FACET, .61*fade(light, .28, .35) + .21*fade(light, .69, .74))
    wash(c, _INK, .74*fade(v, .26, .04) + .61*fade(light, .02, -.18)
         + (.20 + .65*gather)*fade(ridge, .37, .22) + .39*fade(v, .88, .98))
    # A tapered shoulder plane and short, staggered catches of light. No
    # full-length glossy bars along the five crests.
    plane = fade(light, .45, .59) * soft(v - .38 - .16*np.sin(a), .24)
    wash(c, _SATIN, .49*plane*fade(ridge, .43 + .62*v, .52 + .62*v))
    wash(c, _INK, .62*fade(v+.10*np.sin(a-.6), .24, .19))
    tuck = .926 + .016*np.cos(2*a + .29)
    wash(c, _SATIN, .85*ridge**12*soft(v-tuck, .054)*fade(light, -.32, .19))
    seam = seam_u(v)
    if mobile:
        # A moving underarm is a fold, not a straight band of black ink.
        panel = fade(v,.047,.115)*fade(v,.32,.17)*fade(u,.54,.66)*fade(u,.93,.846)
        wash(c, _WOOL, .69*panel)
    rise = fade(v, .16, .30) if mobile else fade(v, .09, .26)
    wash(c, _THREAD, .62*rise*fade(v, .97, .85)*soft(u-seam, .0067))
    stroke = np.clip((v - tuck - .014)/.042, -1., 1.)
    hook = .5 + .5*np.cos(phase - .65 + .55*stroke - .38*stroke**2)
    wash(c, _THREAD, .82*(1-stroke**2)*fade(light, -.62, .04)*hook**68)
    wash(c, _INK, .88*fade(v, .972, 1.))


def _flounce(c, m, x, y, z, u, v):
    from tailor import _CHARCOAL, _IVORY, _LINEN, _PIPING, _SHADE, fade, soft, wash
    if m != 'white':
        c[:] = _CHARCOAL if m == 'trim' else _PIPING
        return
    light = _light(True, x, u, v)
    peak = .5 + .5*np.cos(_phase(True, tau*u, v))
    c[:] = _LINEN
    wash(c, _IVORY, .91*fade(light, .22, .38))
    wash(c, _SHADE, .78*fade(light, .14, .04) + .85*fade(peak, .38, .27)
         + .94*fade(v + .1*peak, .32, .15))
    wash(c, _PIPING, (.55 + .24*v)*(1-peak)**8 + .58*fade(v, .22, .04))
    wash(c, _CHARCOAL, .86*(1-peak)**38*fade(v, .12, .78))
    wash(c, _IVORY, .73*soft(v-.961, .021))
    wash(c, _CHARCOAL, .74*soft(v-.992, .011))
