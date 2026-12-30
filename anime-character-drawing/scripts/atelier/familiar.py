"""Horn and ear sweeps in sheet coordinates (x right, y back, z up).

The ring samples and crescent strokes are NumPy-only. The Blender adapter
adds just the caps, UV seams and mirror, without a second silhouette.
"""
import numpy as np


def _axis(t):
    # Flare low on the horn, then lean the crown inwards. The rearward tip
    # straightens only after it has dipped clear of the crown in profile.
    x = 43 + 13 * (1 - (1 - t) ** 6) - 4 * t ** 2 + 2 * np.sin(2 * np.pi * t)
    flare = np.sin(np.pi * t)
    x += (6.8 - 5.6 * np.exp(-((t - .425) / .172) ** 2)) * flare
    y = 8 + 162 * t
    z = 742.5 + 959 * t * (t * t / 3 - .585 * t + .3116)
    z += (4.5 - 6 * np.exp(-((t - .84) / .135) ** 2)) * flare
    return np.stack((x, y, z), axis=-1)


_T = np.linspace(0., 1., 257)
_ARC = np.r_[0., np.cumsum(np.linalg.norm(np.diff(_axis(_T), axis=0), axis=1))]
_LENGTH = _ARC[-1]
_ARC /= _LENGTH


def _unit(p):
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


# Bevels of the keratin shell, from the dorsal ridge towards the outer face.
# Keep the wide plane between the ridge and the cheek, not a circular tube.
_FACETS = np.array([
    (0., 1.), (.26, .89), (.52, .76), (.75, .57), (.91, .31),
    (1., .02), (.92, -.31), (.75, -.57), (.55, -.78), (.29, -.92),
    (0., -.98), (-.31, -.91), (-.56, -.75), (-.77, -.55), (-.93, -.29),
    (-.98, .03), (-.91, .36), (-.76, .66), (-.52, .86), (-.24, .96),
])


def _horn(s, angle):
    """Section frame transported with the sweep, not with the camera."""
    t = np.interp(s, _ARC, _T)
    tangent = _unit(_axis(t + 1e-4) - _axis(t - 1e-4))
    up = _unit(np.cross((1., 0., 0.), tangent))  # y is strictly increasing
    out = np.cross(tangent, up)
    knots = np.array([0., 2., 5., 6., 9., 11., 14., 18., 20., 23.]) / 23
    width = np.interp(s, knots, (18, 23, 27.6, 26.6, 19.4, 16., 14., 9., 6.5, 0.))
    height = np.interp(s, knots, (23, 28, 31., 30., 27., 23.5, 18., 10., 7., 0.))
    # Interpolate on the same edges for section vertices and both ink paths.
    sector = angle * len(_FACETS) / (2 * np.pi)
    a, b = (np.interp(sector, np.arange(len(row)), row, period=len(row))
            for row in _FACETS.T)
    return (_axis(t) + out * (width * a)[..., None]
            + up * (height * b)[..., None])


def horn_rings(side=1):
    """Return centreline, closed sections and independent point of the horn."""
    s = np.arange(23) / 23
    angle = 2 * np.pi * np.arange(len(_FACETS)) / len(_FACETS)
    mirror = np.array((side, 1, 1))
    return (_axis(np.interp(s, _ARC, _T)) * mirror,
            _horn(s[:, None], angle) * mirror, _axis(1.) * mirror)


# Angular span and ink width of the two crescents, in radians and sheet units.
_ARCS = ((-1.34, 1.57, .62), (-.83, .87, .52))


def _crescent(index, angle):
    # The first incision turns over the ridge in a shallow chevron. The second
    # is shorter, following the lip of the flattened crown.
    if index == 0:
        return np.interp(angle, (-np.pi, -1.6, -.62, 0., .62, 1.6, np.pi),
                         (.19, .228, .224, .252, .234, .243, .19))
    return .361 - .011 * np.sin(angle) + .019 * np.sin(angle) ** 2


def horn_glints(side=1):
    """Two 3D ink paths on the same sweep as the painted highlights."""
    result = []
    for i, (start, end, _) in enumerate(_ARCS):
        angle = np.linspace(start, end, 48)
        result.append(_horn(_crescent(i, angle), angle) * (side, 1, 1))
    return result


# Around an ear: smooth back, lobe, conchal recess and rolled upper helix.
# Opposing samples share z so that the inset root closes in noncrossing quads.
_SECTION = np.array([
    (.14, 1), (.51, .92), (.79, .74), (.96, .47), (1., .18),
    (.91, -.15), (.73, -.39), (.54, -.61), (.30, -.88), (.05, -1),
    (-.19, -1), (-.52, -.88), (-.69, -.61), (-.42, -.39), (-.24, -.15),
    (-.28, .18), (-.82, .47), (-.94, .74), (-.68, .92), (-.29, 1),
])


def ear_rings(side=1):
    """The high root dips toward the cheek, then flicks up at the free end."""
    t = np.arange(14) / 13
    # Sweep back behind the temple rather than jutting out on the frontal
    # silhouette. Preserve the rise of the thin helix at the free end.
    back = 12 + 35 * t ** 2.15 - 3.5 * np.sin(np.pi * t) ** 2
    path = np.stack((side * (44 + 60 * t - 3 * t ** 3), back,
                     682 - 13 * t + 8 * t ** 7), axis=-1)
    path, tip, t = path[:-1], path[-1], t[:-1]
    radii = np.stack(((1 - t) ** .90 * (9.5 + 2.1 * t),
                      (1 - t) ** .89 * (16 + 10.7 * t)), axis=-1)
    rings = np.broadcast_to(path[:, None], (len(path), len(_SECTION), 3)).copy()
    rings[:, :, 1:] += radii[:, None] * _SECTION
    return path, rings, tip


def _pair(name, surface, material, cap, seam):
    from lowpoly import Shape

    _, rings, tip = surface()
    obj = Shape(name)
    ids = obj.grid(rings, material, seam=seam)
    count = len(obj.f)
    obj.tip(ids[-1], tip, cap, seam=seam)
    obj.ladder(ids[0], cap)
    # Shape.tip starts its own v at zero. Preserve the root-to-tip coordinate
    # across the last fan as well, or the tip repeats every painted crescent.
    last = (len(rings) - 1) / len(rings)
    for i, coords in enumerate(obj.uv):
        v0, span = (0., last) if i < count else (last, 1 - last)
        if i >= count + len(ids[-1]):
            v0 = span = 0.
        obj.uv[i] = [(u, v0 + v * span) for u, v in coords]
    return obj.mirror()


def horns():
    return _pair('Horns', horn_rings, 'horn', 'horn', 10)


def ears():
    return _pair('Ears', ear_rings, lambda i, j: 'ear' if 12 <= j < 16 else 'skin', 'skin', 4)


def _wash(c, rgb, alpha):
    c += (np.asarray(rgb, np.float32) / 255 - c) * np.clip(alpha, 0, 1)[:, None]


def _soft(x, radius):
    return np.exp(-np.square(x / radius))


def _ramp(x, start, end):
    a = np.clip((x - start) / (end - start), 0, 1)
    return a * a * (3 - 2 * a)


def _horn_ink(c, m, x, y, z, u, v):
    angle = 2 * np.pi * (np.remainder(u + .5, 1.) - .5)
    crest = np.cos(angle)
    # Broad warm planes, not a cylindrical specular gradient. The basal socket
    # stays in contact shadow, with one muted bounce from the pale hair.
    c[:] = np.array([47, 44, 48]) / 255
    _wash(c, (28, 25, 30), _ramp(crest, .20, -.06))
    _wash(c, (17, 15, 19), .64 * _ramp(crest, -.5, -.65) + .86 * _ramp(v, .22, .07))
    _wash(c, (98, 85, 94), .51 * _soft(angle + 1.34, .17) * _soft(v - .22, .11))
    ridge = angle - .26 * np.sin(7 * v - .7)
    broad = _ramp(ridge, -1.22, -1.16) * _ramp(ridge, .33, .26)
    light = _ramp(v, .085, .225) * _ramp(v, .91, .45)
    _wash(c, (98, 92, 96), light * (.83 * broad + .17 * _ramp(crest, .0, .45)))
    _wash(c, (70, 65, 70), .8 * _ramp(ridge, .95, 1.00) * _ramp(ridge, 1.43, 1.39) * light)

    # Broken brush edge along the lit plane. Each tooth is cut in arc length
    # so a turn shows the same silver-grey sliver, including at the second bend.
    edge = np.interp(v, (.12, .16, .185, .198, .209, .235, .248, .265, .282, .304,
                         .33, .344, .36, .384, .43, .52, .57, .64, .76, .95),
                        (.0, .10, .25, .18, .32, .24, .40, .36, .48, .23,
                         .33, .16, .26, .35, .12, .0, .11, .22, .04, .0))
    cut = _ramp(-ridge, .0, .045) * _ramp(-ridge, .7 * edge + .03, .7 * edge - .03)
    _wash(c, (194, 181, 188), cut * light * (.52 + .36 * _soft(v - .27, .1)))
    # A separate tapered return catches light in profile. Stop at the first
    # bend; a continuous streak here makes the charcoal read as polished metal.
    flank = np.interp(v, (.12, .19, .22, .25, .294, .316, .37, .42),
                         (0., .17, .12, .28, .55, .34, .38, 0.))
    bevel = _ramp(ridge, .98, 1.02) * _ramp(ridge, 1.02 + flank, .96 + flank)
    _wash(c, (165, 153, 160), .64 * bevel * light)

    # Incised bands turn over the sides with a dark cut and a narrow lit lip.
    # Use meridian distance rather than projected height: the return on the
    # underside can have the same height or X as the front of the stroke.
    for i, (start, end, width) in enumerate(_ARCS):
        phase = (angle - start) / (end - start)
        pressure = _ramp(phase, 0., .11) * _ramp(phase, 1., .84)
        dist = (v - _crescent(i, angle)) * _LENGTH
        _wash(c, (13, 10, 13), .94 * _soft(dist + .58, .68))
        _wash(c, (166, 151, 160), .78 * _soft(dist - .42, width))
        _wash(c, (240, 227, 229), pressure * _soft(dist - .33, width * (.6 + .4 * pressure)))
    for center, slant in ((.548, -.030), (.763, .021)):
        dist = _LENGTH * (v - center + slant * crest - .02 * np.abs(np.sin(angle)))
        _wash(c, (14, 11, 14), .92 * _soft(dist + .49, .70))
        _wash(c, (193, 178, 185), (.5 + .41 * abs(crest)) * _soft(dist - .31, .57))


def _ear_ink(c, m, x, y, z, u, v):
    c[:] = np.array([255, 245, 244]) / 255
    _wash(c, (217, 169, 181), .72 * _ramp(v, .72, .26) + .42 * _soft(u - .33, .17))
    _wash(c, (163, 104, 127), .5 * _ramp(v, .51, .19) + .34 * _soft(u - .49, .04))
    # The two lips meet short of the tip. A thin pink plane beneath the
    # upper helix reads as a fold instead of a red airbrushed hollow.
    taper = _ramp(v, .58, .86)
    upper = .80 - .10 * taper
    lower = .60 + .10 * taper
    bowl = _ramp(u, lower - .01, lower + .01) * _ramp(u, upper + .01, upper - .01)
    pressure = _ramp(v, .885, .80)
    _wash(c, (219, 173, 182), bowl * pressure)
    _wash(c, (249, 215, 218), bowl * _ramp(v, .57, .85) * _ramp(u, upper + .01, lower - .01))
    _wash(c, (122, 76, 88), .92 * pressure * _soft(u - upper, .013))
    _wash(c, (151, 91, 105), .80 * pressure * _soft(u - lower, .012))
    _wash(c, (255, 249, 246), .75 * _soft(u - .87, .054) * _soft(v - .68, .20))


PAINT = {'Horns': _horn_ink, 'Ears': _ear_ink}
