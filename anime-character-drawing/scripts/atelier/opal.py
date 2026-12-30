"""Midolan's iris, in the independent *unit* disc, before lid/bridge clipping.

Both eyes use the same rightward u and downward v. Project the disc, not its
pigment: the cross, fibres and reflections then turn along with the pupil.
"""
from math import cos, pi, sin
from random import Random

import numpy as np


# sRGB, straight down the diameter. The lower wash is luminous, not a white rim.
IRIS_STOPS = [(0., '#100d1b'), (.26, '#211934'), (.48, '#16142e'),
              (.63, '#2b2b55'), (.79, '#615e9c'), (.91, '#8c9fce'),
              (1., '#464473')]


def iris_marks():
    """Ordered, JSON-ready centre lines. Width is FULL width in radii.

    Pressure is sampled at each point, opacity applies to the entire stroke.
    Clip to the unit disc, then to the eye opening; neither one scales the art.
    """
    marks = []

    def brush(points, color, width, pressure, opacity=1.):
        marks.append(dict(points=[[x, y] for x, y in points], color=color,
                          width=width, pressure=pressure, opacity=opacity))

    def lens(x, y, rx, ry, color, opacity, slant=0.):
        # One bowed stroke with an elliptical pressure profile, tangent to v.
        angles = [pi * (i / 12 - .5) for i in range(13)]
        brush([(x + slant * sin(t), y + ry * sin(t)) for t in angles],
              color, 2 * rx, [cos(t) for t in angles], opacity)

    def arc(r, start, end, color, width, opacity, passes=1):
        count = max(6, int(abs(end - start) / 6))
        angles = [pi / 180 * (start + (end - start) * i / count) for i in range(count+1)]
        path = [(r * cos(t), r * sin(t)) for t in angles]
        pressure = [0.] + [sin(pi * i / count) ** .68 for i in range(1, count)] + [0.]
        # Successive, narrower glazes: the colour at the crest stays invariant.
        for i in range(passes):
            brush(path, color, width * (1 - .86 * i / passes), pressure,
                  1. - (1. - opacity) ** (1. / passes))

    # Shade cast by the upper lid, just a suggestion of red reflected at its root.
    arc(.79, 185, 357, '#110b1a', .56, .67, 6)
    arc(.68, 200, 266, '#895378', .18, .24, 4)
    arc(.82, 284, 340, '#e08d83', .11, .26, 4)
    # Broken pool of light under the pupil, cooler at the key-light return.
    arc(.73, 19, 164, '#8386dd', .53, .22, 5)
    arc(.79, 48, 131, '#d2ebff', .24, .24, 5)
    arc(.79, 80, 172, '#ffb3b0', .25, .27, 5)
    arc(.78, 10, 81, '#8edefa', .23, .41, 5)

    # Bundle fibres in unequal fans. Each has a common lean but its own taper;
    # leave negative space between fans rather than drawing an even starburst.
    rng = Random(176)
    rand = rng.uniform
    for angle in (-31, -18, -8, 10, 25, 38, 49, 57, 70, 82, 98,
                  106, 115, 125, 134, 153, 165, 176, 186, 195):
        lean = rand(-.065, .065)
        tint = '#ffb297' if angle in (10, 57, 82, 125, 153, 195) else '#b7f2ff'
        for j in range(rng.randint(3, 7)):
            a = (angle + rand(-6., 6.)) * pi / 180
            inner, outer = rand(.38, .68), rand(.74, .955)
            strength = .27 + .73 * max(0., sin(a))
            color = (tint, '#281b50', '#eedafa', tint, '#4f427b')[j % 5]
            path = []
            for t in (0., .34, .66, .89, 1.):
                r = inner + t * (outer - inner)
                theta = a + lean * (1 - t) ** 2
                path.append((r * cos(theta), r * sin(theta)))
            brush(path, color, rand(.009, .038), [.025, .5, 1., .6, .0],
                  strength * rand(.32, .85))

    # Soft pupil and limbal ring. The latter changes weight below the iris.
    for k in range(13):
        lens(0., -.105, .49 - .019*k, .71 - .017*k, '#0b0919', .065 + k*.022)
    lens(0., -.09, .247, .46, '#100d21', .62)
    arc(.89, 169, 370, '#090716', .29, .88, 3)
    arc(.945, -33, 211, '#19132e', .151, .94)
    arc(.873, 52, 114, '#bacdff', .031, .68)
    arc(.856, 125, 156, '#ffc3ab', .023, .73)
    arc(.862, 16, 63, '#aff6ff', .019, .85)

    # The thin ivory cross is the identity mark. Preserve pointed, distinct tips
    # after mipmapping: a pale core and two quieter, wider passes underneath.
    for color, width, opacity in (('#a9beff', .18, .07),
                                  ('#f5cffa', .088, .26), ('#fffdf8', .064, 1.)):
        for dx, dy in ((.868, 0.), (0., .836)):
            path = [(dx*t, dy*t) for t in (-1., -.81, -.21, 0., .21, .81, 1.)]
            brush(path, color, width, [.0, .56, .85, 1., .85, .56, .0], opacity)

    # One soft window in both eyes, plus a small reflected edge on the far wall.
    for i in range(9):
        size = .189 - i*.013
        lens(-.432, -.361, size, size * 1.18, '#d8dcff', .015 + i*.012, -.022)
    lens(-.432, -.361, .068, .084, '#fff9f4', 1., -.024)
    lens(-.325, -.484, .02, .023, '#fff6e9', .96)
    lens(.483, .456, .063, .086, '#addffc', .22, .018)
    lens(.483, .456, .031, .04, '#f5ffff', .98, .015)
    lens(.593, .383, .018, .021, '#fff2cf', .89)
    arc(.76, 92, 107, '#fff6dd', .025, .8)
    return marks


def _rgb(hex_color):
    return np.array(list(bytes.fromhex(hex_color[1:])), dtype=np.float32) / 255


def iris_rgb(u, v):
    """Paint the same strokes into arbitrary broadcast UV samples; sRGB float32.

    u, v are in [-1, 1]. The caller owns the mesh cutout, not this colour map.
    Sort in u once so fine strokes visit only nearby texels, even in a UV atlas.
    """
    u, v = np.broadcast_arrays(np.asarray(u, np.float32), np.asarray(v, np.float32))
    order = np.argsort(u, axis=None)
    x, y = u.ravel()[order], v.ravel()[order]
    stops, swatches = zip(*IRIS_STOPS)
    colors = np.stack([np.interp((1+y)*.5, stops, c)
                       for c in np.stack([_rgb(s) for s in swatches]).T], -1).astype(np.float32)
    alpha = np.zeros(x.size, np.float32)
    aa = .005
    for mark in iris_marks():
        points = mark['points']
        radius = np.asarray(mark['pressure']) * (.5 * mark['width'])
        start, end = x.size, 0
        for i, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
            pad = max(radius[i], radius[i+1]) + aa
            bounds = np.array([min(ax, bx)-pad, max(ax, bx)+pad], dtype=x.dtype)
            lo, hi = np.searchsorted(x, bounds)
            indices = lo + np.flatnonzero((y[lo:hi] >= min(ay, by)-pad) &
                                         (y[lo:hi] <= max(ay, by)+pad))
            if not indices.size:
                continue
            start, end = min(start, lo), max(end, hi)
            sx, sy, dx, dy = x[indices]-ax, y[indices]-ay, bx-ax, by-ay
            t = np.clip((sx*dx + sy*dy) / (dx*dx + dy*dy), 0., 1.)
            gap = radius[i] + t*(radius[i+1]-radius[i]) - np.hypot(sx-t*dx, sy-t*dy)
            alpha[indices] = np.maximum(alpha[indices], np.clip(.5 + gap/aa, 0., 1.))
        # Composite only once at overlapping segment joins.
        touched = start + np.flatnonzero(alpha[start:end])
        weight = mark['opacity'] * alpha[touched, None]
        colors[touched] += (_rgb(mark['color']) - colors[touched]) * weight
        alpha[touched] = 0.
    colors[x*x + y*y > 1.] = _rgb('#15112a')
    out = np.empty_like(colors)
    out[order] = colors
    return out.reshape(u.shape + (3,))
