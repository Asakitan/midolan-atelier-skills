"""Landmark fit for one continuous stocking, before mirroring or baking.

Input: neutral sheet units (+x lateral on this foot, +y back, +z up).
Only the measuring tape reads the standing figure; never apply its scale twice.
"""

import numpy as np


# Cao et al., Int. J. Morphol. 41(4), 2023, pp. 1211–1212, Fig. 4 and
# Tables I–II. Right female half-weight-bearing means in mm. Order: medial,
# lateral. The soft support radii and sheet/measurement blend below are ours.
FL_MM = 232.269
BALL = np.array([168.898, 148.252]) / FL_MM
AM = np.array([78.290, 67.167]) / FL_MM
FW = 88.899 / FL_MM


def station(q, pair=BALL):
    """Interpolated heel distance at transverse position q = -1 ... +1."""
    return .5 * ((1 - q) * pair[0] + (1 + q) * pair[1])


def _rise(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def landmarks(points, shape, cut):
    """Read foot length and invert the current neutral-to-standing height map."""
    placed = shape(points, 'Legs')
    y = placed[points[:, 2] < cut, 1]
    length = np.ptp(y)
    s = (y.max() - placed[:, 1]) / length
    probe = np.zeros((257, 3))
    probe[:, 2] = np.linspace(0., cut, len(probe))
    ankle = np.interp(length * AM, shape(probe, 'Legs')[:, 2], probe[:, 2])
    return length, s, ankle, placed


def fit(vertices, q, shape, cut=51.):
    """Fit joined turn and wrap rings. Keep the heel, contacts and toe relief."""
    p = np.array(vertices, dtype=float)
    q = np.asarray(q)
    length, s, ankle, placed = landmarks(p, shape, cut)
    x, y, z = p.T
    edges = [np.flatnonzero((q * sign > .99999) & (z < cut)) for sign in (-1, 1)]
    mal = [e[np.argmin(abs(z[e] - h))] for e, h in zip(edges, ankle)]
    ball = [e[np.argmin(abs(s[e] - a))] for e, a in zip(edges, BALL)]

    # Move the two sampled ankle crests to the measured heights. The compact
    # field vanishes before the calf UV seam, the sole, and the top of the foot.
    r2 = ((z - station(q, z[mal])) / (.14 * length)) ** 2
    r2 += ((s - station(q, s[mal])) / .18) ** 2
    bulge = np.maximum(0., 1. - r2) ** 3
    z += q ** 4 * bulge * station(q, ankle - z[mal])
    x += .012 * length * q ** 3 * bulge * x / placed[:, 0]

    # The lateral landmark belongs closer to the heel. Re-centre an existing
    # ring on each rail and carry its neighbours with it; no new toe seams.
    reach = station(q)
    envelope = _rise((s - .46) / .16) * _rise((.94 - s) / .14)
    envelope *= _rise((cut - z) / (.5 * cut))
    slip = q ** 2 * envelope * np.exp(-((s - station(q, s[ball])) / .105) ** 2)
    y += slip * station(q, s[ball] - BALL) * np.ptp(y[z < cut])

    # Measure horizontal width, not the hypotenuse between staggered points.
    # Preserve two thirds of the stylised sheet and the uninterrupted toe tips.
    span = placed[ball, 0]
    width = (2 * np.ptp(span) + length * FW) / 3
    shifted = shape(p, 'Legs')
    u = s + (placed[:, 1] - shifted[:, 1]) / length
    half = .5 * width - .48 * length * (u - reach) ** 2
    target = span.mean() + q * half
    x += q ** 2 * envelope * (target - shifted[:, 0]) * x / shifted[:, 0]
    return list(map(tuple, p))
