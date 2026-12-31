"""Neutral body sections in a right-handed, Y-up frame. No camera or asset data."""

import numpy as np


def _table(rows, columns, minimum=1):
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != columns or len(data) < minimum:
        raise ValueError(f"Expected at least {minimum} rows of {columns} values")
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("Use finite measurements in strictly increasing Y order")
    return data


def from_bounds(bounds, *, center_z=None):
    """Convert rows (y, left_x, right_x, back_z, front_z) to loft inputs.

    The depth of the widest section is a separate design choice. With no
    supplied split, the two halves have equal depth, not an inferred anatomy.
    """
    y, left, right, rear, front = _table(bounds, 5).T
    z = ((rear + front) / 2 if center_z is None
         else np.broadcast_to(np.asarray(center_z, dtype=float), y.shape))
    if not np.isfinite(z).all() or np.any((left >= right) | (rear >= z) | (z >= front)):
        raise ValueError("Require left < right and back < center_z < front")
    return np.column_stack((y, (left + right) / 2, z, right - left, front - z, z - rear))


def _sections(rows, minimum=1):
    data = _table(rows, 6, minimum)
    if np.any(data[:, 3:] <= 0):
        raise ValueError("Width and both depth radii must be positive")
    return data


def _power(exponent, count):
    power = np.broadcast_to(np.asarray(exponent, dtype=float), (count,))
    if not np.isfinite(power).all() or np.any(power < 1):
        raise ValueError("Use finite superellipse exponents >= 1")
    return power


def _projected_axes(sections, yaw):
    if not np.isscalar(yaw) or not np.isfinite(yaw):
        raise ValueError("Expected one finite yaw in degrees")
    angle = float(yaw) % 180.
    c = 0. if angle == 90. else abs(np.cos(np.deg2rad(angle)))
    s = np.sin(np.deg2rad(angle))
    width, front, back = _sections(sections)[:, 3:].T
    return (width/2)*c, front*s, back*s


def _span(x, front, back, reciprocal):
    # With dual power q = n/(n-1), the right and left supports come from
    # opposite halves of the contour. At n=1 their limits are max norms.
    q = np.divide(1., reciprocal, out=np.ones_like(reciprocal), where=reciprocal > 0)

    def support(depth):
        large = np.maximum(x, depth)
        ratio = np.minimum(x, depth) / large
        return large * (1. + ratio**q)**reciprocal

    return support(front) + support(back)


def oblique_width(sections, yaw, exponent=2.):
    """Continuous orthographic widths in model units. No pitch, roll or occlusion."""
    axes = _projected_axes(sections, yaw)
    return _span(*axes, 1. - 1./_power(exponent, len(axes[0])))


def fit_exponent(sections, yaw, widths):
    """Infer one power per complete section from an additional oblique width.

    Widths must be in model units. This inverts the continuous contour only;
    a clipped silhouette or a projection of sparse polygons is not equivalent.
    """
    axes = _projected_axes(sections, yaw)
    x, front, back = axes
    target = np.broadcast_to(np.asarray(widths, dtype=float), x.shape)
    diamond = np.maximum(x, front) + np.maximum(x, back)
    box = 2*x + front + back
    if np.any(box - diamond <= 32*np.finfo(float).eps*box):
        raise ValueError("A front or profile width does not determine the exponent")
    if not np.isfinite(target).all() or np.any((target < diamond) | (target >= box)):
        raise ValueError("Width must be at least the diamond span and below the box span")
    # Bisect 1/q on [0, 1), avoiding a guessed upper bound for n.
    lo, hi = np.zeros_like(x), np.ones_like(x)
    for _ in range(52):
        mid = (lo + hi) / 2
        below = _span(*axes, mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 1. / (1. - lo)


def _refine(y, values, steps):
    """Interpolate the four outlines, Z split and exponent at shared heights."""
    h = np.diff(y)[:, None]
    sec = np.diff(values, axis=0) / h
    deriv = np.zeros_like(values)
    deriv[0], deriv[-1] = sec[0], sec[-1]
    # Weighted harmonic slopes. A change of direction gets a flat tangent.
    a, b = sec[:-1], sec[1:]
    u, v = 2*h[1:] + h[:-1], h[1:] + 2*h[:-1]
    np.divide((u+v)*a*b, u*b + v*a, out=deriv[1:-1], where=a*b > 0)

    # Even monotone outlines can cross if a narrow section moves sideways.
    # Bound the two Bezier handles at each knot so left <= right and
    # rear <= split <= front. One factor per axis preserves a shared tangent.
    lo, hi = [0, 2, 3], [1, 3, 4]
    gap = values[:, hi] - values[:, lo]
    rate = deriv[:, hi] - deriv[:, lo]
    loss = np.zeros_like(gap)
    loss[1:] = rate[1:]*h
    loss[:-1] = np.maximum(loss[:-1], -rate[:-1]*h)
    limit = np.maximum(1., loss/(3*gap))
    deriv[:, :2] /= limit[:, :1]
    deriv[:, 2:5] /= limit[:, 1:].max(axis=1, keepdims=True)

    t = np.arange(steps)[None, :, None] / steps
    p, q = values[:-1, None], values[1:, None]
    m, n = deriv[:-1, None], deriv[1:, None]
    samples = p + (q-p)*t*t*(3-2*t) + h[:, None]*t*(1-t)*((1-t)*m-t*n)
    levels = y[:-1, None] + h*t[0, :, 0]
    return np.r_[levels.ravel(), y[-1]], np.vstack((samples.reshape(-1, 6), values[-1]))


def loft(sections, sides=32, exponent=2., *, subdivisions=1):
    """Return (rings, quads) for rows (y, cx, cz, full_width, front, back).

    Depths are positive distances from cz. Exponent is scalar or one per
    input row. Rings start at +Z and turn toward +X; the last point does not
    duplicate the first. Outward quads index rings.reshape(-1, 3). Ends stay
    open for a separate cap, joint, neckline or other designed transition.
    """
    for name, count in (("sides", sides), ("subdivisions", subdivisions)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    sides, subdivisions = int(sides), int(subdivisions)
    if sides % 4:
        raise ValueError("sides must be a multiple of four to include all four extrema")
    y, cx, cz, width, front, back = _sections(sections, minimum=2).T
    power = _power(exponent, len(y))
    if subdivisions > 1:
        values = np.column_stack((cx-width/2, cx+width/2, cz-back, cz, cz+front, power))
        y, values = _refine(y, values, subdivisions)
        left, right, rear, cz, fore, power = values.T
        cx, width, back, front = (left+right)/2, right-left, cz-rear, fore-cz

    # Intersect uniform rays with the unit Lp contour. Normalize first to
    # keep at least one component exactly one, even for very boxy sections.
    angle = np.arange(sides) * (2*np.pi / sides)
    rays = np.column_stack((np.sin(angle), np.cos(angle)))
    rays[::sides//4] = ((0, 1), (1, 0), (0, -1), (-1, 0))
    rays /= np.abs(rays).max(axis=1, keepdims=True)
    power = power[:, None]
    dx, dz = rays.T
    radius = (np.abs(dx)**power + np.abs(dz)**power)**(-1/power)
    rings = np.empty((len(y), sides, 3))
    rings[..., 0] = cx[:, None] + (width/2)[:, None]*dx*radius
    rings[..., 1] = y[:, None]
    rings[..., 2] = cz[:, None] + np.where(dz >= 0, front[:, None], back[:, None])*dz*radius
    lower = np.arange((len(y)-1)*sides).reshape(-1, sides)
    nxt = np.roll(lower, -1, axis=1)
    quads = np.stack((lower, nxt, nxt+sides, lower+sides), -1).reshape(-1, 4)
    return rings, quads


def measure_sections(rings):
    """Read the neutral envelopes, including edits away from the four axes.

    Use the two original lateral seam samples to locate the depth split.
    A general edited ring need not itself be a superellipse.
    """
    q = np.asarray(rings, dtype=float)
    if (q.ndim != 3 or q.shape[2] != 3 or q.shape[1] < 4 or q.shape[1] % 4
            or not np.isfinite(q).all()):
        raise ValueError("Expected finite rings (K, 4*m, 3) in loft order")
    x, y, z = np.moveaxis(q, -1, 0)
    if np.any(y != y[:, :1]):
        raise ValueError("Measure horizontal rings before rotating or posing the part")
    quarter = q.shape[1] // 4
    split = (z[:, quarter] + z[:, -quarter]) / 2
    bounds = np.column_stack((y[:, 0], x.min(1), x.max(1), z.min(1), z.max(1)))
    return from_bounds(bounds, center_z=split)


def orbital_support(lateral, height, *, fullness, band):
    """Return normalized anterior depth added at the temples of a section.

    lateral=x/half-width, height in the caller's vertical unit. This is
    applied to the anterior chart only. Both axes and the profile extremum
    stay fixed. The cap on fullness keeps the uncut derivative monotonic.
    """
    a,b,c,d=band
    if not a<b<=c<d or not 0.<=fullness<1.25:
        raise ValueError('Use ordered shoulder heights and a monotone cross-section')
    def ease(t):
        t=np.clip(t,0.,1.)
        return t*t*(3.-2.*t)
    s=np.clip(np.asarray(lateral,float),-1.,1.)
    v=np.asarray(height,float)
    return fullness*ease((v-a)/(b-a))*ease((d-v)/(d-c))*s**4*np.sqrt(1.-s*s)
