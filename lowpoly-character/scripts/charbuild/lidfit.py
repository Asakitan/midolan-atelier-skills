"""Head-local eyelid fitting. Right-handed X right, Y up, Z forward; lengths in U.

All curves run from inner to outer canthus, including the opposite eye. No
camera, character-specific scale, mesh index convention or Blender dependency.
"""
import numpy as np


_EPS = 128 * np.finfo(float).eps


def _xyz(a):
    a = np.asarray(a, dtype=float)
    if a.shape[-1:] != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected finite XYZ coordinates")
    return a


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _axis(v):
    v = _xyz(v)
    if v.shape != (3,) or not np.any(v):
        raise ValueError("Expected one nonzero axis")
    v = v / np.max(np.abs(v))
    return v / np.linalg.norm(v)


def _sphere(center, radius):
    c = _xyz(center)
    if c.shape != (3,) or np.ndim(radius) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected one center and a positive sphere radius")
    return c, float(radius)


def _steps(steps):
    if not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")


def _closest(a, b):
    """Closest distance to origin and parameter, including stationary segments."""
    d = b - a
    dd = _dot(d, d)
    # Start at the closer end. A long near-tangent segment can otherwise
    # lose its small clearance through cancellation at a fraction near 1.
    left, right = -_dot(a, d), _dot(b, d)
    flip = left > right
    u = np.divide(np.minimum(left, right), dd, out=np.zeros_like(dd), where=dd > 0)
    u = np.clip(u, 0., 1.)
    offset = u[..., None]*d
    q = np.where(flip[..., None], b-offset, a+offset)
    return np.linalg.norm(q, axis=-1), np.where(flip, 1.-u, u)


def chord_clearance(a, b, center, radius):
    """Signed minimum gap (U) and fraction along each linear XYZ segment."""
    c, r = _sphere(center, radius)
    dist, u = _closest((_xyz(a)-c)/r, (_xyz(b)-c)/r)
    return (dist-1.)*r, u


def meeting_curve(t, inner, outer, *, drop=(0., 0.), sag=0., up=(0., 1., 0.)):
    """Interpolate the lowered endpoints. Positive drop and sag go against up."""
    t = np.asarray(t, float)
    if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or t[-1] != 1 or
            not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Use increasing stations from 0 (inner) to 1 (outer)")
    a, b = _xyz(inner), _xyz(outer)
    h = np.asarray(drop, float)
    if (a.shape != (3,) or b.shape != (3,) or h.shape != (2,) or
            not np.isfinite(h).all() or np.ndim(sag) or not np.isfinite(sag)):
        raise ValueError("Expected two corners, two finite drops and a finite sag")
    v = _axis(up)
    t = t[:, None]
    return (1.-t)*(a-h[0]*v) + t*(b-h[1]*v) - 4.*t*(1.-t)*sag*v


def _lift(a, b, f, fixed):
    """Clear violated chords by lifting b, or both ends, in unit-sphere space."""
    # Intersect the sphere with the plane of travel and f. Coordinates x,z
    # run along the projected chord and along f; the section radius is rho.
    z, w = a@f, b@f
    along = b-a - (w-z)[:, None]*f
    span = np.linalg.norm(along, axis=1)
    x = _dot(a, along)/span
    slack = np.maximum(0., _dot(a, a)-1.)
    rho2 = np.maximum(0., x*x+z*z-slack)
    rho = np.sqrt(rho2)
    if fixed:
        # Forward tangent from fixed (x,z). Continue it to b's abscissa.
        if np.any((z <= _EPS) & (slack <= _EPS)):
            raise ValueError("Grazing anchor: move the support outward or change forward")
        d = x*x+z*z
        root = rho*np.sqrt(slack)
        tx = (rho2*x + root*z)/d
        tz = (rho2*z - root*x)/d
        if np.any(tz <= _EPS):
            raise ValueError("No finite forward tangent for this chord")
        return (rho2-tx*(x+span))/tz - w
    # Both ends free: translate the line to its parallel upper tangent.
    return (rho*np.hypot(span, w-z) + (w-z)*x)/span - z


def blink_keys(upper, lower, closed, center, radius, *, margin=0., steps=4,
               forward=(0., 0., 1.), max_lift=None):
    """Return closure levels and XYZ keys of shape (steps+1, 2, N, 3).

    Supply three matching (N,3) curves on the forward side of the eye.
    The open rims are fixed. Closed positions retain their transverse shape;
    interior samples receive forward corrections for the *whole* linear
    segment. With one segment the common closed depth may also need to move.
    max_lift optionally caps the allowed extra depth over the raw linear
    interpolation, in U. Exceeding it rejects rather than clips the fit.
    """
    _steps(steps)
    c, r = _sphere(center, radius)
    if np.ndim(margin) or margin < 0 or not np.isfinite(r+margin):
        raise ValueError("Expected a finite non-negative margin")
    if max_lift is not None and (np.ndim(max_lift) or not np.isfinite(max_lift) or max_lift < 0):
        raise ValueError("Expected a finite non-negative forward correction budget")
    guard = r+margin
    f = _axis(forward)
    a, b, line = map(_xyz, (upper, lower, closed))
    if a.ndim != 2 or len(a) < 2 or not (a.shape == b.shape == line.shape):
        raise ValueError("Pair all three curves at the same (N,3) stations")
    start = np.stack([a, b])
    levels = np.linspace(0., 1., steps+1)
    u = levels[:, None, None, None]
    path = (1.-u)*((start-c)/guard) + u*((line-c)/guard)
    depth = path@f
    if np.any(depth < -_EPS):
        raise ValueError("Rim behind the equator; check center and forward")
    if np.any(np.linalg.norm(path[0], axis=-1) < 1.-_EPS):
        raise ValueError("Open rim violates the requested clearance; refit it first")

    # A screen-preserving lift in the fixed lid frame, not a camera projection.
    lateral = path - depth[..., None]*f
    skin = np.sqrt(np.maximum(0., 1.-_dot(lateral, lateral)))
    path[1:] += np.maximum(0., skin-depth)[1:, ..., None]*f
    # Keep the boundary keys fixed. Lifting an interior key only increases
    # distances in this hemisphere, including on its adjacent segment.
    for k in range(steps):
        p, q = path[k], path[k+1]
        if k and k == steps-1:
            p, q = q, p
        fixed = k == 0 or k == steps-1
        hit = _closest(p, q)[0] < 1.-_EPS
        if hit.any():
            shift = np.maximum(0., _lift(p[hit], q[hit], f, fixed))[:, None]*f
            q[hit] += shift
            if not fixed:
                p[hit] += shift
    if steps == 1:
        # The two constraints act on a single closing edge, never two strips.
        use_lower = (path[-1, 1]-path[-1, 0])@f > 0.
        path[-1, 0, use_lower] = path[-1, 1, use_lower]
        path[-1, 1] = path[-1, 0]
    if max_lift is not None:
        lift = np.max(path@f - depth)*guard
        if lift > max_lift + _EPS*guard:
            raise ValueError(f"Forward lift {lift:g} U exceeds {max_lift:g} U; "
                             "check target depth and grazing angles, or add keys")
    keys = c+path*guard
    keys[0] = start
    gap, _ = chord_clearance(keys[:-1], keys[1:], c, r)
    if np.any(gap < margin - 8.*_EPS*guard) or not np.isfinite(keys).all():
        raise ArithmeticError("Unresolved eyelid chord; check scale and grazing supports")
    return levels, keys


def morph_tracks(levels, amount):
    """Blend absolute corrective shapes stored as deltas from the open basis."""
    knots = np.asarray(levels, float)
    a = np.asarray(amount, float)
    if (knots.ndim != 1 or len(knots) < 2 or knots[0] != 0 or knots[-1] != 1 or
            not np.isfinite(knots).all() or np.any(np.diff(knots) <= 0)):
        raise ValueError("Closure levels must increase from 0 to 1")
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Closure amount must be in [0,1]")
    x = a.ravel()
    i = np.clip(np.searchsorted(knots, x), 1, len(knots)-1)
    s = (x-knots[i-1])/(knots[i]-knots[i-1])
    weights = np.zeros((len(x), len(knots)))
    rows = np.arange(len(x))
    weights[rows, i-1], weights[rows, i] = 1.-s, s
    return weights[:, 1:].reshape(a.shape + (len(knots)-1,))


def translation_weights(delta, moves):
    """Encode one linear XYZ displacement field with four translations and Head.

    moves is a (4,3) tetrahedron enclosing zero. Output columns follow moves,
    then Head. Each row has at most three positive controls plus Head.
    """
    d, m = _xyz(delta), _xyz(moves)
    if m.shape != (4, 3):
        raise ValueError("Four XYZ control translations are required")
    scale = np.max(np.abs(m))
    if scale == 0:
        raise ValueError("Zero control span")
    basis = np.vstack([(m/scale).T, np.ones(4)])
    if np.linalg.cond(basis) > 1./np.sqrt(np.finfo(float).eps):
        raise ValueError("Degenerate control tetrahedron")
    factors = np.linalg.inv(basis)
    origin = factors[:, 3]
    if np.any(origin <= _EPS):
        raise ValueError("The control tetrahedron must strictly enclose zero")
    rel = ((d/scale) @ factors[:, :3].T)/origin
    weights = origin*(rel - rel.min(axis=-1, keepdims=True))
    total = weights.sum(axis=-1, keepdims=True)
    if np.any(total > 1.+_EPS):
        raise ValueError("Control span too small; enlarge it and refit the whole field")
    return np.concatenate([weights/np.maximum(1., total), np.maximum(0., 1.-total)], axis=-1)


def _face_distance(points):
    """Distance to the triangle interior or its edges, in radius units."""
    a, b, c = points.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    length = np.linalg.norm(normal, axis=-1)
    inside = length > 0
    edge = np.full(len(points), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        inside &= _dot(normal, np.cross(y-x, -x)) >= 0.
        edge = np.minimum(edge, _closest(x, y)[0])
    plane = np.divide(np.abs(_dot(a, normal)), length, out=edge.copy(), where=inside)
    return np.minimum(edge, plane)


def _indexed_pair(start, end, triangles):
    a, b = _xyz(start), _xyz(end)
    faces = np.asarray(triangles)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Expected two corresponding vertex arrays of shape (N,3)")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or
            faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(a)):
        raise ValueError("Expected nonempty integer triangle indices in vertex range")
    return a[faces], b[faces]


def projected_area_minimum(start, end, triangles, *, forward=(0., 0., 1.)):
    """Smallest signed projected area (U squared) and fraction per triangle.

    For a front-facing chart with linear vertex motion, even two positive
    endpoint areas may hide a transient fold. Use a fixed orthographic axis.
    A silhouette or return strip need not face this axis in the first place.
    """
    a, b = _indexed_pair(start, end, triangles)
    f = _axis(forward)
    e, g = a[:, 1]-a[:, 0], a[:, 2]-a[:, 0]
    u, v = b[:, 1]-b[:, 0]-e, b[:, 2]-b[:, 0]-g
    # Twice the signed area is the quadratic c0 + c1*t + c2*t*t.
    c0 = np.cross(e, g)@f
    c1 = (np.cross(u, g)+np.cross(e, v))@f
    c2 = np.cross(u, v)@f
    at = np.where(c1+c2 < 0., 1., 0.)
    np.divide(-.5*c1, c2, out=at, where=c2 > 0.)
    at = np.clip(at, 0., 1.)
    return .5*(c0+at*(c1+at*c2)), at


def triangle_bounds(start, end, triangles, center, radius, *, steps=16):
    """Per-triangle lower and sampled upper bounds on the minimum signed gap.

    Vertices (N,3) move linearly between endpoints. The nearest sample is at
    most 1/(2*steps) away, and no barycentric point moves faster than the
    triangle's fastest vertex. This is not an arbitrary rig collision test.
    """
    _steps(steps)
    a, b = _indexed_pair(start, end, triangles)
    c, r = _sphere(center, radius)
    p = (a-c)/r
    v = (b-a)/r
    speed = np.linalg.norm(v, axis=-1).max(axis=1)
    sample = np.full(len(a), np.inf)
    for i in range(steps+1):
        sample = np.minimum(sample, _face_distance(p+v*(i/steps)))
    lower = np.maximum(0., sample-speed/(2.*steps))
    return (lower-1.)*r, (sample-1.)*r
