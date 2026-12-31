"""Transport a closed section along one open guide. NumPy only, no scene state."""

from operator import index

import numpy as np


_EPS = 64 * np.finfo(float).eps
_STEPS = 32  # Fixed integration grid: adding mesh stations cannot rotate old ones.


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _length(a):
    return np.linalg.norm(a, axis=-1)


def _unit(a):
    length = _length(a)
    if np.any(length <= _EPS):
        raise ValueError("undefined direction; separate coincident stations or round the turn")
    return a / length[..., None]


def _real(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must have finite real values")
    return raw.astype(float, copy=False)


def _count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _guide(points, count):
    """Chord-parameter Hermite spans; invert each local arc table independently."""
    segment = np.diff(points, axis=0)
    h = _length(segment)
    if np.any(h <= _EPS * h.max()):
        raise ValueError("duplicate or numerically coincident guide stations")
    direction = segment / h[:, None]
    middle = .5 * (direction[:-1] + direction[1:])
    if np.any(_length(middle) < 1.e-6):
        raise ValueError("reversing guide; describe a return with a finite-radius arc")
    tangent = np.vstack((direction[0], middle, direction[-1]))
    a = tangent[:-1]
    b = 3 * direction - 2 * a - tangent[1:]
    c = a + tangent[1:] - 2 * direction

    u = np.linspace(0., 1., _STEPS + 1)[None, :, None]
    derivative = a[:, None] + u * (2 * b[:, None] + u * 3 * c[:, None])
    halfway = (u[:, 1:] + u[:, :-1]) * .5
    mid = a[:, None] + halfway * (2 * b[:, None] + halfway * 3 * c[:, None])
    v = _length(derivative)
    step = (v[:, :-1] + 4 * _length(mid) + v[:, 1:]) * h[:, None] / (6 * _STEPS)
    lengths = step.sum(axis=1)
    total = lengths.sum()
    # Every source station survives. Distribute only the surplus by length.
    quota = (count - len(points)) * lengths / total
    parts = 1 + np.floor(quota).astype(np.intp)
    spare = count - 1 - parts.sum()
    parts[np.argsort(parts - quota, kind="stable")[:spare]] += 1
    stations = np.r_[0, parts.cumsum()]
    arc = np.r_[0., step.ravel().cumsum()]
    s = arc[::_STEPS]
    distances = np.interp(np.arange(count), stations, s)
    t = np.interp(distances, arc, np.arange(len(arc))) / _STEPS
    i = np.minimum(t.astype(np.intp), len(h) - 1)
    local = (t - i)[:, None]
    centers = points[i] + h[i, None] * local * (a[i] + local * (b[i] + local * c[i]))
    centers[stations] = points
    tangents = _unit(a[i] + local * (2 * b[i] + local * 3 * c[i]))
    table = _unit(np.vstack((derivative[:, :-1].reshape(-1, 3), tangent[-1])))
    return centers, tangents, table, (t * _STEPS).astype(np.intp), distances, stations


def _frames(table, tangent, base, across, twist):
    """Shortest-arc transport around the shared tangent path, then authored roll."""
    scale = np.max(np.abs(across))
    if scale == 0:
        raise ValueError("across must be nonzero")
    seed = _unit(across / scale)
    seed = seed - table[0] * _dot(seed, table[0])
    if _length(seed) < 1.e-7:
        raise ValueError("across is parallel to the root tangent")

    def rotations(a, b):
        den = 1 + _dot(a, b)
        if np.any(den <= _EPS):
            raise ValueError("antipodal tangents; add a rounded turn station")
        x, y, z = np.cross(a, b).T
        o = np.zeros_like(x)
        skew = np.stack((o, -z, y, z, o, -x, -y, x, o), axis=-1).reshape(-1, 3, 3)
        return np.eye(3) + skew + (skew @ skew) / den[:, None, None]

    width = np.empty_like(table)
    width[0] = _unit(seed)
    for i, rot in enumerate(rotations(table[:-1], table[1:])):
        width[i + 1] = rot @ width[i]
    shift = rotations(table[base], tangent)
    u = np.einsum("ijk,ik->ij", shift, width[base])
    u = _unit(u - _dot(u, tangent)[:, None] * tangent)
    u = u * np.cos(twist[:, None]) + np.cross(tangent, u) * np.sin(twist[:, None])
    return u, np.cross(tangent, u)


def _triangles(count, sides, pointed):
    """CCW section as seen from +T. The final fan has a single common vertex."""
    rings = np.arange(count * sides, dtype=np.intp).reshape(count, sides)
    a, b = rings[:-1].ravel(), np.roll(rings[:-1], -1, axis=1).ravel()
    strips = np.stack((a, b, b + sides, a, b + sides, a + sides), axis=1).reshape(-1, 3)
    root = np.full(sides, count * sides, dtype=np.intp)
    start = np.column_stack((root, np.roll(rings[0], -1), rings[0]))
    end = np.column_stack((root + 1, rings[-1], np.roll(rings[-1], -1)))
    faces = np.vstack((strips, end, start))
    if pointed:
        # Repeat the index, never the position, for station-wise stroke lookup.
        rings = np.vstack((rings, root + 1))
    return faces, rings


def _audit(vertices, faces, rings, center, tangent, axes, radii, twist, pointed, profile):
    """Local checks. A separate intersection test must cover remote turns and neighbours."""
    step = np.diff(center, axis=0)
    length = _length(step)
    direction = _unit(step)
    curvature = 2 * np.diff(direction, axis=0) / (length[:-1] + length[1:])[:, None]
    a, b = (np.abs(_dot(curvature, axis[1:-1])) * radius[1:-1]
            for axis, radius in zip(axes, radii))
    if profile == "ellipse":
        load = np.hypot(a, b)
    else:
        u = np.minimum(1., a / np.where(b > 0., 2 * b, 1.))
        load = np.where(b > 0., a * u + b * (1 - u * u), a)
    bend = np.r_[0., load, 0.]

    rails = np.diff(vertices[rings], axis=0)
    advance = _dot(rails, direction[:, None]) / length[:, None]
    turn = np.degrees(2 * np.arcsin(np.clip(.5 * _length(np.diff(direction, axis=0)), 0., 1.)))
    sharp = None
    if len(rails) > 1:
        # A single jagged contour is easily missed on a smooth guide.
        before, after = rails[:-1], rails[1:]
        angle = np.arctan2(_length(np.cross(before, after)), _dot(before, after))
        i, j = np.unravel_index(np.argmax(angle), angle.shape)
        sharp = dict(station=int(i + 1), rail=int(j), degrees=float(np.degrees(angle[i, j])))

    # Check the exact triangles being returned, not just the guide.
    p, q, r = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(q - p, r - p)
    magnitude = _length(normal)
    longest = np.maximum.reduce((_length(q - p), _length(r - p), _length(r - q)))
    tiny = magnitude <= _EPS * longest ** 2
    offsets = np.zeros_like(vertices)
    offsets[rings] = vertices[rings] - center[:, None]
    outside = offsets[faces].sum(axis=1)
    sides = rings.shape[1]
    outside[-sides:] = -tangent[0]
    if not pointed:
        outside[-2 * sides:-sides] = tangent[-1]
    folded = (_dot(normal, outside) <= 0.) & ~tiny

    flags = {
        "tight_stations": np.flatnonzero(bend >= 1.).tolist(),
        "reversed_rails": np.argwhere(advance <= 0.).tolist(),
        "twist_spans": np.flatnonzero(
            np.abs(np.diff(twist[:len(center) - int(pointed)])) >= np.pi / 2).tolist(),
        "degenerate_faces": np.flatnonzero(tiny).tolist(),
        "flipped_faces": np.flatnonzero(folded).tolist(),
    }
    return dict(ok=not any(flags.values()), bend_load=bend.tolist(),
                turn_deg=np.r_[0., turn, 0.].tolist(), min_advance=float(advance.min()),
                sharpest_rail=sharp, **flags)


def sweep_lock(points, widths, thicknesses, across, *, sides=8, samples=None,
               profile="lens", roll=0.0):
    """Build a closed triangulated sweep in right-handed (+X right, +Y up, +Z front) units.

    Input: N open-guide points, full spans at each point, and a root width direction.
    End both spans at zero for one pointed vertex; positive end spans get a flat cap.
    Optional samples retains all stations; roll is in radians, global or per station.
    Inspect result["diagnostics"] before use. It does not certify global clearance.
    """
    points = _real(points, "points")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("points must be finite (N, 3) coordinates with N >= 2")
    n = len(points)
    count = n if samples is None else _count(samples, "samples")
    sides = _count(sides, "sides")
    if count < n or sides < 4 or sides % 4:
        raise ValueError("samples must retain all stations; sides must be a positive multiple of 4")
    if profile not in ("lens", "ellipse"):
        raise ValueError("profile must be 'lens' or 'ellipse'")
    across = _real(across, "across")
    if across.shape != (3,):
        raise ValueError("across must be one finite direction of shape (3,)")
    width = _real(widths, "widths")
    thick = _real(thicknesses, "thicknesses")
    twist = _real(roll, "roll")
    if twist.ndim == 0:
        twist = np.full(n, float(twist))
    if any(x.shape != (n,) for x in (width, thick, twist)):
        raise ValueError("widths, thicknesses and roll must give finite values per station")
    pointed = bool(width[-1] == 0. and thick[-1] == 0.)
    full = n - int(pointed)
    if np.any(width[:full] <= 0.) or np.any(thick[:full] <= 0.):
        raise ValueError("spans must be positive; only the last pair may both be zero")
    if np.array_equal(points[0], points[-1]):
        raise ValueError("an open guide requires distinct endpoints")

    # Use local lengths for tolerances, but test the actual rounded output positions.
    relative = points - points[0]
    scale = np.max(np.abs(relative))
    centers, tangents, table, base, arc, ids = _guide(relative / scale, count)
    centers = points[0] + scale * centers
    centers[ids] = points
    width, thick, twist = (np.interp(arc, arc[ids], x) for x in (width, thick, twist))
    u, v = _frames(table, tangents, base, across, twist)
    m = count - int(pointed)
    if profile == "ellipse":
        phi = np.arange(sides) * (2 * np.pi / sides)
        x, y = np.cos(phi), np.sin(phi)
    else:
        x = np.abs(4 * np.arange(sides) / sides - 2.) - 1.
        y = np.where(np.arange(sides) < sides // 2, 1., -1.) * (1. - x * x)
    rows = (centers[:m, None] + (.5 * width[:m, None, None] * u[:m, None]) * x[:, None]
            + (.5 * thick[:m, None, None] * v[:m, None]) * y[:, None])
    vertices = np.vstack((rows.reshape(-1, 3), centers[0], centers[-1]))
    faces, rings = _triangles(m, sides, pointed)
    diagnostics = _audit((vertices - points[0]) / scale, faces, rings,
                         (centers - points[0]) / scale, tangents, (u, v),
                         (.5 * width / scale, .5 * thick / scale), twist, pointed, profile)
    return dict(vertices=vertices, faces=faces, rings=rings, pointed=pointed,
                centers=centers, tangents=tangents, across=u, depth=v,
                widths=width, thicknesses=thick, roll=twist, s=arc / arc[-1],
                length=float(arc[-1] * scale), station_indices=ids, diagnostics=diagnostics)


def bend_strip(vertices, sides, frames):
    """Pose a sweep_lock cage in its own rest frame by proper rotations.

    frames[j] rotates ring j and the link *leaving* it. Keep frames[0]
    identity for a sewn root. The last link carries the final pole. The
    centres retain their chord lengths; this is not a collision guarantee.
    """
    p=np.asarray(vertices,float)
    r=np.asarray(frames,float)
    n=_count(sides,'sides')
    if (p.ndim!=2 or p.shape[1]!=3 or n<3 or len(p)<2*n+2 or
            (len(p)-2)%n or r.shape!=((len(p)-2)//n,3,3)
            or not np.isfinite(p).all() or not np.isfinite(r).all()
            or not np.allclose(r@r.transpose(0,2,1),np.eye(3),rtol=0.,atol=2.e-6)
            or not (np.linalg.det(r)>0.).all()):
        raise ValueError('Supply a rotation per ring, before the two polar points')
    x=p[:-2].reshape(-1,n,3)
    c=x.mean(axis=1)
    links=np.diff(np.vstack((c,p[-1])),axis=0)
    travel=np.einsum('nij,nj->ni',r,links)
    moved=c[0]+np.vstack((np.zeros(3),np.cumsum(travel,axis=0)))
    posed=(x-c[:,None,:])@r.transpose(0,2,1)+moved[:-1,None,:]
    root=c[0]+r[0]@(p[-2]-c[0])
    return np.vstack((posed.reshape(-1,3),root,moved[-1]))
