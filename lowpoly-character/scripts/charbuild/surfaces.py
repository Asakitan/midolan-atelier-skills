"""Two-sided ray hits and unsigned surface distances, in one common 3D frame.

Pass evaluated positions, not rest positions, for a posed query. Faces use
zero-based indices into vertices. No material, camera or rig conventions.
"""
import numpy as np

_EPS = 64 * np.finfo(np.float64).eps
_TILE = 16384


def _rows(name, values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError(f"{name} must contain finite (N, 3) coordinates")
    return x


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _possible(p, direction, lo, hi, best):
    """Conservative point/box or half-ray/slab rejection; axes may be parallel."""
    if direction is None:
        delta = np.maximum(np.maximum(lo - p, p - hi), 0.)
        return _dot(delta, delta) <= best * best
    flat = direction == 0.
    denom = np.where(flat, 1., direction)
    near, far = np.where(direction < 0., hi, lo), np.where(direction < 0., lo, hi)
    # A subnormal direction component can put a slab beyond finite range.
    with np.errstate(over="ignore"):
        entry = np.where(flat, -np.inf, (near - p) / denom).max(axis=-1)
        exit_ = np.where(flat, np.inf, (far - p) / denom).min(axis=-1)
    outside = np.any(flat & ((p < lo) | (p > hi)), axis=-1)
    return ~outside & (np.maximum(entry, 0.) <= np.minimum(exit_, best))


def _pairs(points, directions, faces, best):
    """Split face boxes spatially, then intersect only bounded query tiles.

    The caller tightens best between yields. A face occurs in exactly one
    leaf, including coincident faces with identical centroids.
    """
    lo, hi = faces.min(axis=1), faces.max(axis=1)
    pad = _EPS * np.maximum(np.abs(lo), np.abs(hi)).max(axis=1, keepdims=True)
    lo, hi = lo - pad, hi + pad
    centres = (lo + hi) * .5

    def visit(rows, ids):
        low, high = lo[ids].min(axis=0), hi[ids].max(axis=0)
        dirs = None if directions is None else directions[rows]
        rows = rows[_possible(points[rows], dirs, low, high, best[rows])]
        if not len(rows):
            return
        if len(ids) > 128:
            axis = np.argmax(high - low)
            mid = len(ids) // 2
            order = ids[np.argpartition(centres[ids, axis], mid)]
            left, right = order[:mid], order[mid:]
            if points[rows, axis].mean() > centres[right[0], axis]:
                left, right = right, left
            yield from visit(rows, left)
            yield from visit(rows, right)
            return
        step = _TILE // len(ids)
        for start in range(0, len(rows), step):
            batch = rows[start:start + step]
            dirs = None if directions is None else directions[batch, None]
            mask = _possible(points[batch, None], dirs, lo[ids], hi[ids], best[batch, None])
            i, j = np.nonzero(mask)
            if len(i):
                yield batch[i], ids[j]

    if len(faces) and len(points):
        yield from visit(np.arange(len(points)), np.arange(len(faces)))


def _intersect(p, direction, faces, valid, longest2):
    # Shear along the largest ray component. Shared edge functions then use
    # exactly the same two projected vertices, even on a distant tilted mesh.
    axis = np.argmax(np.abs(direction), axis=1)
    row = np.arange(len(axis))
    rel = faces - p[:, None]
    depth = rel[row, :, axis] / direction[row, axis, None]

    def projected(k):
        return rel[row, :, k] - depth * direction[row, k, None]

    # Cross the two rows of projected vertex coordinates to get the three
    # signed subareas opposite the respective original vertices.
    weights = np.cross(projected((axis + 1) % 3), projected((axis + 2) % 3))
    det = weights.sum(axis=1)
    valid &= det != 0.
    bary = weights / np.where(valid, det, 1.)[:, None]
    valid &= bary.min(axis=1) >= -_EPS
    distance = _dot(depth, bary)
    distance[np.abs(distance) <= _EPS * np.sqrt(longest2)] = 0.
    valid &= distance >= 0.
    bary = np.maximum(bary, 0.)
    bary /= np.where(valid, bary.sum(axis=1), 1.)[:, None]
    return np.where(valid, distance, np.inf), bary


def _solve(p, direction, faces):
    """Test a ray or project onto the face plane and its three closed edges."""
    a, b, c = faces.transpose(1, 0, 2)
    s, t = b - a, c - a
    n = np.cross(s, t)
    area2 = _dot(n, n)
    area = np.sqrt(area2)
    longest2 = np.maximum.reduce((_dot(s, s), _dot(t, t), _dot(c - b, c - b)))
    valid = area > _EPS * longest2
    if direction is not None:
        # Classify parallelism before subtracting a distant ray origin.
        valid &= np.abs(_dot(n, direction)) > _EPS * area
        return _intersect(p, direction, faces, valid, longest2)

    v = p - a
    dual = np.divide(n, area2[:, None], out=np.zeros_like(n), where=valid[:, None])
    y, z = _dot(v, np.cross(t, dual)), _dot(v, np.cross(dual, s))
    bary = np.column_stack((1. - y - z, y, z))
    inside = valid & (bary.min(axis=1) >= 0.)
    residual = v - y[:, None] * s - z[:, None] * t
    squared = np.where(inside, _dot(residual, residual), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        # Degenerate faces reduce to segments; a zero-length edge is a point.
        edge = faces[:, j] - faces[:, i]
        rel = p - faces[:, i]
        length2 = _dot(edge, edge)
        u = np.clip(_dot(rel, edge) / np.where(length2 > 0., length2, 1.), 0., 1.)
        delta = rel - u[:, None] * edge
        test = _dot(delta, delta)
        use = test < squared
        squared[use] = test[use]
        bary[use] = 0.
        bary[use, i], bary[use, j] = 1. - u[use], u[use]
    return np.sqrt(squared), bary


def _query(points, directions, vertices, triangles):
    vertices = _rows("vertices", vertices)
    indices = np.asarray(triangles)
    if (indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu"
            or (indices.size and (indices.min() < 0 or indices.max() >= len(vertices)))):
        raise ValueError("triangles must be (F, 3) integer vertex indices in range")
    faces = vertices[indices]
    best = np.full(len(points), np.inf)
    face = np.full(len(points), -1, dtype=np.intp)
    weights = np.full_like(points, np.nan)
    for rows, ids in _pairs(points, directions, faces, best):
        d = None if directions is None else directions[rows]
        distance, bary = _solve(points[rows], d, faces[ids])
        # Take one winner per query. Resolve exact depth ties by original row.
        keep = (distance < best[rows]) | ((distance == best[rows]) & (ids < face[rows]))
        if not keep.any():
            continue
        hits = np.flatnonzero(keep)
        order = hits[np.lexsort((ids[hits], distance[hits], rows[hits]))]
        winners = order[np.r_[True, np.diff(rows[order]) != 0]]
        k = rows[winners]
        best[k], face[k], weights[k] = distance[winners], ids[winners], bary[winners]
    return best, face, weights


def first_hit(origins, directions, vertices, triangles):
    """Return distance (R,), face (R,) and barycentric weights (R, 3).

    Origins and nonzero directions are matching (R, 3) arrays. Distance is
    Euclidean; t=0 is eligible. Ignore parallel, coplanar and degenerate
    triangles. Misses return +inf, -1 and three NaNs, respectively.
    """
    origins = _rows("origins", origins)
    directions = _rows("directions", directions)
    scale = np.max(np.abs(directions), axis=1, keepdims=True)
    if directions.shape != origins.shape or np.any(scale == 0.):
        raise ValueError("each origin needs one nonzero direction")
    directions = directions / scale
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return _query(origins, directions, vertices, triangles)


def closest_point(points, vertices, triangles):
    """Return nearest position (N, 3), unsigned distance, face and weights.

    Points are (N, 3); edge and vertex minima count. An empty mesh returns
    NaN positions, +inf distances, -1 indices and NaN barycentric weights.
    """
    points = _rows("points", points)
    distance, face, bary = _query(points, None, vertices, triangles)
    nearest = np.full_like(points, np.nan)
    ok = face >= 0
    corners = np.asarray(vertices, dtype=float)[np.asarray(triangles)[face[ok]]]
    nearest[ok] = np.einsum("ij,ijk->ik", bary[ok], corners)
    return nearest, distance, face, bary
