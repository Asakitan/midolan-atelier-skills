"""Geometry and coverage for a tight textile. Length unit and palette are caller choices.

Operate on sewn vertices, never independently offset UV copies. A positive
separating projection bounds instantaneous distance; it is not a signed
inside/outside test, a proof across frames or a simulation of real fabric.
"""
import numpy as np
from numba import njit

from .visibility import _mesh


def _unit(vec):
    length = np.linalg.norm(vec, axis=-1, keepdims=True)
    if np.any(length <= 0.) or not np.isfinite(length).all():
        raise ValueError("Degenerate direction; inspect seams and face winding")
    return vec / length


def normals(points, faces):
    """Angle-weighted unit normals on coherent outward-facing triangles."""
    p, f = _mesh(points, faces)
    xyz = p[f]
    n = np.zeros_like(p)
    for i in range(3):
        a, b, c = np.roll(xyz, -i, axis=1).transpose(1, 0, 2)
        u, v = b - a, c - a
        w = np.cross(u, v)
        angle = np.arctan2(np.linalg.norm(w, axis=1), np.sum(u*v, axis=1))
        np.add.at(n, f[:, i], angle[:, None] * _unit(w))
    return _unit(n)


def inset(points, faces, thickness):
    """Propose an interior carrier, one positive thickness per vertex or scalar.

    Returns the new coordinates and the least dot between corresponding
    triangle normals. Reject tangential/reversed elements before further
    clearance tests. Does not weld loose pieces or infer an anatomical form.
    """
    p, f = _mesh(points, faces)
    h = np.broadcast_to(np.asarray(thickness, float), (len(p),))
    if not np.isfinite(h).all() or np.any(h <= 0.):
        raise ValueError("Expected strictly positive, finite thickness")
    q = p - h[:, None] * normals(p, f)
    def face_directions(x):
        a, b, c = x[f].transpose(1, 0, 2)
        return _unit(np.cross(b-a, c-a))
    least = float(np.sum(face_directions(p)*face_directions(q), axis=1).min())
    if least <= 0.:
        raise ValueError("Offset folds locally: reduce thickness or repair the sharp region")
    return q, least


@njit
def _interval(points, x, y, z):
    a = points[0, 0]*x + points[0, 1]*y + points[0, 2]*z
    b = points[1, 0]*x + points[1, 1]*y + points[1, 2]*z
    c = points[2, 0]*x + points[2, 1]*y + points[2, 2]*z
    return min(a, b, c), max(a, b, c)


@njit
def _gap(a, b, x, y, z):
    length = np.sqrt(x*x + y*y + z*z)
    if length == 0.:
        return 0.
    lo, hi = _interval(a, x, y, z)
    mi, ma = _interval(b, x, y, z)
    return max(lo-ma, mi-hi, 0.) / length


@njit
def _cross_gap(a, b, u, v):
    return _gap(a, b, u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])


@njit
def _test(tria, trib, na, nb, ea, eb, lo, hi, low, high, ia, ib, iaxes, ibaxes, cap, same):
    # X sweep. Axis-aligned gaps alone exclude distant pairs. For the rest,
    # try the two area normals, in-plane normals and pairwise edge crosses.
    worst, wi, wj, count, unresolved = cap, -1, -1, 0, 0
    start = 0
    for i in iaxes:
        while start < len(ibaxes) and high[ibaxes[start], 0] < lo[i, 0]-cap:
            start += 1
        for k in range(start, len(ibaxes)):
            j = ibaxes[k]
            if low[j, 0] > hi[i, 0]+cap:
                break
            if same and i >= j:
                continue
            if (high[j, 0] < lo[i, 0]-cap or high[j, 1] < lo[i, 1]-cap or high[j, 2] < lo[i, 2]-cap
                    or low[j, 1] > hi[i, 1]+cap or low[j, 2] > hi[i, 2]+cap):
                continue
            if same:
                touch = False
                for m in range(3):
                    for n in range(3):
                        if ia[i, m] == ib[j, n]:
                            touch = True
                if touch:
                    continue
            a, b = tria[i], trib[j]
            u, v = na[i], nb[j]
            count += 1
            d = max(_gap(a, b, u[0], u[1], u[2]), _gap(a, b, v[0], v[1], v[2]))
            if d < worst or d == 0.:
                for m in range(3):
                    d = max(d, _cross_gap(a, b, u, ea[i, m]), _cross_gap(a, b, v, eb[j, m]))
                    for n in range(3):
                        d = max(d, _cross_gap(a, b, ea[i, m], eb[j, n]))
            if d == 0.:
                unresolved += 1
            if d < worst:
                worst, wi, wj = d, i, j
    return worst, wi, wj, count, unresolved


def separation(points, faces, cap, *, other=None):
    """Lower bound capped at cap in the caller's units, one pose, float64.

    other=(points2,faces2) checks all cross-layer pairs. Omitting other
    checks non-adjacent pairs in a single already-welded mesh. A zero result
    requires inspection (includes touching, crossing and numerical ambiguity).
    """
    if not np.isfinite(cap) or cap <= 0.:
        raise ValueError("Expected a positive distance cap")
    a, f = _mesh(points, faces)
    b, g = (a, f) if other is None else _mesh(*other)
    center = .5 * (a.min(0)+a.max(0))
    aa, bb = a[f]-center, b[g]-center
    axis = int(np.argmax(np.ptp(a, axis=0)))
    lo, hi = np.roll(aa.min(1), -axis, axis=1), np.roll(aa.max(1), -axis, axis=1)
    low, high = np.roll(bb.min(1), -axis, axis=1), np.roll(bb.max(1), -axis, axis=1)
    ea, eb = np.roll(aa, -1, axis=1)-aa, np.roll(bb, -1, axis=1)-bb
    na, nb = [_unit(np.cross(e[:, 0], e[:, 1])) for e in (ea, eb)]
    gap, i, j, count, unresolved = _test(aa, bb, na, nb, ea, eb, lo, hi, low, high,
                                          f, g, lo[:, 0].argsort(), low[:, 0].argsort(),
                                          float(cap), other is None)
    return dict(cap=float(cap), bound=gap, pair=[i, j] if i >= 0 else None,
                candidates=count, unresolved=unresolved)


def coverage(cosine, optical_depth, *, grazing):
    """One-sided coverage proxy. Use positive view cosines and linear-light RGB."""
    c, tau = np.broadcast_arrays(np.asarray(cosine, float), np.asarray(optical_depth, float))
    if (not 0. < grazing <= 1. or not (np.isfinite(c).all() and np.isfinite(tau).all())
            or np.any(tau < 0.) or np.any((c < 0.) | (c > 1.))):
        raise ValueError("Expected cosines in [0,1], nonnegative density, grazing floor in (0,1]")
    return -np.expm1(-tau / np.maximum(c, grazing))
