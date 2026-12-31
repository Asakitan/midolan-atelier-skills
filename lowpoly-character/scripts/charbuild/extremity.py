"""Landmark-based finger kinematics and foot rulers. NumPy, right handed, Y up.

Use one common frame and length unit. Points are rows; basis vectors are
columns. All angles are signed increments in radians unless noted otherwise.
"""
import numpy as np

_ANGULAR_EPS = np.sqrt(np.finfo(float).eps)


def _vec(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 3-vector")
    return v


def _unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length == 0:
        raise ValueError("A direction or landmark pair has zero or invalid length")
    return v / length


def _normal(u, v):
    n = np.cross(_unit(u), _unit(v))
    if np.linalg.norm(n) <= _ANGULAR_EPS:
        raise ValueError("Collinear directions cannot define a local frame")
    return _unit(n)


def palm_frame(wrist, middle, index, little, volar):
    """Return [bend axis, distal, palm-facing] from roots and a palm-facing hint.

    The first column changes sign relative to the index side on the other hand.
    Positive rotation about it always brings the distal ray toward the palm.
    """
    d = _unit(_vec(middle) - _vec(wrist))
    n = _normal(_vec(index) - _vec(little), d)
    alignment = n @ _unit(_vec(volar))
    if abs(alignment) <= _ANGULAR_EPS:
        raise ValueError("The volar hint must point out of the palm plane")
    n *= np.sign(alignment)
    return np.column_stack((np.cross(d, n), d, n))


def thumb_opposition(root, pad, target):
    """Shortest base swing (axis, radians) aiming the pad, not a reach solver."""
    a = _unit(_vec(pad) - _vec(root))
    b = _unit(_vec(target) - _vec(root))
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine <= _ANGULAR_EPS:
        if a @ b < 0:
            raise ValueError("Opposite rays need an explicit thumb hinge")
        return np.zeros(3), 0.
    return axis / sine, float(np.arctan2(sine, a @ b))


def _rotation(axis, angle):
    axis = _vec(axis)
    if np.ndim(angle) != 0 or not np.isfinite(angle):
        raise ValueError("Expected a finite scalar angle in radians")
    if angle == 0:
        return np.eye(3)
    x, y, z = _unit(axis)
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * k + (1. - np.cos(angle)) * (k @ k)


def _rows(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite (N, 3) points")
    return p


def _chain(joints):
    p = _rows(joints)
    v = np.diff(p, axis=0)
    lengths = np.linalg.norm(v, axis=1)
    if not len(v) or np.any(lengths == 0):
        raise ValueError("Each finger needs at least one link and no repeated joints")
    return p, v, lengths


def digit_profile(joints):
    """Measure lengths, total link length, root-tip chord and unsigned turns."""
    p, v, lengths = _chain(joints)
    d = v / lengths[:, None]
    a, b = d[:-1], d[1:]
    turns = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(axis=1))
    return dict(lengths=lengths, total=lengths.sum(), chord=np.linalg.norm(p[-1]-p[0]),
                turns=turns)


def digit_fk(rest, angles, axes, *, base_turns=()):
    """Pose one root-to-tip chain. Supply one hinge or one per rest link.

    Base turns are (axis, angle) pairs applied in order about fixed axes.
    Link axes are given in the common rest frame and carried by their parents.
    The output has the original (N+1, 3) shape and never mutates the input.
    """
    p, v, _ = _chain(rest)
    theta = np.asarray(angles, dtype=float)
    axis = np.asarray(axes, dtype=float)
    if theta.shape != (len(v),) or axis.shape not in ((3,), v.shape):
        raise ValueError("Expected one angle per link and a shared or per-link axis")
    q = p.copy()
    rotation = np.eye(3)
    for a, t in base_turns:
        rotation = _rotation(a, t) @ rotation
    for i, a in enumerate(np.broadcast_to(axis, v.shape)):
        rotation = rotation @ _rotation(a, theta[i])
        q[i+1] = q[i] + rotation @ v[i]
    return q


def _slice(tri, next_tri, at, tol):
    """Retain both station crossings and edges lying in the section plane."""
    d = tri[..., 2] - at
    d[abs(d) <= tol] = 0.
    e = np.roll(d, -1, axis=1)
    hit = (d < 0.) != (e < 0.)
    t = d[hit] / (d[hit] - e[hit])
    cuts = tri[hit] + t[:, None] * (next_tri[hit] - tri[hit])
    # The half-open rule emits zero or two crossings per triangle.
    flat = (d == 0.) & (e == 0.)
    lines = np.vstack((cuts.reshape(-1, 2, 3), np.stack((tri[flat], next_tri[flat]), 1)))
    return np.vstack((cuts, tri[d == 0.])), lines


def foot_sections(vertices, triangles, forward, fractions, *,
                  up=(0., 1., 0.), floor=(0., 0., 0.), width_height=None):
    """Cut one isolated foot at ordered fractions of its measured projected length.

    The frame columns are transverse, up and forward. Floor is a point on the
    support plane. Width may be clipped at a height above it; sole and roof
    use the full section. Heel and toe are scalar coordinates relative to floor.
    """
    p = _rows(vertices)
    faces = np.asarray(triangles)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(p)):
        raise ValueError("Expected non-empty (M, 3) integer triangles indexing vertices")
    s = np.asarray(fractions, dtype=float)
    if (s.ndim != 1 or not len(s) or not np.isfinite(s).all()
            or s.min() < 0 or s.max() > 1 or np.any(np.diff(s) <= 0)):
        raise ValueError("Stations must increase strictly from heel (0) toward toe (1)")
    if width_height is not None and (np.ndim(width_height) or not np.isfinite(width_height)
                                     or width_height < 0):
        raise ValueError("Expected a nonnegative finite height")
    y = _unit(_vec(up))
    x = _normal(y, _vec(forward))
    frame = np.column_stack((x, y, np.cross(x, y)))
    tri = ((p - _vec(floor)) @ frame)[faces]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    if np.any(np.linalg.norm(np.cross(a, b), axis=1) == 0):
        raise ValueError("Remove zero-area triangles before taking sections")
    lo, hi = tri[..., 2].min(), tri[..., 2].max()
    length = hi - lo
    if length <= 0:
        raise ValueError("No foot length along the chosen axis")
    tol = 64 * np.finfo(float).eps * length
    next_tri = np.roll(tri, -1, axis=1)
    data = []
    for fraction in s:
        points, lines = _slice(tri, next_tri, lo + fraction*length, tol)
        if not len(points):
            raise ValueError(f"No surface at station {fraction:g}")
        across = points[:, 0]
        if width_height is not None:
            # Cutting the section segments, not just discarding upper samples,
            # retains the true span on sloping sides and coplanar end caps.
            a, b = lines[:, 0], lines[:, 1]
            hit = (a[:, 1] < width_height) != (b[:, 1] < width_height)
            a, b = a[hit], b[hit]
            t = (width_height - a[:, 1]) / (b[:, 1] - a[:, 1])
            across = np.r_[across[points[:, 1] <= width_height + tol],
                           a[:, 0] + t * (b[:, 0] - a[:, 0])]
            if not len(across):
                raise ValueError(f"Width band misses station {fraction:g}")
        data.append((across.min(), across.max(), np.ptp(points[:, 0]),
                     points[:, 1].min(), points[:, 1].max()))
    span = np.asarray(data)
    return dict(frame=frame, heel=lo, toe=hi, length=length, fractions=s.copy(),
                span=span[:, :2], width=span[:, 1]-span[:, 0], full_width=span[:, 2],
                sole=span[:, 3], roof=span[:, 4])
