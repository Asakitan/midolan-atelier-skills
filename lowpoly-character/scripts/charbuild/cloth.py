"""Sampled secondary motion of small guide cages. World axes: +X right, +Y up, +Z front."""
from typing import NamedTuple

import numpy as np

__all__ = ["Motion", "guide_edges", "panel_weights", "simulate", "local_deltas"]


class Motion(NamedTuple):
    """World offsets (F,N,3) and worst post-projection residuals (F,), all in U."""
    offset: np.ndarray
    length_error: np.ndarray
    penetration: np.ndarray


def _count(n, label):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(n)


def _real(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float, copy=False)


def _positive(value, label):
    x = _real(value, label)
    if x.ndim or x <= 0.:
        raise ValueError(f"{label} must be a positive scalar")
    return float(x)


def _grid(rows, columns, closed):
    rows = _count(rows, "rows")
    columns = _count(columns, "columns")
    if rows * columns < 2 or (closed and columns < 3):
        raise ValueError("Need at least two guides, or three columns around a ring")
    return rows, columns


def guide_edges(rows, columns=1, *, closed=False, diagonals=False):
    """Return integer links for a row-major chain, strip or tube. No duplicate seam."""
    rows, columns = _grid(rows, columns, closed)
    if diagonals and min(rows, columns) < 2:
        raise ValueError("Diagonals require at least one four-corner panel")
    grid = np.arange(rows * columns).reshape(rows, columns)
    a = np.arange(columns if closed else columns-1)
    b = (a+1) % columns
    links = [(grid[:-1], grid[1:]), (grid[:, a], grid[:, b])]
    if diagonals:
        links += [(grid[:-1, a], grid[1:, b]), (grid[:-1, b], grid[1:, a])]
    return np.vstack([np.column_stack((i.ravel(), j.ravel())) for i, j in links])


def panel_weights(stations, rows, columns=1, *, closed=False):
    """Map (vertex, 2) fractional (row, column) stations to dense guide weights.

    These are indices in the sewn chart, not packed UVs. Closed columns wrap.
    Use measured arc lengths to place intermediate stations between two guides.
    """
    rows, columns = _grid(rows, columns, closed)
    samples = _real(stations, "stations")
    if samples.ndim != 2 or samples.shape[1] != 2 or not len(samples):
        raise ValueError("Expected a non-empty (vertices, 2) array of stations")
    row, col = samples.T
    if np.any((row < 0.) | (row > rows-1)) or (
            not closed and np.any((col < 0.) | (col > columns-1))):
        raise ValueError("Station outside the sewn chart")
    col = col % columns
    i, j = row.astype(int), col.astype(int)
    a, b = row-i, col-j
    j %= columns  # A tiny negative seam coordinate can round up to columns.
    out = np.zeros((len(row), rows*columns))
    for r, wr in ((i, 1.-a), (np.minimum(i+1, rows-1), a)):
        for c, wc in ((j, 1.-b), ((j+1) % columns, b)):
            out[np.arange(len(row)), r*columns+c] += wr*wc
    return out


def _groups(edges, fixed):
    # Parallel edges in one pass never write to the same moving particle.
    batches = []
    for k, (i, j) in enumerate(edges):
        if fixed[i] and fixed[j]:
            continue
        for used, group in batches:
            if i not in used and j not in used:
                break
        else:
            used, group = set(), []
            batches.append((used, group))
        used.update((i, j))
        group.append(k)
    weight = (~fixed).astype(float)
    for _, group in batches:
        k = np.asarray(group)
        i, j = edges[k].T
        share = (weight[i] / (weight[i]+weight[j]))[:, None]
        yield k, i, j, share


def _radial(x, capsule):
    a, axis = capsule[:3], capsule[3:6]-capsule[:3]
    r = x-a
    square = axis @ axis
    if square > 0.:
        r -= np.clip((r @ axis) / square, 0., 1.)[:, None]*axis
    return r


def _project(x, q, links, groups, fixed, capsules, iterations):
    i, j = links.T
    ref = q[j]-q[i]
    lengths = np.linalg.norm(ref, axis=1, keepdims=True)
    if np.any(lengths == 0.):
        raise ValueError("Collapsed driver link; check seams and intermediate poses")
    x[fixed] = q[fixed]
    for _ in range(iterations):
        for k, a, b, share in groups:
            chord = x[b]-x[a]
            size = np.linalg.norm(chord, axis=1, keepdims=True)
            # A coincident prediction uses the driven direction, not a random axis.
            goal = np.divide(chord*lengths[k], size, out=ref[k], where=size > 0.)
            error = chord-goal
            x[a] += share*error
            x[b] -= (1.-share)*error
        for cap in capsules:
            radius = cap[6]
            delta = _radial(x, cap)
            dist = np.linalg.norm(delta, axis=1)
            hit = (dist < radius) & ~fixed
            if not hit.any():
                continue
            centre = hit & (dist <= 1.e-12*radius)
            if centre.any():
                # Deterministic perpendicular even on the axis or at a sphere centre.
                axis = cap[3:6]-cap[:3]
                normal = np.eye(3)[np.argmin(abs(axis))]
                if axis @ axis > 0.:
                    normal -= axis * ((normal @ axis)/(axis @ axis))
                delta[centre] = normal / np.linalg.norm(normal)
                dist[centre] = 0.
            direction = delta[hit] / np.where(dist[hit] > 0., dist[hit], 1.)[:, None]
            x[hit] += direction*(radius-dist[hit])[:, None]

    # Include immovable anchors and conflicts between constraints in the report.
    final = np.linalg.norm(x[j]-x[i], axis=1, keepdims=True)
    penetration = 0.
    for cap in capsules:
        distance = np.linalg.norm(_radial(x, cap), axis=1)
        penetration = max(penetration, cap[6]-distance.min())
    return np.max(abs(final-lengths)), penetration


def simulate(guides, edges, pinned, *, dt, meters_per_unit, frequency_hz=3.,
             damping_ratio=.45, gravity_m_s2=(0., 0., 0.), capsules=None,
             substeps=4, iterations=6):
    """Integrate offsets from a world trajectory (F,N,3), not new absolute keys.

    Supply unique index pairs, pin indices, seconds per sample and metres per U.
    Frequency and damping ratio may be scalar or per-node. The external load is
    a residual acceleration (3,) or (F,N,3), zero for a pre-hung stationary cut.
    Each capsule is (ax,ay,az,bx,by,bz,radius) in U; use (K,7) or (F,K,7).
    Residuals at f include every substep ending in (f-1,f], or the initial solve.
    """
    guide = _real(guides, "guides")
    if guide.ndim != 3 or guide.shape[2] != 3 or min(guide.shape[:2]) < 2:
        raise ValueError("Expected (frames, nodes, 3), at least two frames and two nodes")
    frames, nodes, _ = guide.shape
    dt = _positive(dt, "dt")
    scale = _positive(meters_per_unit, "meters_per_unit")
    substeps = _count(substeps, "substeps")
    iterations = _count(iterations, "iterations")
    links, pins = np.asarray(edges), np.asarray(pinned)
    if (links.dtype.kind not in "iu" or links.ndim != 2 or links.shape[1] != 2
            or not len(links) or links.min() < 0 or links.max() >= nodes
            or np.any(links[:, 0] == links[:, 1])
            or len(np.unique(np.sort(links, axis=1), axis=0)) != len(links)):
        raise ValueError("Expected unique, non-self edge pairs of valid guide indices")
    if (pins.dtype.kind not in "iu" or pins.ndim != 1 or not len(pins)
            or pins.min() < 0 or pins.max() >= nodes):
        raise ValueError("Pin at least one guide by integer index")
    fixed = np.zeros(nodes, dtype=bool)
    fixed[pins] = True
    groups = tuple(_groups(links, fixed))
    freq = _real(frequency_hz, "frequency_hz")
    ratio = _real(damping_ratio, "damping_ratio")
    if (freq.shape not in ((), (nodes,)) or ratio.shape not in ((), (nodes,))
            or np.any(freq <= 0.) or np.any(ratio < 0.)):
        raise ValueError("Expected positive frequencies and non-negative damping ratios per guide")
    load = _real(gravity_m_s2, "gravity_m_s2")
    if load.shape not in ((3,), guide.shape, (frames, 1, 3)):
        raise ValueError("Use a world vector or a time series (F,1,3) or (F,N,3)")
    load = np.broadcast_to(load/scale, guide.shape)
    caps = np.empty((0, 7)) if capsules is None else _real(capsules, "capsules")
    if (caps.ndim not in (2, 3) or caps.shape[-1] != 7 or np.any(caps[..., 6] < 0.)
            or (caps.ndim == 3 and len(caps) != frames)):
        raise ValueError("Expected (K,7) or (F,K,7) capsules with non-negative radius")
    caps = np.broadcast_to(caps, (frames, *caps.shape[-2:]))

    h = dt/substeps
    omega = 2.*np.pi*freq
    stiffness = np.square(omega).reshape(-1, 1)
    denominator = (1.+2.*h*ratio*omega).reshape(-1, 1)+h*h*stiffness
    tangent = np.gradient(guide, axis=0)
    offsets = np.empty_like(guide)
    residual = np.zeros((frames, 2))
    x = guide[0].copy()
    residual[0] = _project(x, guide[0], links, groups, fixed, caps[0], iterations)
    offsets[0] = x-guide[0]
    velocity = np.zeros_like(x)
    for f in range(1, frames):
        # Hermite drive in frame time, with analytic acceleration in U/s^2.
        start, end = guide[f-1], guide[f]
        b = tangent[f-1]
        c = 3.*(end-start)-2.*b-tangent[f]
        d = b+tangent[f]-2.*(end-start)
        delta = offsets[f-1]
        for s in range(1, substeps+1):
            t, mid = s/substeps, (s-.5)/substeps
            q = end if s == substeps else start+t*(b+t*(c+t*d))
            force = (1.-mid)*load[f-1]+mid*load[f]-(2.*c+6.*mid*d)/(dt*dt)
            speed = (velocity+h*(force-stiffness*delta))/denominator
            x = q+delta+h*speed
            contact = (1.-t)*caps[f-1]+t*caps[f]
            err = _project(x, q, links, groups, fixed, contact, iterations)
            residual[f] = np.maximum(residual[f], err)
            updated = x-q
            velocity = (updated-delta)/h
            delta = updated
        offsets[f] = delta
    if not np.isfinite(offsets).all() or not np.isfinite(residual).all():
        raise ArithmeticError("Non-finite motion; check units, acceleration and timestep")
    return Motion(offsets, *residual.T)


def local_deltas(world, parents, bases, *, meters_per_unit):
    """Convert total world offsets (F,N,3) in U to local translation keys in metres.

    A parent index of -1 has no additive motion. Each 3x3 basis maps the
    translation channel to world axes for that frame (no unit factor).
    """
    d = _real(world, "world")
    scale = _positive(meters_per_unit, "meters_per_unit")
    if d.ndim != 3 or d.shape[2] != 3 or min(d.shape[:2]) < 1:
        raise ValueError("Expected world offsets (F,N,3)")
    frames, nodes, _ = d.shape
    p = np.asarray(parents)
    if p.dtype.kind not in "iu" or p.shape != (nodes,) or p.min() < -1 or p.max() >= nodes:
        raise ValueError("Expected one parent index or -1 per guide")
    pending = p.copy()
    for _ in range(nodes):
        active = pending >= 0
        if not active.any():
            break
        pending[active] = p[pending[active]]
    else:
        raise ValueError("Cycle in the guide hierarchy")
    basis = _real(bases, "bases")
    if basis.shape not in ((nodes, 3, 3), (frames, nodes, 3, 3)):
        raise ValueError("Expected (N,3,3) or (F,N,3,3) local-to-world bases")
    relative = d.copy()
    children = p >= 0
    relative[:, children] -= d[:, p[children]]
    try:
        local = np.linalg.solve(basis, (scale*relative)[..., None])[..., 0]
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular local-to-world basis") from error
    if not np.isfinite(local).all():
        raise ArithmeticError("Non-finite local keys; check basis conditioning and scale")
    return local
