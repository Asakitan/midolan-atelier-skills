"""Directed open traces in pixel-centre coordinates (+u right, +v down).

Each [NaN, NaN] row breaks a line. No implicit closing edge, registration,
character constants, or rasterization. NumPy only.
"""
from dataclasses import dataclass

import numpy as np


def _edges(line, visible):
    p = np.asarray(line, float)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Expected an open (K, 2) line")
    known = np.isfinite(p).all(axis=1)
    if not np.all(known | np.isnan(p).all(axis=1)):
        raise ValueError("Use [NaN, NaN] only for a break, not a partial coordinate")
    if visible is not None:
        show = np.asarray(visible)
        if show.shape != known.shape or show.dtype != bool:
            raise ValueError("visible must contain one boolean per vertex")
        known &= show
    link = known[1:] & known[:-1]
    # Repeated vertices have no normal, but are not occlusion breaks.
    ids = np.flatnonzero(link & np.any(p[1:] != p[:-1], axis=1))
    if not len(ids):
        raise ValueError("No visible segment of positive length")
    begin = np.r_[True, np.diff(np.cumsum(~link)[ids]) != 0]
    return p[ids], p[ids + 1], ids, begin


@dataclass(frozen=True)
class Projection:
    """One row per query. segment is the edge's original starting row.

    t is clamped to [0, 1]. endpoint marks ends of visible runs, not inner
    knots. signed_px is the normal component, not signed Euclidean distance.
    """
    point: np.ndarray
    segment: np.ndarray
    t: np.ndarray
    endpoint: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    signed_px: np.ndarray
    distance_px: np.ndarray
    raw_t: np.ndarray

    def signed_jacobian(self):
        """(N, 3, 2) derivatives w.r.t. query, segment start and end.

        Valid on a fixed nearest-edge branch. Even at clamped projections
        raw_t enters the derivative because the edge normal also rotates.
        """
        t = self.raw_t
        return np.column_stack((np.ones_like(t), t - 1., -t))[:, :, None] * self.normal[:, None]


def project(points, line, *, visible=None):
    """Exact point-to-segment projection; ties use the earliest edge.

    Only points must be finite (N, 2). Split the target with NaN pairs or
    a per-vertex visibility mask. A rightward edge has a downward normal.
    """
    q = np.asarray(points, float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Expected finite (N, 2) query pixels")
    a, b, ids, begin = _edges(line, visible)
    v = b - a
    squared = np.einsum("ij,ij->i", v, v)
    best = np.full(len(q), np.inf)
    winner = np.zeros(len(q), np.intp)
    raw = np.zeros(len(q))
    # Bound simultaneous query/edge candidates, even for a long ink stroke.
    for start in range(0, len(a), 1024):
        block = slice(start, start + 1024)
        step = 65536 // len(a[block])
        for first in range(0, len(q), step):
            batch = slice(first, first + step)
            offset = q[batch, None] - a[block]
            u = np.einsum("ijk,jk->ij", offset, v[block]) / squared[block]
            t = u.clip(0., 1.)[:, :, None]
            error = q[batch, None] - ((1. - t) * a[block] + t * b[block])
            d2 = np.einsum("ijk,ijk->ij", error, error)
            index = d2.argmin(axis=1)
            rows = np.arange(len(index))
            use = rows[d2[rows, index] < best[batch]]
            chosen = index[use]
            best[first + use] = d2[use, chosen]
            winner[first + use] = start + chosen
            raw[first + use] = u[use, chosen]
    t = raw.clip(0., 1.)
    foot = (1. - t[:, None]) * a[winner] + t[:, None] * b[winner]
    end = np.r_[begin[1:], True]
    endpoint = ((t == 0.) & begin[winner]) | ((t == 1.) & end[winner])
    tangent = v[winner] / np.sqrt(squared[winner, None])
    normal = tangent[:, ::-1] * [-1., 1.]
    signed = np.einsum("ij,ij->i", q - foot, normal)
    return Projection(foot, ids[winner], t, endpoint, tangent, normal, signed, np.sqrt(best), raw)


def _samples(line, step_px, visible=None):
    if not np.isscalar(step_px) or not np.isfinite(step_px) or step_px <= 0.:
        raise ValueError("step_px must be positive and finite")
    a, b, _, begin = _edges(line, visible)
    starts = np.flatnonzero(begin)
    for i, j in zip(starts, np.r_[starts[1:], len(a)]):
        p = np.vstack((a[i], b[i:j]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        count = max(1, int(np.ceil(arc[-1] / step_px)))
        s = np.linspace(0., arc[-1], count + 1)
        q = np.column_stack([np.interp(s, arc, axis) for axis in p.T])
        # Trapezoid weights keep short fragments from dominating a score.
        w = np.full(len(q), arc[-1] / count)
        w[[0, -1]] *= .5
        yield q, w


def _join(runs):
    if not runs:
        raise ValueError("No positive-length trace in the observation domain")
    separator = np.array([[np.nan, np.nan]])
    return np.vstack([item for run in runs for item in (run, separator)][:-1])


def resample(line, step_px=1., *, visible=None):
    """Uniform arc samples including both ends per run, NaN pairs between runs.

    Each run uses ceil(length / step_px) equal intervals. For optimization
    sample observations once; resampling a moving curve can change count.
    """
    return _join([p for p, _ in _samples(line, step_px, visible)])


def bending(line, *, visible=None):
    """Signed turn / sqrt(local arc length) per visible interior knot.

    Squaring and summing approximates the arc integral of curvature squared.
    Reversals at pi are discontinuities; split deliberately sharp features.
    """
    a, b, _, begin = _edges(line, visible)
    v = b - a
    length = np.hypot(v[:, 0], v[:, 1])
    unit = v / length[:, None]
    x, y = unit[:-1], unit[1:]
    cross = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    angle = np.arctan2(cross, np.einsum("ij,ij->i", x, y))
    return (angle / np.sqrt(.5 * (length[1:] + length[:-1])))[~begin[1:]]


def _clip(line, roi, valid):
    """Clip actual edges to a box and optional union of known pixel cells."""
    if roi is None and valid is None:
        return line
    box = np.array([-np.inf, -np.inf, np.inf, np.inf])
    if roi is not None:
        box = np.array(roi, float)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] >= box[2:]):
            raise ValueError("roi must be (xmin, ymin, xmax, ymax) with positive area")
    if valid is not None:
        valid = np.asarray(valid)
        if valid.ndim != 2 or valid.dtype != bool or not valid.size:
            raise ValueError("valid must be a nonempty 2D boolean observation mask")
        size = np.array(valid.shape[::-1])
        box[:2] = np.maximum(box[:2], -.5)
        box[2:] = np.minimum(box[2:], size - .5)
        if np.any(box[:2] >= box[2:]):
            raise ValueError("The observation window misses the mask")
    a, b, _, begin = _edges(line, None)
    v = b - a
    flat = v == 0.
    outside = (flat & ((a < box[:2]) | (a > box[2:]))).any(axis=1)
    slab = (box.reshape(2, 1, 2) - a) / np.where(flat, 1., v)
    start = np.maximum(0., np.where(flat, -np.inf, slab.min(axis=0)).max(axis=1))
    stop = np.minimum(1., np.where(flat, np.inf, slab.max(axis=0)).min(axis=1))
    runs = []
    previous = -1
    for i in np.flatnonzero(~outside & (stop > start)):
        lo, hi = start[i], stop[i]
        spans = [(lo, hi)]
        if valid is not None:
            # Cut exactly at crossed cell boundaries, not at a chosen sampling rate.
            cuts = [[lo, hi]]
            for x, dx in zip(a[i], v[i]):
                if dx != 0.:
                    left, right = sorted((x + dx * lo, x + dx * hi))
                    grid = np.arange(np.ceil(left - .5), np.ceil(right - .5)) + .5
                    cuts.append(((grid - x) / dx).clip(lo, hi))
            t = np.unique(np.concatenate(cuts))
            middle = a[i] + (.5 * (t[1:] + t[:-1]))[:, None] * v[i]
            x, y = np.floor(middle + .5).astype(int).clip(0, size - 1).T
            keep = valid[y, x]
            switches = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            spans = t[switches].reshape(-1, 2)
        for u, w in spans:
            if begin[i] or previous != i - 1 or u > 0.:
                runs.append([(1. - u) * a[i] + u * b[i]])
            runs[-1].append((1. - w) * a[i] + w * b[i])
            previous = i if w == 1. else -1
    return _join(runs)


def _directed(source, target, step_px):
    p, mass = zip(*_samples(source, step_px))
    p, mass = np.vstack(p), np.concatenate(mass)
    hit = project(p, target)
    dist = hit.distance_px
    order = dist.argsort()
    cumulative = mass[order].cumsum()
    cutoff = np.searchsorted(cumulative, .95 * cumulative[-1])
    worst = int(dist.argmax())
    return dict(count=len(p), length_px=float(mass.sum()),
                mean_px=float(np.average(dist, weights=mass)),
                p95_px=float(dist[order[cutoff]]), peak_px=float(dist[worst]),
                worst_xy=p[worst].tolist(), nearest_xy=hit.point[worst].tolist())


def bidirectional(reference, prediction, *, step_px=1., roi=None, valid=None):
    """Arc-weighted local distances between two open traces, in pixels.

    Clip both traces before sampling and projection. roi is a continuous
    (xmin, ymin, xmax, ymax) box. valid[y, x] marks observed pixel cells.
    Empty evidence is an error. The larger directional P95 is reported.
    """
    a, b = (_clip(line, roi, valid) for line in (reference, prediction))
    forward = _directed(a, b, step_px)
    reverse = _directed(b, a, step_px)
    return dict(reference_to_prediction=forward, prediction_to_reference=reverse,
                p95_px=max(forward["p95_px"], reverse["p95_px"]),
                peak_px=max(forward["peak_px"], reverse["peak_px"]))
