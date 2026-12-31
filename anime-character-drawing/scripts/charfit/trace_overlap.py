"""Local stroke overlap for one measured arc against one longer silhouette.

Use this when the two unoccluded cuts are not both known. For a known
common observation mask, use traces.bidirectional instead. Do not join
separate visible fragments or compare a one-sided skin bound as an arc.
"""
import numpy as np

from .traces import _directed, bidirectional, project, resample


def _line(values):
    p = np.asarray(values, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Supply one finite (N, 2) trace per visible run, in pixels")
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0., axis=1)]]
    if len(p) < 2:
        raise ValueError("A trace must have positive length")
    # Accept the small sine error at a repeated 2*pi knot; do not infer a
    # closing edge from two distinct endpoints that happen to be near.
    tol = 32 * np.finfo(float).eps * np.ptp(p, axis=0).max()
    if np.linalg.norm(p[0] - p[-1]) <= tol:
        p[-1] = p[0]
    return p


def _support(seen, model, step):
    """Keep the shortest connected model interval covering all projections."""
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(model, axis=0), axis=1))]
    length = s[-1]
    closed = np.array_equal(model[0], model[-1])
    # Include the original corners even if the sample step skips a cusp.
    probes = np.vstack((seen, resample(seen, step)))
    h = project(probes, model)
    q = s[h.segment] + h.t * np.diff(s)[h.segment]
    lo, hi = q.min(), q.max()
    if closed and np.array_equal(seen[0], seen[-1]):
        lo, hi = 0., length
    elif closed:
        q = np.sort(q % length)
        # Discard the largest unsupported circular gap, not necessarily the
        # arc across the array seam. Continue arclength past one turn if needed.
        gap = np.argmax(np.diff(np.r_[q, q[0] + length]))
        if gap == len(q) - 1:
            lo, hi = q[0], q[-1]
        else:
            lo, hi = q[gap + 1], q[gap] + length
            s = np.r_[s, s[1:] + length]
            model = np.vstack((model, model[1:]))
    span = dict(model_closed=bool(closed), model_length_px=float(length),
                model_interval_px=[float(lo), float(hi)])
    if hi - lo <= 32 * np.finfo(float).eps * length:
        return None, span
    knots = np.r_[lo, s[(s > lo) & (s < hi)], hi]
    return _line(np.column_stack([np.interp(knots, s, x) for x in model.T])), span


def _band(line, origin, radius, step):
    """Sparse grid of round joins and flat ends, with no closing chord."""
    # Along the trace each centreline point is <= radius from a probe, so
    # a square of half-width 2*radius around each probe covers the whole band.
    probe = resample(line, 2. * radius)
    cells = np.floor((probe - origin) / step).astype(np.int64)
    k = int(np.ceil(2. * radius / step))
    shifts = np.mgrid[-k:k + 1, -k:k + 1].reshape(2, -1).T
    cells = np.unique((cells[:, None] + shifts).reshape(-1, 2), axis=0)
    hit = project(origin + step * (cells + .5), line)
    inside = hit.distance_px <= radius
    if not np.array_equal(line[0], line[-1]):
        inside &= ~(hit.endpoint & ((hit.raw_t < 0.) | (hit.raw_t > 1.)))
    return cells[inside]


def trace_overlap(observed, predicted, *, radius, step):
    """Compare an exposed stroke to its corresponding, possibly longer curve.

    Inputs are single clean (N, 2) polylines, radius is a half-width, and
    step is the common grid and centreline sample spacing, all in pixels.
    Repeat the first model knot to indicate closure. The interval runs from
    the first to the last nearest projection in model arc length, excluding
    the largest unsampled gap on a loop; an end beyond model_length_px
    denotes a wrap. Supply an unambiguous branch at self-intersections.
    No distance gate or realignment:
    all of the observation and all intervening model deviations count.

    IoU is sampled, not an analytic area. P95 values are arc-weighted centreline
    distances. Inspect valid before aggregating: a projection onto one model
    point has no reverse arc, and an empty raster needs finer sampling.
    """
    if (not np.isscalar(radius) or not np.isscalar(step)
            or not np.isfinite([radius, step]).all() or min(radius, step) <= 0.):
        raise ValueError("Positive finite radius and step in pixels are required")
    seen, model = _line(observed), _line(predicted)
    arc, span = _support(seen, model, step)
    result = dict(**span, radius_px=float(radius), step_px=float(step),
                  seen_length_px=float(np.linalg.norm(np.diff(seen, axis=0), axis=1).sum()))
    if arc is None:
        measured = _directed(seen, model, step)
        return dict(**result, valid=False, reason="collapsed_model_interval", iou=0.,
                    seen_to_model_p95=measured["p95_px"], model_to_seen_p95=None)
    stats = bidirectional(seen, arc, step_px=step)
    result.update(seen_to_model_p95=stats["reference_to_prediction"]["p95_px"],
                  model_to_seen_p95=stats["prediction_to_reference"]["p95_px"])
    # Anchor to the observation only. Never tighten the domain around the
    # intersection: a displaced prediction still contributes its full band.
    origin = seen.min(axis=0)
    a, b = (_band(line, origin, radius, step) for line in (seen, arc))
    if not len(a) or not len(b):
        return dict(**result, valid=False, reason="unresolved_band", iou=None)
    union = len(np.unique(np.vstack((a, b)), axis=0))
    common = len(a) + len(b) - union
    return dict(**result, valid=True, iou=common / union,
                intersection_px2=float(common * step**2), union_px2=float(union * step**2))
