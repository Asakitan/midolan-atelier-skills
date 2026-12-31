"""Separate sparse camera hints from scored polyline samples, in chart units.

Complete visible arcs are used to pick click indices by arc length, not as
residual targets. Adjacent clicks are correlated. Exclude neighborhoods in
the image plane, even when two different arcs meet at the same point.
"""
from copy import deepcopy

import numpy as np


def stations(xy, fractions):
    """Indices of actual clicks nearest to predeclared visible arc fractions."""
    p = np.asarray(xy, float)
    q = np.asarray(fractions, float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all() or
            q.ndim != 1 or not len(q) or not np.isfinite(q).all() or
            q.min() < 0. or q.max() > 1. or np.any(np.diff(q) <= 0.)):
        raise ValueError('Expected a connected measured arc and increasing fractions in [0,1]')
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    indices = [int(np.argmin(abs(d - s*d[-1]))) for s in q]
    if d[-1] == 0. or len(set(indices)) != len(indices):
        raise ValueError('Insufficient arc separation; do not invent a new click')
    return indices


def select(view, *, mark_names, arc_fractions):
    """Copy only selected measurements. No full-curve, color, or pose metadata."""
    keep = set(mark_names)
    marks = {k: deepcopy(m) for k, m in view['marks'].items() if k in keep}
    if set(marks) != keep or any(m is None for m in marks.values()):
        raise ValueError('Camera control absent: specify only actual readings')
    arcs, indices = {}, {}
    for k, fractions in arc_fractions.items():
        a = view['traces'][k]
        if a['kind'] != 'skin':
            raise ValueError('Use directly visible contours only')
        ix = stations(a['xy'], fractions)
        indices[k] = ix
        arcs[k] = dict(kind='skin', sigma=a['sigma'], effective=float(len(ix)),
                       xy=[deepcopy(a['xy'][j]) for j in ix])
    return dict(marks=marks, traces=arcs), indices


def distinct_samples(view, indices, *, shared_marks, gap):
    """Keep measured points farther than gap from all supplied trace controls.

    Returns index lists, not connected arcs. Never bridge masked intervals
    to compute band IoU. A list may be empty and is NOT a zero residual.
    """
    if not np.isfinite(gap) or gap < 0.:
        raise ValueError('Use nonnegative exclusion distance in chart units')
    anchors = [view['marks'][k][0] for k in shared_marks]
    for key, ix in indices.items():
        arc = view['traces'][key]['xy']
        if any(not isinstance(j, int) or j < 0 or j >= len(arc) for j in ix):
            raise ValueError('Invalid trace index')
        anchors.extend(arc[j] for j in ix)
    a = np.asarray(anchors, float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError('Specify measured image-plane control points')
    kept = {}
    for key, seg in view['traces'].items():
        if seg['kind'] != 'skin':
            continue
        points = np.asarray(seg['xy'], float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Use finite contour samples')
        distance = np.linalg.norm(points[:, None, :] - a, axis=2).min(axis=1)
        kept[key] = np.flatnonzero(distance > gap).tolist()
    return kept


def projected_span(a, b, start, end, *, max_scale, extra=(0., 0.)):
    """Necessary orthographic compatibility of two *fixed* correspondences.

    a,b are 3D points in the same rigid frame. start,end are measured triples
    (image XY, nonnegative reading radius, label). max_scale is in observation
    units per model unit. extra contains extra proxy *radii*, not fitted error
    tolerances. If the bound is positive, at least one endpoint must miss
    by that much even after allowing for the supplied uncertainty. A zero
    bound does NOT say the points fit. Not applicable to perspective cameras.
    """
    points=np.asarray([a,b],float)
    xy=np.asarray([start[0],end[0]],float)
    click=np.asarray([start[1],end[1]],float)
    proxy=np.asarray(extra,float)
    if (points.shape!=(2,3) or xy.shape!=(2,2) or click.shape!=(2,) or proxy.shape!=(2,) or
            not np.isfinite(np.r_[points.ravel(),xy.ravel(),click,proxy,max_scale]).all() or
            max_scale<=0 or min(click.min(),proxy.min())<0.):
        raise ValueError('Specify a positive scale ceiling, finite points and nonnegative radii')
    length=float(np.linalg.norm(points[1]-points[0]))
    span=float(np.linalg.norm(xy[1]-xy[0]))
    uncertainty=float(np.sum(click+proxy))
    excess=span-uncertainty-max_scale*length
    return dict(model_length=length,measured_span=span,uncertainty=uncertainty,
                max_span=max_scale*length,excess=float(excess),
                endpoint_lower_bound=.5*max(0.,float(excess)))
