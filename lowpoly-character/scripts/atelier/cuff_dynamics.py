"""Driven mass-spring cuff, +Z up, 2 mm per unit. No Blender or playback state.

One sleeve at a time. The 8 samples of rings 0 / 5 / 9 follow the mesh's
sewing order, including on the mirrored arm. The returned free row also
carries the folded lip (mesh rings 10 and 11); there is no second free flap.
"""
from math import ceil
import numpy as np


def _fabric(rest):
    """Stretch along warp/weft; crossed softer bias springs resist shear."""
    ids = np.arange(24).reshape(3, 8)
    edges, stiffness = [], []
    for a, b, k in ((ids[:-1], ids[1:], 22000.),
                    (ids[1:], np.roll(ids[1:], 1, 1), 11500.),
                    (ids[:-1], np.roll(ids[1:], 1, 1), 1600.),
                    (ids[:-1], np.roll(ids[1:], -1, 1), 1600.)):
        edges.extend(zip(a.ravel(), b.ravel()))
        stiffness.extend([k] * a.size)
    i, j = np.array(edges).T
    incidence = np.eye(24)[i] - np.eye(24)[j]
    length = np.linalg.norm(incidence @ rest, axis=1, keepdims=True)

    # Bending is change from the cut, not flattening the existing scallops.
    # Interpolate by fibre length so a tilted seam stays unstressed at rest.
    eye = np.eye(24).reshape(3, 8, 24)
    u = length[:8] / (length[:8] + length[8:16])
    along = eye[1] - (1.-u)*eye[0] - u*eye[2]
    across = eye[1:] - .5*(np.roll(eye[1:], 1, 1) + np.roll(eye[1:], -1, 1))
    across = across.reshape(16, 24)
    bend = 3600.*(along.T @ along) + 1400.*(across.T @ across)
    # Weak memory of the bell cut; only its sewn ring is kinematic.
    bend += np.diag(np.repeat([0., 1800., 750.], 8))
    return incidence, length, np.array(stiffness)[:, None], bend


def _load(rest, guide, fps):
    """Forcing in world axes relative to a pre-draped, moving rest shape."""
    gravity = np.array([0., 0., -9.81/.002])
    # Neutral already includes the sag. Its balancing tension rotates with
    # the sleeve, whereas gravity stays vertical when the hand turns upward.
    covariance = (guide-guide.mean(axis=1, keepdims=True)).transpose(0, 2, 1) @ rest
    u, _, vt = np.linalg.svd(covariance)
    load = gravity - (u @ vt) @ gravity
    inertia = np.diff(guide, n=2, axis=0) * fps**2
    # The sampled wrist changes acceleration sharply at the first wave.
    # Filter that forcing, not the vertices, preserving seams and edge strain.
    inertia = np.pad(inertia, ((3, 3), (0, 0), (0, 0)), mode='edge')
    inertia = (inertia[:-4] + 4.*inertia[1:-3] + 6.*inertia[2:-2] +
               4.*inertia[3:-1] + inertia[4:]) / 16.
    return load[:, None, :] - inertia


def simulate(rest, target, fps=30):
    """Return world-space increments, not positions; (frames, 3, 8, 3)."""
    patch = np.asarray(rest, dtype=float)
    driven = np.asarray(target, dtype=float)
    if (patch.shape != (3, 8, 3) or driven.ndim != 4 or
            driven.shape[1:] != patch.shape or len(driven) < 3 or fps <= 0):
        raise ValueError('Expected one (3,8,3) cuff and at least three driven frames')
    pattern = patch.reshape(24, 3)
    guide = driven.reshape(len(driven), 24, 3)
    edge, length, stiffness, bend = _fabric(pattern)
    load = _load(pattern, guide, fps)
    substeps = ceil(300./fps)
    dt = 1./(fps*substeps)
    delta = np.zeros_like(guide)
    x, v = np.zeros_like(pattern), np.zeros_like(pattern)
    guided_edges = edge @ guide
    for f in range(len(driven)-1):
        for s in range(substeps):
            t = (s+.5)/substeps
            ext = (1.-t)*load[f] + t*load[f+1]
            d = (1.-t)*guided_edges[f] + t*guided_edges[f+1] + edge @ x
            n = np.linalg.norm(d, axis=1, keepdims=True)
            tangent = d/n
            rate = ((edge @ v)*tangent).sum(axis=1, keepdims=True)
            # A ribbon under axial compression buckles; the same strip
            # resists extension. Shortening is in the cage chord, not a
            # change in thread length. Keep traction continuous at zero.
            chord = n-length
            recovery = np.maximum(chord,0.)+.088*np.minimum(chord,0.)
            tension = (stiffness*recovery + 6.*rate) * tangent
            a = ext - 26.*v - bend @ x - edge.T @ tension
            # Symplectic Euler. Infinite mass on the shared black/white stitch.
            v[8:] += dt*a[8:]
            x[8:] += dt*v[8:]
        delta[f+1] = x

    # Pin the authored neutral joins, not the whole motion window.
    frames = np.arange(len(driven))
    t = np.minimum(np.minimum(frames, frames[::-1])/(fps*.26), 1.)
    delta *= (t**3*(10.-15.*t+6.*t*t))[:, None, None]
    return delta.reshape(driven.shape)
