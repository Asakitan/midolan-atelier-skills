"""World-space secondary motion for the ten skinned guides (Z up, 2 mm/unit).

Projection: Mueller, Chentanez & Kim, Fast Simulation of Inextensible Hair
and Fur, Sec. 3, https://matthias-research.github.io/pages/publications/FTLHairFur.pdf
Bend: a small-angle surrogate, not the full twisted DER material frame;
Bergou et al., Discrete Elastic Rods, https://www.cs.columbia.edu/cg/rods/
Air: Volino & Magnenat-Thalmann, eq. 6, https://doi.org/10.1145/1077534.1077544
The gains below tune clumps of this character, not individual human fibres.
"""
from math import ceil
import numpy as np


# The two sweeps are parented to HairUpper but attach at separate hinges.
# Short cheek locks have independent chest anchors, not the crown's parent.
_hair_parent = np.array([-1, 0, 1, 2, 1, 4, 1, 6, -1, -1])
_hair_layers = tuple(np.array(group) for group in ((0, 8, 9), (1,), (2, 4, 6), (3, 5, 7)))
_hair_hinges = np.array([[0., 54., 704.], [58., 77., 634.], [-58., 77., 634.],
                         [42., -19., 691.], [-42., -19., 691.]])


def _hair_unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _hair_frames(p):
    # Two moving orthonormal frames; common translation cancels even on a long run.
    x = _hair_unit(p[..., [4, 5], :] - p[..., [6, 7], :])
    up = p[..., [0, 2], :] - p[..., [1, 3], :]
    y = _hair_unit(np.cross(up, x))
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def _hair_material(edge):
    """Linearised energy in offsets from the pre-hung cut, per unit mass."""
    link = np.eye(10)
    ii = np.flatnonzero(_hair_parent >= 0)
    link[ii, _hair_parent[ii]] = -1.
    lengths = np.linalg.norm(edge, axis=1)
    # Hanging tension from the weight of the dependent nodes. The relaxed
    # cut already hangs under gravity; adding uniform sag again would drift.
    count = np.array([8., 7., 2., 1., 2., 1., 2., 1., 1., 1.])
    tension = count * (9.81/.002) * np.abs(edge[:, 2]) / lengths**2
    stiffness = (link.T * tension) @ link

    # Difference of successive tangent perturbations, scaled by link length.
    parent = _hair_parent[ii]
    bend = link[ii] - link[parent]*(lengths[ii]/lengths[parent])[:, None]
    stiffness += (bend.T * [54., 38., 32., 11., 24., 11., 24.]) @ bend
    # Dense pinned nape, flowing mid-length, long free ends. Unequal side
    # memory and dissipation give the two outer curls different ring-down.
    stiffness += np.diag([3400., 520., 96., 46., 490., 70., 490., 48., 3100., 3100.])
    damping = 2.*np.sqrt(np.diag(stiffness))*[.74, .67, .49, .37, .57, .44, .57, .38, .76, .76]
    return link, stiffness, damping[:, None]


def _hair_project(offset, edge, length):
    """Root-to-tip projection; preserve posed lengths, not a rigid rest pose."""
    for i, layer in enumerate(_hair_layers):
        parent = offset[..., _hair_parent[layer], :] if i else 0.
        segment = edge[..., layer, :] + offset[..., layer, :] - parent
        ratio = length[..., layer, :] / np.linalg.norm(segment, axis=-1, keepdims=True)
        offset[..., layer, :] += segment*(ratio-1.)


def _hair_limits(delta, frames):
    """Soft travel bounds in turning body axes; keep inward tips behind the skirt."""
    x = frames[..., :, 0].copy()
    x[..., 2] = 0.
    x = _hair_unit(x)
    y = np.cross([0., 0., 1.], x)
    side = (x*delta).sum(axis=-1)
    rear = (y*delta).sum(axis=-1)
    width = np.array([1.4, 5., 14., 27., 7., 22., 7., 22., 1.5, 1.5])
    depth = np.array([1.5, 6., 19., 44., 8., 36., 8., 36., 1.15, 1.15])
    forward = np.array([.45, .85, 1.9, 3., .60, 1.75, .60, 1.75, 1.15, 1.15])
    dx = width*np.tanh(side/width)
    # An inward-moving return curl needs more clearance than an outward one.
    clear = (np.hypot(dx, .65)-.65)*[.05, .15, .24, .30, .20, .27, .20, .27, 0., 0.]
    clear += dx*[0., 0., 0., 0., -.13, -.22, .13, .22, 0., 0.]
    limit = np.where(rear < clear, forward, depth)
    dy = clear + limit*np.tanh((rear-clear)/limit)
    delta += x*(dx-side)[..., None] + y*(dy-rear)[..., None]


def hair_simulate(rest, target, fps=30):
    """World offsets, not local channels or positions. Input includes root travel.

    Order: Nape, Upper, Middle, Tail, Sweep.L, Tip.L, Sweep.R, Tip.R,
    Temple.L, Temple.R. Parent compensation belongs to the bake, not here.
    """
    rest = np.asarray(rest, dtype=float)
    guide = np.asarray(target, dtype=float)
    if (rest.shape != (10, 3) or guide.ndim != 3 or guide.shape[1:] != rest.shape
            or len(guide) < 3 or fps <= 0):
        raise ValueError('Expected (10,3) hair rest and at least three driven frames')

    # The shoulder group and pelvic group may have different pitch and yaw.
    neutral = _hair_frames(rest)
    basis = np.eye(3) + (_hair_frames(guide)-neutral) @ neutral.transpose(0, 2, 1)
    rot = basis[:, [0, 0, 1, 1, 0, 1, 0, 1, 0, 0]]
    anchors = [0, 4, 6, 8, 9]
    cut = rest - rest[_hair_parent]
    cut[anchors] = rest[anchors] - _hair_hinges
    edge = guide - guide[:, _hair_parent]
    edge[:, anchors] = (rot[:, anchors] @ cut[anchors, :, None])[..., 0]
    link, stiffness, damping = _hair_material(cut)

    # Relative equation x'' = -guide'' + g - Rg - Kx - Cv + F_air.
    # Suppress sampled acceleration spikes without changing the FK guide.
    q = np.pad(guide, ((3, 3), (0, 0), (0, 0)), mode='edge')
    for _ in range(2):
        q = (q[:-2] + 2.*q[1:-1] + q[2:])*.25
    velocity = (q[2:] - q[:-2])*(fps*.5)
    accel = np.diff(q, n=2, axis=0)*fps**2
    gravity = np.array([0., 0., -9.81/.002])
    load = gravity - rot @ gravity - accel
    drag = 2.25*np.array([.28, .51, .78, 1., .85, 1., .85, 1., .3, .3])[:, None]
    n = ceil(180./fps)
    h = 1./(fps*n)
    out = np.zeros_like(guide)
    x, v = np.zeros_like(rest), np.zeros_like(rest)
    for f in range(len(guide)-1):
        normal = rot[f, :8, :, 1]
        turn = rot[f+1, :8, :, 1]-normal
        for sub in range(n):
            t = (sub+.5)/n
            d = (1.-t)*edge[f] + t*edge[f+1]
            tangent = _hair_unit(d + link @ x)
            wind = -((1.-t)*velocity[f] + t*velocity[f+1] + v)
            transverse = wind - tangent*(tangent*wind).sum(axis=1, keepdims=True)
            force = (1.-t)*load[f] + t*load[f+1] + drag*transverse

            # Compress against the underlying locks on braking. This is a
            # moving support plane for the back only, not mesh collision.
            back = normal + t*turn
            depth = np.maximum(0., -(back*x[:8]).sum(axis=1, keepdims=True))
            rate = (back*v[:8] + fps*turn*x[:8]).sum(axis=1, keepdims=True)
            force[:8] += back*(800.*depth - 23.*np.minimum(rate, 0.))*depth/(depth+1.)
            v += h*(force - stiffness @ x - damping*v)
            next_x = x + h*v
            u = (sub+1)/n
            end = (1.-u)*edge[f] + u*edge[f+1]
            _hair_project(next_x, end, np.linalg.norm(end, axis=-1, keepdims=True))
            v = (next_x-x)/h
            x = next_x
        out[f+1] = x

    _hair_limits(out, rot)
    # One frame of exposure softens a fast contact; project again after
    # filtering so that no link shortens when its direction changes.
    out[1:-1] = (out[:-2] + 2.*out[1:-1] + out[2:])*.25
    # Compact C2 joins leave the physical overshoot alive after the last step.
    frames = np.arange(len(guide))
    w = np.minimum(1., np.minimum(frames/(.20*fps), frames[::-1]/(.36*fps)))
    out *= (w**3*(10.-15.*w+6.*w*w))[:, None, None]
    _hair_project(out, edge, np.linalg.norm(edge, axis=-1, keepdims=True))
    out[[0, -1]] = 0.
    return out


simulate = hair_simulate
