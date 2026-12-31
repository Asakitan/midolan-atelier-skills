"""Close the two modelled eye sockets and their silver lashes, in place.

Directions in the fitting code are right/down/front in the eye master's
coordinates. Only local translation channels are needed in the animation.
"""
import bpy
import numpy as np
from mathutils import Vector

import orbits
from lowpoly import SCALE
from master import M, OPEN_IN, OPEN_OUT, TIP_X, ease, eyes, lids, orbital, ribbon
from proportions import STANDING


_SIDES = ((1, '.L'), (-1, '.R'))
_LABELS = ('LidUpper', 'LidLower', 'LidInner', 'LidOuter')
_ANCHORS = ((91, 50, 164), (87, 111, 148), (47, 60, 174), (148, 71, 109))
# A tetrahedron around the origin. The near and far terms allow the lid to
# wrap over the globe, instead of sliding straight down in screen space.
_MOVES = np.array([[-19., 110., -32.], [11., -62., -7.],
                   [-36., 0., 38.], [36., 0., 38.]])
_FACTORS = np.linalg.inv(np.vstack((_MOVES.T, np.ones(4))))


def build(rig, plan):
    bones = rig.data.edit_bones
    for side, suffix in _SIDES:
        for name, anchor in zip(_LABELS, _ANCHORS):
            bone = bones.new(name + suffix)
            bone.parent = bones['Head']
            origin = STANDING.sheet(np.array(anchor) * (side, 1, 1))
            if 'pattern' in plan:
                if plan.get('atelier_edition')==16:
                    from hymme16 import portrait
                else:
                    from ruler14 import portrait
                origin = portrait(origin)
            bone.head = Vector(origin) * SCALE
            # +Y with zero roll makes rest axes agree with armature axes.
            bone.tail = bone.head + Vector((0., .006, 0.))
            bone.roll = 0.


def _meet(t):
    """One meeting curve, in the original meridian chart, with pinned ends."""
    corners = lids(np.array([0., 1.]))[1]
    arch = 4. * t * (1. - t)
    curve = 30. * arch * (1. + .31 * (1. - arch))
    return corners[0] * (1. - t) + corners[1] * t + curve, arch


def _clear_globe(p, move, extra):
    """Keep the whole straight keyframe chord outside the spherical globe.

    For the chord's closest point, the tangent from one endpoint sweeps
    acos(guard/r) at the eye centre. The other endpoint must clear the
    remaining angle. Leave room for the triangles between neighbouring rays.
    """
    a = p - M.centre(1)
    b = a + move
    r, s = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    guard = np.minimum(r, M.eye_radius + 1.55 + extra)
    angle = np.arccos(np.clip(np.sum(a*b, axis=1)/(r*s), -1., 1.))
    need = np.maximum(0., angle - np.arccos(guard/r))
    return move + b * np.maximum(0., guard / (np.cos(need)*s) - 1.)[:, None]


def _support(motion, pos, side, start, n, t):
    from master import FRECKLES
    # The temple travels 19.2 units; let the outside brace follow.
    gate = ease(t, .87, 1.)
    motion[0] += gate[:, None] * [.75, 1.45, -1.85]
    motion[2, :, 1] += .86 * gate
    # Local corrections to keep the two painted marks round, off the seam.
    skin = pos[start+n:start+3*n, :2].reshape(2, n, 2) * [side, 1.]
    fields = (((.20,-.30),(-.36,.35)), ((.12,-.18),(-.22,.04)))
    for mark, field, lift in zip(M.band().project(FRECKLES), fields, (1., .18)):
        r = skin - mark[:2]
        falloff = np.exp(-np.sum(r*r, axis=-1, keepdims=True)/49.)
        motion[1:3, :, :2] += (r @ field + [0., lift]) * falloff


def _skin(pos, side, *, taper=False):
    # orbits.socket sews four skin rings, five return rings, thirteen deeper
    # cup rings and a pole per eye. Upper and lower sample counts differ.
    span = orbits.W1 - orbits.W0
    n = 2 * (orbits.T1 - orbits.T0 + span)
    top = 2 * (orbits.MIDDLE - orbits.T0) + span
    start = len(pos) - (22 * n + 1) * (1 if side > 0 else 2)
    phase = np.r_[np.arange(top) / top, np.arange(n-top, 0, -1) / (n-top)]
    t = .5 - .5 * np.cos(np.pi * phase)
    upper = np.arange(n) < top
    edge = pos[start+3*n:start+4*n] * (side, 1., 1.)
    a, b, _ = eyes(M.band(), 1, t)
    if not np.allclose(edge, np.where(upper[:, None], a, b), atol=.001):
        raise ValueError('Unexpected eyelid loops; check orbits.socket before binding')
    if taper:
        from ink_eyes16 import meet
        down, arch = meet(t)
    else:
        down, arch = _meet(t)
    q = orbital(M.band(), np.column_stack((OPEN_IN + (OPEN_OUT - OPEN_IN)*t, down)))
    # Leave a small depth lead where the two moving lips meet.
    lap = ease(arch, .22, .56) if taper else 1.
    q[:, 1] += np.where(upper, .65, -.55) * arch * (.20 + .80*lap)
    q[:, 2] += (4.4 + np.where(upper, .4, -.4)*(.06 + .94*lap)) * arch
    # The painted freckles and the peach waterline occupy the last three
    # skin loops. Move these together so that the dots do not become stripes.
    spread = np.array([[.04, .54, .945, 1., .968, .76, .44, .18],
                       [.19, .974, .995, 1., .96, .71, .40, .16]])
    gain = spread[(~upper).astype(int)].T
    if taper:
        # Draw the top brace down too. Blend the four inner returns at each
        # descending corner without altering the neutral aperture.
        gain[0] += .30 * upper * ease(arch, .04, .52)
        gain[4:] += (spread.mean(axis=0)[4:, None] - gain[4:]) * ease(arch, .30, .03)
    else:
        # Earlier editions used fixed corners with slack at the nose.
        nasal = np.exp(-t / .036) * upper
        gain[1] -= .41 * nasal
        gain[2] -= .47 * nasal + .16 * np.exp((t-1.) / .032) * upper
    motion = gain[..., None] * (q-edge)
    if taper:
        _support(motion, pos, side, start, n, t)
    ids = start + np.arange(n * len(spread[0]))
    # The long upper skin spans must arch over the shorter inner cup strips.
    extra = np.outer([0., 4.1, 2.4, 0., 0., 0., 0., 0.], upper)
    return ids, _clear_globe(pos[ids] * (side, 1., 1.), motion.reshape(-1, 3), extra.ravel())


def _lashes(pos, side, *, socket=None):
    ids = np.flatnonzero(pos[:, 0] * side > 0)
    p = pos[ids] * (side, 1., 1.)
    if socket is not None:
        from ink_eyes16 import chart, blink_ribbon
        from lid_hymme16 import _contact
        x,v,_ = chart('Lashes')[ids].T
        q = orbital(M.band(),np.column_stack(blink_ribbon(x,v)))
        # Positive-X closed surface for either eye. Seat all three returns;
        # just the outer lower rail needs extra room mid-blink.
        lens = np.array([1.85,2.61,2.92,2.53,1.53,-.38,-.66,-.38])
        lip = np.array([1.,.81,.46,.22,.16,0.,0.,0.])
        clearance = 2.65*np.exp(-((x[::8,None]-147.25)/1.64)**2)
        q[:,2] = _contact(q,*socket)+(lens+clearance*lip).ravel()
        return ids,q-p
    # Invert orbital once; the raised crest and the return have the same
    # parent meridian. Retain their actual front-to-back relief.
    x = p[:, 0] * M.band().section / np.sqrt(M.radius**2 - p[:, 1]**2)
    v = p[:, 1] - M.eye_y
    band = M.band()
    relief = p[:, 2] - orbital(band, np.column_stack((x, v)))[:, 2]
    t = np.clip((x-OPEN_IN)/(OPEN_OUT-OPEN_IN), 0., 1.)
    down, arch = _meet(t)
    lower = ribbon(np.clip(x, 45., TIP_X))[0]
    height = down + 1.3 + (.90 - .27 * arch) * (v-lower)
    q = orbital(band, np.column_stack((x, height)))
    # Seat the black return in the moving lid, leaving the painted face out.
    q[:, 2] += relief + .74 + 4.8 * arch + 3.2 * np.minimum(relief, 0.)
    return ids, q-p


def _bind(obj, ids, delta, suffix):
    # Represent the exact shift with barycentric coordinates. Subtract the
    # largest redundant mixture that produces zero translation, reserving the
    # balance for Head. At most three lid controls and Head influence a point.
    w = delta @ _FACTORS[:, :3].T
    origin = _FACTORS[:, 3]
    w -= origin * np.min(w / origin, axis=1, keepdims=True)
    rest = 1. - w.sum(axis=1)
    if rest.min() < -1.e-6:
        raise ValueError(f'{obj.name}: lid shift outside rig span ({rest.min():.3f})')
    groups = obj.vertex_groups
    for j, name in enumerate((*_LABELS, 'Head')):
        key = name + suffix if j < 4 else 'Head'
        group = groups.get(key) or groups.new(name=key)
        for index, weight in zip(ids, w[:, j] if j < 4 else rest):
            if weight > 1.e-7 or key == 'Head':
                group.add([int(index)], float(max(weight, 0.)), 'REPLACE')


def weights(rig, plan):
    ink = plan.get('atelier_edition')==16
    socket = None
    for name in ('Head', 'Lashes'):
        obj = bpy.data.objects[name]
        points = np.array([v.co[:] for v in obj.data.vertices]) / SCALE
        if 'pattern' in plan:
            if plan.get('atelier_edition')==16:
                from hymme16 import inverse
            else:
                from ruler14 import inverse
            points = inverse(points)
        pos = STANDING.local(points)
        for side, suffix in _SIDES:
            if name == 'Head':
                ids, motion = _skin(pos, side, taper=ink)
                if ink and side > 0:
                    shut = pos.copy()
                    shut[ids] += motion
                    obj.data.calc_loop_triangles()
                    socket = shut, np.array([tri.vertices[:] for tri in obj.data.loop_triangles])
            else:
                ids, motion = _lashes(pos, side, socket=socket)
            _bind(obj, ids, motion, suffix)


def pose_eye(rig, side, blink):
    """Pose just one eyelid pair. Anatomical L is +X in the standing model."""
    if side in ('L', 1):
        sign, suffix = _SIDES[0]
    elif side in ('R', -1):
        sign, suffix = _SIDES[1]
    else:
        raise ValueError('Expected L or R')
    amount = min(1., max(0., blink)) * STANDING.k * SCALE * rig.get("portrait_scale", 1.)
    for name, (x, y, z) in zip(_LABELS, _MOVES):
        bone = rig.pose.bones[name + suffix]
        bone.rotation_mode = 'QUATERNION'
        bone.location = (sign * x * amount, -z * amount, -y * amount)


def pose(rig, blink):
    """Synchronous blink for a directly posed character."""
    pose_eye(rig, 'L', blink)
    pose_eye(rig, 'R', blink)


def perform(rig, name, f, blink):
    """At 30 fps, let the V read with both eyes open before the same-side wink."""
    wink = ease(f, 62., 65.) * ease(f, 71., 66.) if name == 'Peace' else 0.
    pose_eye(rig, 'L', max(blink, wink))
    pose_eye(rig, 'R', blink)
