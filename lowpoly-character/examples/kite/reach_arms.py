"""Kite's frontal open-arm key, driven by cloth anchors and hand directions.

The starting jacket, shoulder centres and bone lengths stay fixed. Only the
cloth binding may ride along the forearm. Never infer a longer arm from the
painted edge of a loose cuff. Coordinates here are outward X, v down, Z near.
"""
import numpy as np

from charbuild.motion import two_bone_ik
from arms import arms
from hands import hands, _rounded, _REST, _THUMB
from fold_arms import _blend, _drawing, _ease, _lengths, _spin, _swing, _unit


# Composition choices for this one key, not measured anatomy.
_FAN = (-13., -5., 0., 8., 15.)  # little to index, then thumb
_REACH = dict(depth=10., pole_back=.30, easy_elbow_deg=22., open_elbow_deg=12.,
              min_wrist_room=8., finger_depth=.08, palm_roll_deg=-24.,
              bell_follow=.55, gather=.60)


def _solve(rest, target, hand_dir):
    s, e0, c0 = rest[:3]
    upper, fore, palm = _lengths(rest)
    to_seam = np.linalg.norm(c0-e0)
    offset = np.r_[target-s[:2], _REACH['depth']]
    d = np.linalg.norm(offset)
    # Law of cosines with a desired elbow turn. Solve for the length of
    # forearm clothed in navy, NOT for the length of the forearm bone.
    turn = np.deg2rad(_REACH['easy_elbow_deg'])
    run = np.sqrt(d*d-(upper*np.sin(turn))**2)-upper*np.cos(turn)
    # Keep the binding proximal to the hidden 4.5-unit wrist stay and leave
    # 3.5 more units for the folded seam. Retain the projected miss, if any.
    run = np.clip(run, to_seam, fore-_REACH['min_wrist_room'])
    open_turn = np.deg2rad(_REACH['open_elbow_deg'])
    reach = np.sqrt(upper**2+run**2+2.*upper*run*np.cos(open_turn))
    c = s+offset*min(1., reach/d)
    # The lower edge of the upper arm hangs below the shoulder->seam chord.
    pole = _unit(np.array([-offset[1], offset[0], 0.]))
    pole[2] = -_REACH['pole_back']
    ik = two_bone_ik(s, c, s+upper*pole, (upper, run))
    if not ik['reachable'] or ik['singular']:
        raise ValueError('Reconsider the elbow plane or binding depth')
    e = ik['joint']
    axis = _unit(c-e)
    w = e+fore*axis
    aim = _unit(np.r_[_unit(hand_dir), _REACH['finger_depth']])
    return np.array([s, e, c, w, w+palm*aim])


def _open_glove(p, faces, rest, pose):
    """Rotate the five closed digit branches about their own root collars.

    Walk the original quad edges from each pole. Do not move the shared webs,
    add a second palm, or estimate finger length from a new drawing.
    """
    w0, tip0 = rest[3:]
    w, tip = pose[3:]
    long0, axis = _unit(tip0-w0), _unit(tip-w)
    adjacent = [set() for _ in p]
    for row in faces:
        for a, b in zip(row, (*row[1:], row[0])):
            adjacent[a].add(b)
            adjacent[b].add(a)
    # hands._glove constructs terminal fans sequentially, little -> thumb.
    poles = [i for i, linked in enumerate(adjacent) if len(linked) == 12]
    if len(poles) != len(_FAN):
        raise ValueError('Check the glove topology before using these channels')
    across = _unit(p[poles[3]]-p[poles[0]])
    palm_normal = _unit(np.cross(long0, across))
    opened = p.copy()
    for pole, track, alpha in zip(poles, (*_REST, _THUMB), _FAN):
        ring = {pole}
        branch = set(ring)
        rails = []
        for _ in _rounded(track):
            ring = set().union(*(adjacent[i] for i in ring))-branch
            if len(ring) != 12:
                raise ValueError('Unexpected shared web inside a digit')
            branch.update(ring)
            rails.append(sorted(ring))
        # Rotate the centreline rigidly. Ease the section tilt in over the
        # proximal third to protect the short web edges and shared saddle.
        ids = np.asarray(rails[::-1])
        centres = p[ids].mean(1)
        root = centres[0]
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
        turn = np.deg2rad(alpha)
        full = _spin(palm_normal, turn)
        partial = _spin(palm_normal, turn*_ease(arc, 0., arc[-1]/3.))
        raised = root+(centres-root)@full.T
        opened[ids] = raised[:, None]+(p[ids]-centres[:, None])@partial.transpose(0, 2, 1)
        opened[pole] = root+full@(p[pole]-root)

    # Set the radial edge toward the upper half of the picture, then roll
    # the palm off face-on. A common rigid carrier preserves the wrist cap.
    radial = _unit(np.array([axis[1], -axis[0], 0.]))
    radial = _spin(axis, np.deg2rad(_REACH['palm_roll_deg']))@radial
    source = np.stack([long0, np.cross(palm_normal, long0), palm_normal])
    target = np.stack([axis, radial, np.cross(axis, radial)])
    hand = target.T@source
    return w+(opened-w0)@hand.T, hand


def _spine(start, elbow, seam, distance, elbow_run):
    """Round the tangent break, leaving the two endpoints unchanged."""
    u = _unit(elbow-start)
    d = _unit(seam-elbow)
    a = (distance-elbow_run)[:, None]
    span = .22*elbow_run
    ramp = np.clip(a+span, 0., 2.*span)**2/(4.*span)+np.maximum(0., a-span)
    return elbow+a*u+ramp*(d-u)


def _clothe(p, rest, pose, hand):
    s, e0, c0, w0, _ = rest
    _, e, c, w, tip = pose
    length = np.linalg.norm
    upper = _swing(e0-s, e-s)
    fore = _swing(c0-e0, c-e)
    bell = _swing(w-c, tip-w, _REACH['bell_follow'])@fore
    # The established cuff seam is a single shared row. The turned lining
    # comes back up the same grid; the last row alone is the wrist stay.
    rings = p[:-2].reshape(-1, 48, 3)
    h = rings[:, :, 1].mean(axis=1)
    k = int(np.argmin(abs(h-c0[1])))
    if abs(h[k]-c0[1]) > .1 or not k < h.argmax() < len(rings)-2:
        raise ValueError('Check the matching sleeve rails')
    out = np.empty_like(rings)
    a, b = length(e0-s), length(c0-e0)
    y = h[:k]
    dist = np.where(y < e0[1], a*(y-s[1])/(e0[1]-s[1]),
                    a+b*(y-e0[1])/(c0[1]-e0[1]))
    slip = length(c-e)-b
    # Re-space the dark cloth over the two links, not just the final ring.
    # Use the full upper swing at the shoulder cap so the raised side does
    # not fold back through a fixed, downward-facing cross section.
    travel = dist+slip*np.clip(dist/(a+b), 0., 1.)
    source = _spine(s, e0, c0, dist, a)
    target = _spine(s, e, c, travel, a)
    orient = _blend(upper, fore, _ease(travel, a-41., a+41.))
    distal = _blend(fore, bell, _ease(travel, a+38., a+b+slip))
    orient = distal@fore.T@orient
    out[:k] = target[:, None]+(rings[:k]-source[:, None])@orient.transpose(0, 2, 1)

    # Preserve radial relief and the shared fold. Gather some axial slack
    # in the white panel instead of applying the bone transform twice.
    depth = h[k:-1]-h[k]
    binding = length(w-c)
    travel = depth*(1.-_REACH['gather']*slip/depth.max())
    after = (c+np.minimum(travel, binding)[:, None]*_unit(w-c)
             +np.maximum(0., travel-binding)[:, None]*_unit(tip-w))
    before = c0+depth[:, None]*(w0-c0)/(w0[1]-c0[1])
    out[k:-1] = after[:, None]+(rings[k:-1]-before[:, None])@bell.T

    # Align the plane of the hidden stay with the hand, not its twist.
    # This prevents a spread palm from winding the inside-out return.
    seat = rings[-1].mean(0)
    normal = hand[:, 1]
    radial = _unit(np.cross(normal, bell[:, 2]))
    basis = np.stack([radial, normal, np.cross(radial, normal)])
    out[-1] = w+hand@(seat-w0)+(rings[-1]-seat)@basis
    caps = [out[0].mean(0), out[-1].mean(0)]
    return np.vstack([out.reshape(-1, 3), caps]), out[k].mean(0), slip


def reach_arms(figure, marks):
    """Frontal key only. Return unscaled Y-up meshes and x/v/z pose records."""
    if abs(marks['yaw_deg']) > 1.e-6:
        raise ValueError('Recalibrate this frontal reach for another camera')
    rest = np.array([figure['joint'][k] for k in
                     ('shoulder', 'elbow', 'seam', 'wrist', 'middle')], float)
    raw = {name: geometry for name, _, _, geometry in [*arms(figure), *hands(figure)]}
    meshes = {}
    record = dict(stations={}, fit={}, design='open reach', assumptions=dict(_REACH),
                  finger_fan_deg=list(_FAN), station_axes='x, v down, z forward in body grid divisions',
                  lengths='shoulder-elbow, elbow-wrist, wrist-longest chord',
                  limits='One static pose. Depth, pole, splay and cloth gather are inferred. '
                         'The seam may slide; unreachable residuals remain. No fingertip targets or dynamics.')
    for tag, sign in (('L', 1.), ('R', -1.)):
        sleeve, glove = 'Flight sleeve.'+tag, 'Glove.'+tag
        uv = np.asarray(marks['seam'][tag], float)
        direction = np.asarray(marks['hand_dir'][tag], float)
        target = uv*[sign, 1.]
        pose = _solve(rest, target, direction*[sign, 1.])
        points, hand = _open_glove(_drawing(raw[glove][0], sign), raw[glove][1], rest, pose)
        cloth, seam, slip = _clothe(_drawing(raw[sleeve][0], sign), rest, pose, hand)
        meshes[sleeve] = _drawing(cloth, sign)
        meshes[glove] = _drawing(points, sign)
        real = pose*[sign, 1., 1.]
        projected = seam[:2]*[sign, 1.]
        vectors = [_unit(real[b]-real[a]) for a, b in ((0, 1), (1, 3), (3, 4))]
        record['stations'][tag] = real.tolist()
        record['fit'][tag] = dict(
            neutral_lengths=_lengths(rest).tolist(),
            length_changes=(_lengths(pose)-_lengths(rest)).tolist(),
            elbow_and_wrist_turn_deg=[float(np.degrees(np.arccos(np.clip(a@b, -1., 1.))))
                                      for a, b in zip(vectors, vectors[1:])],
            seam_target=uv.tolist(), seam_uv=projected.tolist(),
            seam_error=float(np.linalg.norm(projected-uv)),
            shoulder_to_target=float(np.linalg.norm(target-rest[0,:2])),
            original_max_seam_reach=float(_lengths(rest)[0]+np.linalg.norm(rest[2]-rest[1])),
            hand_axis_control=direction.tolist(),
            binding_advance=float(slip), remaining_wrist_room=float(np.linalg.norm(pose[3]-pose[2])),
            projected_hand_axis=_unit(vectors[-1][:2]).tolist())
    return meshes, record
