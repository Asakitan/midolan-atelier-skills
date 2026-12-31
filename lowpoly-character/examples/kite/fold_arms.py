"""Two specific held poses of Kite. Preserve the neutral cages and their ordering."""
import numpy as np

from charbuild.motion import two_bone_ik
from arms import arms
from hands import hands


# Axial depth of the binding, outward elbow pole bias, direction of the
# wrist-to-longest-tip ray, and pronation (degrees). These are independent
# pose design choices, not measurements of hidden joints.
_DESIGN = {
    'hang': {'L': (99., 2.15, (-.10, 1., .11), -21.),
             'R': (103., 1.43, (-.12, 1., .09), -19.)},
    'cross': {'L': (138., .96, (-.68, .75, .17), -16.),
              'R': (102., .73, (-.60, .77, .16), -12.)},
}


def _unit(v):
    return v/np.linalg.norm(v)


def _spin(axis, radians):
    x, y, z = _unit(axis)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    a = np.asarray(radians)[..., None, None]
    return np.eye(3)+np.sin(a)*skew+(1.-np.cos(a))*(skew@skew)


def _swing(u, v, fraction=1.):
    n = np.cross(u, v)
    return _spin(n, fraction*np.arctan2(np.linalg.norm(n), u@v))


def _blend(a, b, t):
    """Fraction of the short rotation between two of the cut's local frames."""
    r = b@a.T
    skew = (r-r.T)*.5
    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    angle = np.arctan2(np.linalg.norm(axis), (np.trace(r)-1.)*.5)
    return _spin(axis, t*angle)@a


def _ease(x, start, stop):
    t = np.clip((x-start)/(stop-start), 0., 1.)
    return t*t*(3.-2.*t)


def _chain(joint, mark, yaw, sign, design, drape):
    """Solve on a single canonical half in (outward X, down V, forward Z)."""
    s, e0, c0, w0, tip0 = joint
    z, outward, fingers, twist = design
    u, v = mark
    target = np.array([sign*(u-np.sin(yaw)*(z-11.))/np.cos(yaw), v, z])
    lengths = [np.linalg.norm(e0-s), np.linalg.norm(c0-e0)]
    ik = two_bone_ik(s, target, s+100.*np.array([outward, 0., -1.]), lengths)
    if not ik['reachable'] or ik['singular']:
        raise ValueError('This binding depth cannot reach the observed seam; re-pose the study')
    e, c = ik['joint'], ik['tip']
    upper = _swing(e0-s, e-s)
    fore = _swing(c0-e0, c-e)
    # Rotate the off-axis binding with the forearm. Extrapolating on the
    # elbow->binding ray alone would silently change wrist position.
    w = e+fore@(w0-e0)
    axis = _unit(np.asarray(fingers))
    tip = w+np.linalg.norm(tip0-w0)*axis
    hand = _spin(axis, np.deg2rad(twist))@_swing(tip0-w0, axis)
    bell = _swing(w-c, axis, drape)@fore
    return np.array([s, e, c, w, tip]), upper, fore, hand, bell


def _sleeve(p, neutral, posed, upper, fore, hand, bell):
    """Transport actual rows, including the inward facing and the wrist stay."""
    s, e0, c0, w0, tip0 = neutral
    _, e, c, w, tip = posed
    # arms.py writes 48-column rails and two pole vertices. The same cloth
    # joins both colours; never detach and re-cap the wrist at a bend.
    rings = p[:-2].reshape(-1, 48, 3)
    h = rings[:, :, 1].mean(1)
    seam = int(np.argmin(abs(h-c0[1])))
    rolled = int(h.argmax())
    if abs(h[seam]-c0[1]) > .1 or not seam < rolled < len(h)-2:
        raise ValueError('Check the matching sleeve cut and its folded return')
    y = h[:seam]
    # Integrate a linear sweep of the tangent around the elbow. Rotating
    # each latitude about the elbow itself would kink the two long edges.
    u = (y-e0[1])[:, None]
    reach = 27.
    ramp = np.clip(u+reach, 0., 2.*reach)**2/(4.*reach) + np.maximum(u-reach, 0.)

    def guide(a, b, d):
        up = (b-a)/(e0[1]-s[1])
        down = (d-b)/(c0[1]-e0[1])
        return b+u*up+ramp*(down-up)

    joint = _blend(upper, fore, _ease(y, e0[1]-44., e0[1]+42.))
    q = guide(s, e, c)[:, None]+(rings[:seam]-guide(s, e0, c0)[:, None])@joint.transpose(0, 2, 1)
    # Keep the cap under the epaulet; ease into the rotated upper arm.
    q = rings[:seam]+_ease(y, s[1]+4., s[1]+42.)[:, None, None]*(q-rings[:seam])
    # Draw in the fabric on the axillary side as the arm swings forward,
    # releasing the correction before the elbow; do not displace the joint.
    axilla = _ease(y, s[1]+4., s[1]+35.)*(1.-_ease(y, s[1]+35., s[1]+87.))
    q[:, :, 0] += .72*axilla[:, None]*(1.-np.cos(np.arange(48)*np.pi/24.))
    lower = _blend(fore, bell, _ease(y, e0[1]+30., c0[1]))
    base = e0+(c0-e0)*(y-e0[1])[:, None]/(c0[1]-e0[1])
    shift = (lower-fore).transpose(0, 2, 1)
    q += (rings[:seam]-base[:, None, :])@shift
    out = np.empty_like(rings)
    out[:seam] = q

    # A draping bell has a compromise normal, not the wrist rotation. Keep
    # each pair of outer/lining rows together, even around the rolled hem.
    d = h[seam:-1]-c0[1]
    d[0] = 0.
    a = np.minimum(d/(w0[1]-c0[1]), 1.)
    b = np.maximum(0., d-(w0[1]-c0[1]))/(tip0[1]-w0[1])
    before = c0+a[:, None]*(w0-c0)+b[:, None]*(tip0-w0)
    after = c+a[:, None]*(w-c)+b[:, None]*(tip-w)
    out[seam:-1] = after[:, None, :]+(rings[seam:-1]-before[:, None, :])@bell.T
    out[-1] = w+(rings[-1]-w0)@hand.T
    return out, seam, h


def _press(rings, seam, axis, neutral):
    """Press only the facing cloth panels, not the wrist or the glove."""
    x = rings[seam+1:-1, :, 0]
    crown = axis+13.
    target = axis+1.25
    amount = max(0., target-x.min())
    # A smooth positive part retains the crease without hard clipping.
    d = crown-x
    travel = .5*(d+np.sqrt(d*d+1.5))
    blend = _ease(neutral[seam+1:-1], neutral[seam], neutral[seam]+16.)
    x += amount*(travel/travel.max())*blend[:, None]


def _drawing(points, sign):
    return points*[sign, -1., 1.]+[0., 135., 0.]


def _lengths(q):
    return np.linalg.norm(q[[1, 3, 4]]-q[[0, 1, 3]], axis=1)


def fold_arms(figure, marks):
    """Return four unscaled, unrotated B-space cages and a paper-space record."""
    yaw = np.deg2rad(marks['yaw_deg'])
    style = 'cross' if yaw < np.deg2rad(-15.) else 'hang'
    neutral = np.array([figure['joint'][k] for k in
                        ('shoulder', 'elbow', 'seam', 'wrist', 'middle')], float)
    drape = .58 if style == 'cross' else .48
    raw = {k: p for k, _, _, (p, _) in [*arms(figure), *hands(figure)]}
    meshes = {}
    record = dict(stations={}, fit={}, design=style, assumptions=_DESIGN[style],
                  bell_swing_fraction=drape,
                  station_axes='x, v down, z forward in body grid units; L is positive X',
                  lengths='shoulder-elbow, elbow-wrist, wrist-longest chord',
                  controls='Depth, elbow pole ratio, canonical finger direction, axial roll in degrees',
                  limits='Two held compositions only. Seam and view yaw are observations; unseen depth, '
                         'finger orientation, cloth response and elbow branch are authored priors. '
                         'Not a rig, a motion solver, or proof of contact between samples.')
    design = _DESIGN[style]
    states = {tag: _chain(neutral, marks['seam'][tag], yaw, sign, design[tag], drape)
              for tag, sign in (('L', 1.), ('R', -1.))}
    parting = .5*(states['L'][0][3, 0]-states['R'][0][3, 0])
    for tag, sign in (('L', 1.), ('R', -1.)):
        sleeve, glove = 'Flight sleeve.'+tag, 'Glove.'+tag
        mark = np.asarray(marks['seam'][tag], float)
        q, upper, fore, hand, bell = states[tag]
        rows, seam, levels = _sleeve(_drawing(raw[sleeve], sign), neutral, q, upper, fore, hand, bell)
        if style == 'hang':
            _press(rows, seam, sign*parting, levels)
        g = q[3]+(_drawing(raw[glove], sign)-neutral[3])@hand.T
        poles = np.stack([rows[0].mean(0), rows[-1].mean(0)])
        meshes[sleeve] = _drawing(np.vstack([rows.reshape(-1, 3), poles]), sign)
        meshes[glove] = _drawing(g, sign)
        anchor = rows[seam].mean(0)
        projected = [sign*np.cos(yaw)*anchor[0]+np.sin(yaw)*(anchor[2]-11.), anchor[1]]
        record['stations'][tag] = (q*[sign, 1., 1.]).tolist()
        directions = [_unit(q[b]-q[a]) for a, b in ((0, 1), (1, 3), (3, 4))]
        turns = [float(np.degrees(np.arccos(np.clip(a@b, -1., 1.))))
                 for a, b in zip(directions, directions[1:])]
        record['fit'][tag] = dict(neutral_lengths=_lengths(neutral).tolist(),
                                  elbow_and_wrist_turn_deg=turns, seam_target=mark.tolist(),
                                  length_changes=(_lengths(q)-_lengths(neutral)).tolist(),
                                  seam_uv=list(map(float, projected)),
                                  seam_error=float(np.linalg.norm(projected-mark)))
    return meshes, record
