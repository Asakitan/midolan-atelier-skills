"""Kite's two independent lower-body studies; no retopology or camera warp.

Plan in (x, v down, z front) sheet divisions. The observed "ankles" are
stocking silhouettes above the shoes, not ankle joint coordinates.
"""
import numpy as np

from charbuild.motion import two_bone_ik


_SIDES = (('L', 1.), ('R', -1.))


def _sheet(p):
    """Convert either way between paper and the unrotated Y-up mesh."""
    return np.asarray(p)*[1., -1., 1.] + [0., 135., 0.]


def _ease(x, a, b):
    u = np.clip((x-a)/(b-a), 0., 1.)
    return u*u*(3.-2.*u)


def _yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _swing(a, b):
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    x, y, z = np.cross(a, b)
    m = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if a@b < -.999:
        raise ValueError('Re-plan the leg pole before a half-turn')
    return np.eye(3)+m+m@m/(1.+a@b)


def _carry(p, rest, pose, shoe):
    """Hinge about the posed knee and ankle, with a rigid shoe below the strap."""
    h, k, a = rest
    thigh = (p-h)@_swing(k-h, pose[1]-pose[0]).T + pose[0]
    shin = (p-a)@_swing(k-a, pose[1]-pose[2]).T + pose[2]
    foot = (p-a)@shoe.T + pose[2]
    v = p[..., 1:2]
    u = _ease(v, k[1]-35., k[1]+35.)
    w = _ease(v, a[1]-120., a[1]-18.)
    leg = thigh + (shin-thigh)*u
    return leg + (foot-leg)*w


def _legs(figure, marks):
    yaw = np.radians(marks['yaw_deg'])
    screen = _yaw(yaw)[0]
    sign = np.array([1., -1.])
    base = np.array([figure['joint'][k] for k in ('hip', 'knee', 'ankle')])
    rest = base[None]*np.array([[1., 1., 1.], [-1., 1., 1.]])[:, None, :]
    links = np.linalg.norm(np.diff(base, axis=0), axis=1)
    target = np.array([marks['ankles'][key] for key, _ in _SIDES])
    rows = np.asarray(figure['leg'], float)
    if np.any((target[:, 1] < rows[0, 0]) | (target[:, 1] > base[2, 1])):
        raise ValueError('Use a visible lower stocking cross-section, not the toe')

    def trace(i, v):
        x, z = (np.interp(v, rows[:, 0], column) for column in rows[:, 1:3].T)
        return np.array([sign[i]*x, v, z])

    # Depth is unobserved. Keep the standing depth along the viewing ray.
    # The shoes counter-turn a little; toe-in is an artistic assumption.
    heading = -.58*yaw - sign*np.radians(8.)
    shoes = [_yaw(theta) for theta in heading]
    shifts = np.array([x - (trace(i, v) - [0., 0., 11.])@screen
                       for i, (x, v) in enumerate(target)])
    for _ in range(8):
        ankles = rest[:, 2] + shifts[:, None]*screen
        pelvis = .45*shifts.mean()*screen
        hips = rest[:, 0]+pelvis
        horizontal = np.linalg.norm((ankles-hips)[:, [0, 2]], axis=1)
        # Settle one common pelvis instead of extending either leg.
        reach = links.sum()-.35
        if np.any(horizontal >= reach):
            raise ValueError('The feet are too far apart for the standing leg lengths')
        pelvis[1] = max(0., base[2, 1]-base[0, 1]-np.sqrt(reach**2-horizontal**2).min())
        pose = rest.copy()
        pose[:, 0] += pelvis
        pose[:, 2] = ankles
        proxies = []
        for i, (_, row) in enumerate(target):
            h, _, a = pose[i]
            pole = (h+a)*.5 + np.array([.62*sign[i], 0., 1.])
            solution = two_bone_ik(h, a, pole, links)
            if solution['miss'] > 1.e-8:
                raise ValueError('Unreachable planted ankle')
            pose[i, 1] = solution['joint']
            # Intersect the moved centreline with the measured screen row.
            v = row
            for _ in range(4):
                point = _carry(trace(i, v), rest[i], pose[i], shoes[i])
                v += row-point[1]
            proxies.append(point)
        residual = target[:, 0] - (np.array(proxies) - [0., 0., 11.])@screen
        if max(abs(residual)) < 1.e-6:
            break
        shifts += residual
    return rest, pose, shoes, np.asarray(proxies), pelvis


def _fan(points, stations, yaw, target):
    """Swing paired meridians outside the hand space; keep the waist fixed."""
    x, v, z = points.T
    centre = np.interp(v, stations[:, 0], stations[:, 2:].mean(axis=1))
    side = x/np.hypot(x, z-centre)
    pivot = 420.
    start = np.interp(pivot, stations[:, 0], stations[:, 1])*side
    # Gradually release the outer meridians, without a hard border between
    # the skirt and its quieter centre panel. Paired lining points must
    # turn together, even across the narrow parallel bands of the hem.
    ramp = 1.-np.clip((580.-v)/(580.-pivot), 0., 1.)**2
    rate = side**3*np.sqrt(abs(side))*ramp
    c, s = np.cos(yaw), np.sin(yaw)

    def fold(angle):
        a, b = np.cos(angle*rate), np.sin(angle*rate)
        out = points.copy()
        out[:, 0] += (a-1.)*(x-start) + b*(v-pivot)
        out[:, 1] += (a-1.)*(v-pivot) - b*(x-start)
        return out

    def span(p):
        return float(np.ptp(c*p[:, 0]+s*(p[:, 2]-11.)))

    lo, hi = 0., .52
    if not span(points) <= target <= span(fold(hi)):
        raise ValueError('Hem projection exceeds this flare study')
    for _ in range(34):
        mid = .5*(lo+hi)
        if span(fold(mid)) < target:
            lo = mid
        else:
            hi = mid
    q = fold(mid)
    return q, dict(standing=span(points), target=target, posed=span(q), side_swing_deg=float(np.degrees(mid)))



def _foot(neutral, posed, floor):
    """Use the original sole point IDs; a lifted toe spring is not a support."""
    ids = np.flatnonzero(abs(neutral[:, 1]-floor) <= 1.e-6)
    split = .5*(neutral[ids, 2].min() + neutral[ids, 2].max())
    support = posed[ids]
    return dict(floor_v=float(posed[:, 1].max()), contact_error=float(abs(support[:, 1]-floor).max()),
                penetration=float(max(0., posed[:, 1].max()-floor)),
                heel_points=int(np.sum(neutral[ids, 2] < split)),
                ball_points=int(np.sum(neutral[ids, 2] >= split)))


def _section(p, faces, row, axis):
    """Read the projection of a horizontal cut through the actual stocking."""
    edges = np.asarray([(a, b) for f in faces for a, b in zip(f, (*f[1:], f[0]))])
    a, b = p[edges].transpose(1, 0, 2)
    clip = (a[:, 1] <= row) & (b[:, 1] > row)
    a, b = a[clip], b[clip]
    u = (row-a[:, 1])/(b[:, 1]-a[:, 1])
    hits = (a + u[:, None]*(b-a) - [0., 0., 11.])@axis
    return float(.5*(hits.min()+hits.max()))


def fold_lower(figure, marks):
    """Return a same-topology lower-body pose and its registration record."""
    from boots import boots
    from pleats import pleats

    yaw = np.radians(marks['yaw_deg'])
    screen = _yaw(yaw)[0]
    rest, pose, shoes, proxies, pelvis = _legs(figure, marks)
    standing = {name:mesh for name, _, _, mesh in boots(figure)}
    meshes = {}
    record = dict(stations={}, links={}, contacts={}, ankles={}, pelvis_shift=pelvis.tolist(),
                  station_axes='Hip, knee, ankle in x, v down, z forward drawing units.',
                  limits='Static two-view study. Contact heights refer to the original sole points, not the outline. '
                         'Inspect triangle clearance on each assembled pose separately.',
                  assumptions=[
                      'Stocking-centre marks are not ankle bones. Fit their horizontal coordinates at the measured rows.',
                      'No depth measurement. Preserve foot view depth, allow a shared pelvis shift and a small knee bend.',
                      'Shoe yaws counter the body turn by 58 percent with eight degrees of toe-in.',
                      'Skirt side swing is a static costume adjustment, not a dynamics solve.'])
    for i, (side, _) in enumerate(_SIDES):
        name = 'Leg.'+side
        points, faces = standing[name]
        neutral = _sheet(points)
        p = _carry(neutral, rest[i], pose[i], shoes[i])
        meshes[name] = _sheet(p)
        record['stations'][side] = pose[i].tolist()
        old, new = np.linalg.norm(np.diff([rest[i], pose[i]], axis=1), axis=2)
        record['links'][side] = dict(standing=old.tolist(), posed=new.tolist(), delta=(new-old).tolist())
        record['contacts'][side] = _foot(neutral, p, figure['frame']['floor'])
        x, row = marks['ankles'][side]
        measured = _section(p, faces, row, screen)
        joint = pose[i, 2]
        record['ankles'][side] = dict(target=[x, row], section=[measured, row], residual=measured-x,
                                      axis_x=float((proxies[i]-[0., 0., 11.])@screen),
                                      joint_uv=[float((joint-[0., 0., 11.])@screen),float(joint[1])])
    for name, _, _, (p, _) in pleats(figure):
        if name == 'FlightSkirt':
            paper = _sheet(p)
            opened, record['hem'] = _fan(paper, np.asarray(figure['skirt']), yaw, marks['hem_span'])
            # Keep the unmoved waist bit-for-bit even after the axis change.
            meshes[name] = p + (opened-paper)*[1., -1., 1.]
        else:
            meshes[name] = p.copy()
    return meshes, record
