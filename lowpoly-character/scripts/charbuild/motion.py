"""Rig-space tools for arbitrary character proportions, independent of the DCC.

Right-handed XYZ: right in the front drawing, up, toward the viewer. Use one
length unit U, seconds and degrees. Matrices multiply homogeneous columns.
"""
import numpy as np

__all__ = ["two_bone_ik", "validate_weights", "skin_lbs", "world_points",
           "foot_report", "curve_report", "ortho_reach", "ramp_travel", "transfer_times", "support_bridge"]


def _finite(value, name):
    a = np.asarray(value, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite values")
    return a


def _xyz(value, name):
    x = _finite(value, name)
    if x.shape != (3,):
        raise ValueError(f"{name}: expected one XYZ point or vector")
    return x


def _perpendicular(axis):
    """Project the Cartesian direction least parallel to a unit axis."""
    seed = np.eye(3)[np.argmin(abs(axis))]
    v = seed - axis * (seed @ axis)
    return v / np.linalg.norm(v)


def ortho_reach(origin_px, target_px, lengths, *, px_per_unit, tolerance_px=0.):
    """Necessary, not sufficient, reach test under a *fixed* scaled orthographic camera.

    Use unchanged bone lengths; the last term can be the outer radius of a
    rigidly transported hand about its hinge. tolerance_px bounds each
    component of the relative click (include origin uncertainty if appropriate).
    A nonpositive margin does not certify IK, joint limits or visibility.
    """
    a, b = (_finite(x, "click") for x in (origin_px, target_px))
    links = _finite(lengths, "lengths")
    if a.shape != (2,) or b.shape != (2,) or links.ndim != 1 or not links.size or np.any(links < 0):
        raise ValueError("Use two XY pairs and a non-empty list of nonnegative lengths")
    s, t = _finite([px_per_unit, tolerance_px], "camera")
    if s <= 0 or t < 0:
        raise ValueError("Use positive scale and nonnegative tolerance")
    lower = float(np.linalg.norm(np.maximum(abs(a - b) - t, 0.)))
    limit = float(s * links.sum())
    return dict(projected_limit_px=limit, nearest_target_px=lower,
                distance_px=float(np.linalg.norm(a - b)), margin_px=lower - limit)


def two_bone_ik(root, target, pole, lengths, *, previous=None):
    """Solve one chain. The pole is a world point; pass the last result as previous.

    Return joint and actual tip, not a stretched target. For a collinear pole,
    carry the last bend by the shortest swing. A 180-degree swing has no
    unique axis: keep the previous bend rather than flipping it.
    """
    r = _xyz(root, "root")
    offset = _xyz(target, "target") - r
    guide = _xyz(pole, "pole") - r
    lengths = _finite(lengths, "lengths")
    if lengths.shape != (2,) or np.any(lengths <= 0):
        raise ValueError("lengths: expected two positive bone lengths")
    a, b = lengths
    near, far = abs(a - b), a + b
    reach = np.linalg.norm(offset)
    distance = np.clip(reach, near, far)
    guide_size = np.linalg.norm(guide)
    if previous is not None:
        old = _xyz(previous["axis"], "previous axis")
        bend = _xyz(previous["bend"], "previous bend")
        if not np.allclose([old @ old, bend @ bend, old @ bend], [1, 1, 0], atol=1e-8, rtol=0):
            raise ValueError("previous: expected orthonormal axis and bend")
    if reach > 0:
        axis = offset / reach
    elif previous is not None:
        axis = old
    elif guide_size > 0:
        axis = _perpendicular(guide / guide_size)
    else:
        axis = np.array([1., 0., 0.])

    transverse = guide - axis * (guide @ axis)
    size = np.linalg.norm(transverse)
    if size > 1e-8 * max(guide_size, far):
        bend = transverse / size
        source = "pole"
    elif previous is not None:
        cross = np.cross(old, axis)
        denom = 1. + old @ axis
        if denom > 1e-8:
            first = np.cross(cross, bend)
            bend = bend + first + np.cross(cross, first) / denom
        bend = bend - axis * (axis @ bend)
        bend /= np.linalg.norm(bend)
        source = "transport"
    else:
        bend = _perpendicular(axis)
        source = "arbitrary"

    if distance == 0:             # Coincident endpoints, equal links.
        along, height = 0., a
    elif distance == near or distance == far:
        along, height = (-a if distance == near and a < b else a), 0.
    else:
        along = .5 * (distance + (a - b) * (far / distance))
        height = np.sqrt(max(0., (a - along) * (a + along)))
    return dict(joint=r + along * axis + height * bend, tip=r + distance * axis,
                axis=axis, bend=bend, pole_source=source,
                singular=bool(height == 0 or reach == 0),
                reachable=bool(near <= reach <= far), miss=float(abs(reach - distance)))


def validate_weights(weights, *, max_influences=None, atol=1e-6):
    """Check dense (vertices, bones) weights. Never repair or renormalize them."""
    w = _finite(weights, "weights")
    if w.ndim != 2 or not w.size:
        raise ValueError("weights: expected a nonempty (vertices, bones) table")
    if not np.isfinite(atol) or not 0 <= atol < 1:
        raise ValueError("atol must be finite and in [0, 1)")
    bad = (w < 0).any(axis=1) | (abs(w.sum(axis=1) - 1.) > atol)
    if max_influences is not None:
        if (isinstance(max_influences, bool) or not isinstance(max_influences, (int, np.integer))
                or max_influences < 1):
            raise ValueError("max_influences must be a positive integer")
        bad |= np.count_nonzero(w, axis=1) > max_influences
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"weights: {bad.sum()} invalid rows; first vertex {i}, "
                         f"min={w[i].min():g}, sum={w[i].sum():.10g}, links={np.count_nonzero(w[i])}")
    return w


def skin_lbs(points, weights, bind, pose, *, max_influences=None):
    """One LBS sample. Both (J, 4, 4) arrays are bone-to-common-space transforms.

    Bind is NOT pre-inverted. Points are (N, 3) in that same bind space.
    No implicit mesh or parent transform, anti-twist solver or corrective.
    """
    p = _finite(points, "points")
    w = validate_weights(weights, max_influences=max_influences)
    if p.shape != (len(w), 3):
        raise ValueError("points: expected one XYZ row per vertex")
    b, g = _finite(bind, "bind"), _finite(pose, "pose")
    for m in (b, g):
        if m.shape != (w.shape[1], 4, 4) or not np.allclose(m[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-8):
            raise ValueError("expected one affine 4x4 matrix per bone")
    transforms = g @ np.linalg.inv(b)
    # One weighted affine map per point, not N x J transformed copies.
    mixed = (w @ transforms[:, :3].reshape(len(b), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", mixed[:, :, :3], p) + mixed[:, :, 3]


def world_points(local, translation, yaw_deg=0.):
    """For (T, ..., 3) root-space points, apply Y yaw then XYZ travel exactly once."""
    p = _finite(local, "local")
    if p.ndim < 2 or p.shape[-1] != 3 or not p.size:
        raise ValueError("local: expected (T, ..., 3)")
    t = _finite(translation, "translation")
    angle = _finite(yaw_deg, "yaw_deg")
    if t.shape not in ((3,), (len(p), 3)) or angle.shape not in ((), (len(p),)):
        raise ValueError("supply a constant or one translation and yaw per sample")
    outer = (-1,) + (1,) * (p.ndim - 2)
    a = np.radians(angle).reshape(outer)
    c, s = np.cos(a), np.sin(a)
    x, y, z = np.moveaxis(p, -1, 0)
    return np.stack((c*x + s*z, y, c*z - s*x), axis=-1) + t.reshape(outer + (3,))


def ramp_travel(seconds, speed, ramps):
    """Signed distance for a known smoothstep velocity schedule (not a fit).

    ramps=(a,b,c,d) in seconds: rise over [a,b], constant over [b,c],
    fall over [c,d]. Speed is in U/s. Set a prior to first motion, never
    infer this trajectory uniquely from samples of the travel alone.
    """
    time = _finite(seconds, "seconds")
    rate = _finite(speed, "speed")
    a,b,c,d = _finite(ramps, "ramps")
    if rate.ndim or not a < b <= c < d:
        raise ValueError("Need scalar speed and two ordered velocity ramps")
    def integral(start, end):
        t = np.clip((time-start)/(end-start), 0., 1.)
        return (end-start)*t**3*(1.-.5*t) + np.maximum(time-end, 0.)
    return rate*(integral(a,b)-integral(c,d))


def _time(seconds, minimum):
    t = _finite(seconds, "seconds")
    if t.ndim != 1 or len(t) < minimum or np.any(np.diff(t) <= 0):
        raise ValueError(f"seconds: expected at least {minimum} strictly increasing samples")
    return t


def foot_report(seconds, sole, planted, *, tolerance, floor=0., contact_band=None):
    """Audit one foot from (T, V, 3) world-space samples with stable point IDs.

    Test all samples for penetration. Only score slip between shared contact
    vertices during declared support. Transfer to a new contact where it
    lands; disjoint patches require another sample, not a zero-slip verdict.
    """
    t, p = _time(seconds, 2), _finite(sole, "sole")
    if p.ndim != 3 or len(p) != len(t) or p.shape[2] != 3 or not p.shape[1]:
        raise ValueError("sole: expected (T, V, 3) with at least one point")
    plant = np.asarray(planted)
    if plant.shape != t.shape or not np.isin(plant, [False, True]).all():
        raise ValueError("planted: expected one boolean per sample")
    plant = plant.astype(bool)
    band = tolerance if contact_band is None else contact_band
    if not np.isfinite([floor, tolerance, band]).all() or min(tolerance, band) < 0:
        raise ValueError("expected finite floor and nonnegative tolerance and contact band")
    low = p[:, :, 1].min(axis=1)
    gap = low - floor
    depth = max(0., -float(gap.min()))
    lift = max(0., float(gap[plant].max())) if plant.any() else 0.
    isolated = plant & ~np.r_[False, plant[:-1]] & ~np.r_[plant[1:], False]
    prior = np.zeros(p.shape[1], dtype=bool)
    anchor = np.zeros((len(prior), 2))
    shift = np.zeros(2)
    drift = patch_drift = step = speed = 0.
    worst = None
    missing = []
    for i, frame in enumerate(p):
        active = plant[i] & (abs(gap[i]) <= tolerance) & (frame[:, 1] <= low[i] + band)
        shared = active & prior
        xz = frame[:, [0, 2]]
        entering = active & ~prior
        anchor[entering] = xz[entering]
        if shared.any():
            distance = np.linalg.norm(xz[shared] - anchor[shared], axis=1)
            j = int(distance.argmax())
            if worst is None or distance[j] > drift:
                drift = float(distance[j])
                worst = dict(time_s=float(t[i]), vertex=int(np.flatnonzero(shared)[j]))
            # Follow the mean of shared material displacements, not the
            # displacement of a centroid whose membership keeps changing.
            delta = xz[shared] - prev_xz[shared]
            shift += delta.mean(axis=0)
            patch_drift = max(patch_drift, float(np.linalg.norm(shift)))
            travel = float(np.linalg.norm(delta, axis=1).max())
            step = max(step, travel)
            speed = max(speed, travel / (t[i] - t[i-1]))
        else:
            shift.fill(0.)
            if i and plant[i] and plant[i-1]:
                missing.append([float(t[i-1]), float(t[i])])
        prior, prev_xz = active, xz
    if max(depth, lift, drift, patch_drift, step) > tolerance:
        status = "fail"
    elif worst is None or missing or isolated.any():
        status = "incomplete"
    else:
        status = "pass"
    return dict(status=status, penetration=depth, lowest_s=float(t[gap.argmin()]),
                support_lift=lift if plant.any() else None, worst_drift=worst,
                drift=drift if worst else None, patch_drift=patch_drift if worst else None,
                max_step=step if worst else None,
                max_speed=float(speed) if worst else None,
                missing_s=missing, isolated_s=t[isolated].tolist())


def support_bridge(first, last, phase):
    """Endpoint-derived vertical offset for a transfer between support IDs.

    first/last: same material heights at adjacent authored key endpoints.
    The minimum of affine functions is concave. Its excess over the chord
    joining the two minima is non-negative; subtract it from the root once.
    Valid only during known support. Validate true skinned motion separately.
    """
    a,b,t = _finite(first, "first"),_finite(last, "last"),_finite(phase, "phase")
    if a.ndim != 1 or not len(a) or b.shape != a.shape or np.any((t < 0.) | (t > 1.)):
        raise ValueError("Use matching height vectors and phase in [0,1]")
    return -np.min((1.-t[...,None])*(a-a.min()) + t[...,None]*(b-b.min()), axis=-1)


def transfer_times(missing_s, evaluate, *, tolerance, contact_band, floor=0., max_depth=16):
    """Resolve contacts between adjacent declared-stance instants by bisection.

    evaluate(t) re-evaluates the actual rig and returns a stable vertex set
    (N,3) in world units. Never lerp endpoint positions, relax the contact
    band, or use this to fill undocumented support phases. Merge the returned
    times and rerun foot_report to check whether movement actually improved.
    """
    if (not isinstance(max_depth, int) or max_depth < 0 or
            not np.isfinite([floor,tolerance,contact_band]).all() or min(tolerance,contact_band)<0):
        raise ValueError("Invalid contact resolution")
    active, added, unresolved = {}, set(), []
    count = None
    def support(t):
        nonlocal count
        if t not in active:
            xyz = _finite(evaluate(t), "contact")
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
                raise ValueError("Need an ordered set of XYZ support vertices")
            if count is not None and count != len(xyz):
                raise ValueError("Contact material IDs have changed")
            count = len(xyz)
            low = xyz[:,1].min()
            active[t] = (set(np.flatnonzero(xyz[:,1] <= low+contact_band))
                         if abs(low-floor) <= tolerance else set())
        return active[t]
    def resolve(a,b,level):
        x,y = support(a),support(b)
        if x & y:
            return
        t = .5*(a+b)
        if not x or not y or level >= max_depth or not a < t < b:
            unresolved.append([a,b])
            return
        added.add(t)
        resolve(a,t,level+1)
        resolve(t,b,level+1)
    for a,b in missing_s:
        if not (np.isfinite([a,b]).all() and a < b):
            raise ValueError("Invalid time bracket")
        resolve(float(a),float(b),0)
    return dict(added_s=sorted(added),unresolved_s=unresolved)


def curve_report(seconds, values, *, cycle_delta=0.):
    """Motion and loop diagnostics for scalar or (T, ..., D) point channels.

    Provide unwrapped angles for a scalar spin. Include the closing key.
    For multiple points the speed series is the maximum across points.
    """
    t, p = _time(seconds, 3), _finite(values, "values")
    if not p.ndim or len(p) != len(t) or not p.size:
        raise ValueError("values: expected one scalar or vector sample per time")
    if p.ndim == 1:
        p = p[:, None]
    delta = _finite(cycle_delta, "cycle_delta")
    if delta.ndim == 0:
        if p.shape[-1] != 1 and delta != 0:
            raise ValueError("supply a vector cycle_delta for vector values")
    elif delta.shape not in (p.shape[1:], p.shape[-1:]):
        raise ValueError("cycle_delta: expected a vector or one offset per point")
    dt = np.diff(t).reshape((-1,) + (1,) * (p.ndim - 1))
    velocity = np.diff(p, axis=0) / dt
    acceleration = 2. * np.diff(velocity, axis=0) / (dt[1:] + dt[:-1])
    # One-sided quadratic derivatives, including unequal time spacing.
    initial = velocity[0] - .5 * dt[0] * acceleration[0]
    final = velocity[-1] + .5 * dt[-1] * acceleration[-1]
    speed = np.linalg.norm(velocity, axis=-1).reshape(len(dt), -1).max(axis=1)
    accel = np.linalg.norm(acceleration, axis=-1).reshape(len(dt)-1, -1).max(axis=1)
    peak = int(speed.argmax())
    return dict(speed=speed.tolist(), max_speed=float(speed[peak]),
                peak_interval_s=t[peak:peak+2].tolist(),
                max_accel=float(accel.max()), peak_accel_s=float(t[1+accel.argmax()]),
                loop_gap=float(np.linalg.norm(p[-1] - p[0] - delta, axis=-1).max()),
                loop_velocity_gap=float(np.linalg.norm(final - initial, axis=-1).max()))
