"""Fit marked canthi and lid samples. No dependency on a case, renderer or rig."""
from dataclasses import asdict

import numpy as np

from .camera import Camera, triangulate
from .eyes import Eye, RecessedEye


def _positive(x, label):
    if not np.isscalar(x) or not np.isfinite(x) or x <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return float(x)


def _point(label, views, depths):
    rows = [(key, c, v, v["marks"][label]) for key, (c,v) in views.items()
            if v["marks"].get(label) is not None]
    if not rows:
        raise ValueError(f"{label}: mark is missing in all views")
    cameras, observed = [r[1] for r in rows], np.asarray([r[3] for r in rows], float)
    if observed.shape != (len(rows),2) or not np.isfinite(observed).all():
        raise ValueError(f"{label}: expected [u,v] pixels or null")
    sigma = np.array([_positive(r[2]["sigma_px"], "sigma_px") for r in rows])
    train = np.array([r[2]["use"] == "fit" for r in rows])
    if train.sum() >= 2:
        fit = triangulate(cameras, observed, train/sigma**2)
        p = fit.point
        quality = dict(source="views", parallax_deg=fit.parallax_deg, condition=fit.condition,
                       noise_u=fit.noise_gain*float(sigma[train].min()))
    elif train.sum() == 1 and label in depths:
        idx = int(np.flatnonzero(train)[0])
        c = cameras[idx]
        z = float(depths[label])
        if not np.isfinite(z) or (c.distance is not None and z >= c.distance):
            raise ValueError(f"{label}: invalid assumed camera depth")
        o, d = c.ray(observed[idx])
        p = o + d*((z-o@c.R[2])/(d@c.R[2]))
        quality = dict(source="depth_prior", camera_z=z, view=rows[idx][0], noise_u=None)
    else:
        raise ValueError(f"{label}: need separated views or one fit view plus a named depth prior")
    return p, quality


def _arch(eye, point, sign, power, bias):
    # Fit height at the observed station, not at the midpoint of a cropped eye.
    a, b = eye.corners
    x,y,_ = (point-eye.center)@eye.basis
    t = (x-a[0])/(b[0]-a[0])
    if not 0 < t < 1:
        raise ValueError("Lid sample is not between the corners")
    gain = (4*t*(1-t))**power*(1+bias*(2*t-1))
    h = sign*(y-((1.-t)*a[1]+t*b[1]))/gain
    return _positive(h, "signed lid height"), t


def unpack(record):
    """Return Eye, Eye.lids keyword arguments and the two pigment radii."""
    eye = (RecessedEye if record.get("mode")=="recess" else Eye)(**record["globe"])
    iris, pupil = record["iris"], record["pupil"]
    if not 0 < pupil < iris < eye.radius:
        raise ValueError("Require 0 < pupil < iris < globe radius")
    return eye, record["lids"], iris, pupil


def _serial(obj):
    if isinstance(obj, dict):
        return {k: _serial(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_serial(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def fit_marks(spec):
    """Return a JSON-ready neutral plan and a separate, per-view residual report.

    The declared globe/skin spacing and style are priors, even with many views.
    Both point triangulation and the final constrained surfaces are measured.
    """
    if spec["schema"] != "charfit.marks/1":
        raise ValueError("Expected charfit.marks/1")
    mpu = _positive(spec["meters_per_unit"], "meters_per_unit")
    tol = _positive(spec["limits"]["error_px"], "error_px")
    uncertainty = _positive(spec["limits"]["noise_u"], "noise_u")
    views = {}
    for v in spec["views"]:
        if not v["id"] or v["id"] in views or v["use"] not in ("fit","holdout"):
            raise ValueError("Each view needs a unique id and a fit or holdout role")
        views[v["id"]] = Camera(**v["camera"]), v
    if not spec["eyes"] or not views:
        raise ValueError("Need at least one eye and one view")
    labels = [k for e in spec["eyes"].values() for k in e["marks"].values()]
    if len(set(labels)) != len(labels):
        raise ValueError("Assign distinct labels to the samples of each eye")
    unknown = set(spec.get("depth_priors", {}))-set(labels)
    for _, v in views.values():
        unknown.update(set(v["marks"])-set(labels))
    if unknown:
        raise ValueError(f"Unbound marks: {sorted(unknown)}")
    points, quality, predicted = {}, {}, {}
    issues, limits = [], []
    for label in labels:
        p, q = _point(label, views, spec.get("depth_priors", {}))
        points[label], quality[label] = p, q
        if q["source"] == "depth_prior":
            limits.append(f"{label}: depth is assumed")
        elif q["noise_u"] > uncertainty:
            issues.append(f"{label}: propagated annotation noise exceeds noise_u")
    records = {}
    for name, cfg in spec["eyes"].items():
        ids, prior, look = cfg["marks"], cfg["prior"], cfg["style"]
        if set(ids) != {"inner","outer","upper","lower"}:
            raise ValueError(f"{name}: mark the inner/outer ends and one sample per lid")
        i, o = points[ids["inner"]], points[ids["outer"]]
        mode = cfg.get("mode","shell")
        if mode=="recess":
            eye, lids, (ta,tb) = RecessedEye.fit(
                cfg["side"], i,o, points[ids["upper"]],points[ids["lower"]],
                **prior, **{k:look[k] for k in ("power","bias","shoulder","plateau","closed","mount")})
        elif mode=="shell":
            eye = Eye.from_corners(cfg["side"], i, o, prior["radius"], prior["margin"])
            power, bias = look["power"], look["bias"]
            if not (power > 0 and abs(bias) < 1):
                raise ValueError(f"{name}: invalid power or bias")
            a, ta = _arch(eye, points[ids["upper"]], 1, power, bias)
            b, tb = _arch(eye, points[ids["lower"]],-1, power, bias)
            lids = dict(upper=a, lower=b, closed=look["closed"], power=power, bias=bias)
        else:
            raise ValueError("Use shell for a preliminary sketch or recess for independent lids")
        record = dict(mode=mode,globe=asdict(eye), lids=lids, iris=look["iris"], pupil=look["pupil"])
        unpack(record)
        # A good free point fit can still miss the constrained lid surface.
        arc = eye.lids([0.,1.,ta,tb], **lids)
        for label, point in zip(("inner","outer","upper","lower"),
                                (arc[0,0],arc[0,1],arc[0,2],arc[1,3])):
            predicted[ids[label]] = point
        for blink in (0.,1.):
            path=eye.lids(np.linspace(0.,1.,129), blink=blink, **lids)
            if np.linalg.norm(path-eye.center,axis=-1).min() < eye.radius+eye.margin-1.e-8*eye.radius:
                issues.append(f"{name}/blink={blink}: aperture invades specified globe clearance")
        records[name] = record

    errors = {}
    for key, (camera, view) in views.items():
        measured = {k: v for k,v in view["marks"].items() if v is not None}
        if not measured:
            raise ValueError(f"{key}: no visible markers")
        free = {k: float(np.linalg.norm(camera.project(points[k])-v)) for k,v in measured.items()}
        fitted = {k: float(np.linalg.norm(camera.project(predicted[k])-v)) for k,v in measured.items()}
        errors[key] = dict(use=view["use"], free_px=free, surface_px=fitted,
                           max_px=max(fitted.values()))
        for k in measured:
            if max(free[k], fitted[k]) > tol:
                issues.append(f"{key}/{k}: exceeds error_px")
    held = {k for row in errors.values() if row["use"]=="holdout" for k in row["surface_px"]}
    if set(labels)-held:
        limits.append("No independent view for: "+", ".join(sorted(set(labels)-held)))
    status = "revise" if issues else "provisional" if limits else "within_observed_tolerance"
    plan = dict(schema="charfit.plan/1", id=spec["id"], meters_per_unit=mpu, status=status,
                eyes=records, design=spec.get("design", {}))
    report = dict(status=status, issues=issues, limits=limits,
                  observed_points=points, conditioned_points=predicted, quality=quality, views=errors)
    return _serial(plan), _serial(report)
