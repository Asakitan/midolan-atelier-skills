"""Calibrated drawing cameras. NumPy only; running this file prints a synthetic fit."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


def _vectors(values, n):
    a = np.asarray(values, dtype=float)
    if a.shape[-1:] != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite (..., {n}) coordinates")
    return a


def rotation(yaw=0., pitch=0., roll=0.):
    """Column convention Rz(-roll) Rx(pitch) Ry(yaw); degrees, Y up, Z near."""
    angles = np.asarray([yaw, pitch, roll], dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("Expected three finite angles in degrees")
    a, b, c = np.deg2rad(angles)
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    rx = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
    rz = np.array([[cc, sc, 0], [-sc, cc, 0], [0, 0, 1]])
    return rz @ rx @ ry


@dataclass(frozen=True)
class Camera:
    """Scale is px/unit at camera Z=0. Distance is in units, not pixels."""
    scale: float = 1.
    principal: tuple = (0., 0.)
    yaw: float = 0.
    pitch: float = 0.
    roll: float = 0.
    distance: Optional[float] = None

    def __post_init__(self):
        c = _vectors(self.principal, 2)
        if c.shape != (2,):
            raise ValueError("Expected a single principal point")
        object.__setattr__(self, "principal", tuple(c.tolist()))
        for n in ("scale", "distance"):
            x = getattr(self, n)
            if n == "distance" and x is None:
                continue
            if not np.isscalar(x) or not np.isfinite(x) or x <= 0:
                raise ValueError(f"{n} must be finite and positive")
        rotation(self.yaw, self.pitch, self.roll)

    @property
    def R(self):
        return rotation(self.yaw, self.pitch, self.roll)

    def project(self, points):
        """Map (..., 3) world points to (..., 2) pixel centres. No visibility test."""
        q = _vectors(points, 3) @ self.R.T
        uv = q[..., :2] * [self.scale, -self.scale]
        if self.distance is not None:
            k = 1. - q[..., 2:] / self.distance
            if np.any(k <= 0):
                raise ValueError("Point on or behind the pinhole plane")
            uv /= k
        return uv + self.principal

    def ray(self, uv):
        """Return (..., 3) origins and unit directions in world space.

        Orthographic rays start on camera Z=0 and use signed parameters.
        Pinhole rays start at the lens and require a positive parameter.
        """
        xy = (_vectors(uv, 2) - self.principal) / [self.scale, -self.scale]
        origin = np.zeros(xy.shape[:-1] + (3,))
        direction = np.zeros_like(origin)
        direction[..., 2] = -1.
        if self.distance is None:
            origin[..., :2] = xy
        else:
            origin[..., 2] = self.distance
            direction[..., :2] = xy / self.distance
            direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        r = self.R
        return origin @ r, direction @ r


def _observations(uv, n, weights):
    uv = _vectors(uv, 2)
    if uv.shape != (n, 2):
        raise ValueError(f"Expected {n} observed pixel pairs")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Supply one finite nonnegative weight per observation")
    if np.count_nonzero(w) < 2:
        raise ValueError("At least two observations with positive weight are required")
    return uv, w / w.max()


def fit_camera(points, uv, *, yaw=0., pitch=0., roll=0., distance=None, weights=None):
    """Fit one isotropic scale and principal point, holding pose and distance fixed."""
    points = _vectors(points, 3)
    if points.ndim != 2:
        raise ValueError("Expected an (N, 3) array of known markers")
    uv, w = _observations(uv, len(points), weights)
    w /= w.sum()
    model = Camera(1., (0., 0.), yaw, pitch, roll, distance).project(points)
    # Subtract a real marker first: coincident markers must give zero spread,
    # even if floating-point normalized weights do not sum to exactly one.
    pivot = w.argmax()
    delta = model - model[pivot]
    m, c = model[pivot] + w @ delta, w @ uv
    x = delta - w @ delta
    energy = w @ np.sum(x*x, axis=1)
    baseline = w @ np.sum((points - points[pivot])**2, axis=1)
    if energy <= np.finfo(float).eps * baseline:
        raise ValueError("Known markers have no usable projected separation")
    scale = (w @ np.sum(x * (uv - c), axis=1)) / energy
    return Camera(scale, c - scale*m, yaw, pitch, roll, distance)


@dataclass(frozen=True)
class Triangulation:
    """Residuals are predicted minus observed pixels, including zero-weight views."""
    point: np.ndarray
    residuals_px: np.ndarray
    rms_px: float
    condition: float
    parallax_deg: float
    noise_gain: float


def triangulate(cameras, uv, weights=None, *, rcond=1.e-5):
    """Fit one fixed 3D marker from calibrated views by weighted reprojection.

    Weights are relative pixel precisions. Zero reserves a visible view for
    validation. Reject weak rank, nonpositive lens depth and unconverged fits.
    """
    cameras = tuple(cameras)
    uv, w = _observations(uv, len(cameras), weights)
    if not 0 < rcond < 1:
        raise ValueError("rcond must lie between zero and one")
    used = w > 0
    active = [c for c, use in zip(cameras, used) if use]
    rays = np.stack([c.ray(p)[1] for c, p in zip(active, uv[used])])
    # Reversed parallel rays give no more depth information than identical rays.
    parallax = np.degrees(np.arccos(np.clip(np.min(np.abs(rays @ rays.T)), 0., 1.)))
    b = uv[used] - np.array([c.principal for c in active])
    a = np.stack([c.scale * c.R[:2] * [[1.], [-1.]] for c in active])
    g = np.stack([c.R[2] / c.distance if c.distance is not None else np.zeros(3)
                  for c in active])
    root = np.sqrt(w[used])[:, None]

    def solve(j, rhs):
        matrix = (j * root[..., None]).reshape(-1, 3)
        x, _, rank, sv = np.linalg.lstsq(matrix, (rhs * root).ravel(), rcond=rcond)
        if rank < 3:
            raise ValueError("Insufficient depth constraint: change the view or check weights")
        return x, sv

    # Linear seed: a P = b (1 - g P). This is exact for orthographic views.
    point, _ = solve(a + b[..., None] * g[:, None], b)
    for _ in range(24):
        depth = 1. - g @ point
        if np.any(depth <= 1.e-12):
            raise ValueError("Intersection on or behind a camera; check correspondences")
        prediction = (a @ point) / depth[:, None]
        residual = prediction - b
        j = (a + prediction[..., None] * g[:, None]) / depth[:, None, None]
        step, sv = solve(j, -residual)
        if np.max(np.abs(j @ step)) < 1.e-8:
            break
        for _ in range(16):
            trial = point + step
            d = 1. - g @ trial
            if np.all(d > 1.e-12):
                # Exact rational increment. Subtracting two nearly equal
                # costs loses the last descent step of noisy observations.
                change = (j @ step) * (depth / d)[:, None]
                if np.sum(w[used, None] * change * (2*residual + change)) < 0:
                    point = trial
                    break
            step *= .5
        else:
            raise ValueError("No descending reprojection step; check the input views")
    else:
        raise ValueError("Reprojection fit did not converge")
    residuals = np.stack([c.project(point) for c in cameras]) - uv
    rms = np.sqrt(np.average(np.sum(residuals[used]**2, axis=1), weights=w[used]))
    return Triangulation(point, residuals, float(rms), float(sv[0]/sv[-1]),
                         float(parallax), float(1./sv[-1]))


if __name__ == "__main__":
    front = fit_camera([[-1, 0, 0], [1, 0, 0]], [[90, 160], [310, 160]])
    views = [front, Camera(80, (160, 140), yaw=63, distance=8),
             Camera(95, (150, 120), yaw=-41, pitch=15)]
    observed = np.stack([c.project([.25, .35, .6]) for c in views])
    fit = triangulate(views, observed, [1., 1., 0.])
    print("point:", fit.point, "fit RMS (px):", fit.rms_px,
          "held-out error (px):", np.linalg.norm(fit.residuals_px[-1]))
