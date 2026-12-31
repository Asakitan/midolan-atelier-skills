"""View-independent eyelids and spherical eye pigment in a right-handed head frame.

X right, Y up, Z anterior. Every length is in the same chosen unit. A frontal
observer sees the character's left eye at positive X (side +1). Angles in
degrees unless a low-level curve parameter is explicitly in radians.
"""
from dataclasses import dataclass

import numpy as np


def _v(p):
    a = np.asarray(p, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected one finite 3-vector")
    return a


def _unit(p):
    a = _v(p)
    d = np.linalg.norm(a)
    if d == 0:
        raise ValueError("Undefined direction")
    return a/d


def band_points(xy, radius, eye_height, *, measured=True):
    """Lift (x, y-up offset) onto the front of a cranium at the origin.

    measured=True preserves the frontal X directly at each height. False
    follows the meridian indexed at eye_height, as in ring.Band. Project
    once using camera.Camera; do not apply a second horizontal correction.
    """
    q = np.asarray(xy, float)
    if (q.shape[-1:] != (2,) or not np.isfinite(q).all() or
            not np.isfinite([radius, eye_height]).all() or radius <= abs(eye_height)):
        raise ValueError("Need finite samples and a nonzero eye-height section")
    x, v = np.moveaxis(q, -1, 0)
    y = eye_height+v
    if np.any(abs(y) >= radius):
        raise ValueError("Latitude at or beyond a pole")
    r = np.sqrt(radius**2-y**2)
    if not measured:
        x = x*r/np.sqrt(radius**2-eye_height**2)
    if np.any(np.abs(x) > r*(1.+1.e-12)):
        raise ValueError("Point outside its section: check the scale and coordinate convention")
    return np.stack((x, y, np.sqrt(np.maximum(0., r*r-x*x))), -1)


def sphere_from_samples(points, weights=None, *, rcond=1.e-5):
    """Algebraic sphere fit for observed *globe* points, not skin or a single iris ring."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or not 0 < rcond < 1:
        raise ValueError("Expected finite 3D samples and 0 < rcond < 1")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    if (w.shape != (len(p),) or not np.isfinite(w).all() or np.any(w < 0)
            or np.count_nonzero(w) < 4):
        raise ValueError("Need at least four weighted points on the same sphere")
    mean = np.average(p, axis=0, weights=w)
    q = p-mean
    d = np.sum(q*q, axis=1)
    root = np.sqrt(w)
    delta, _, rank, sv = np.linalg.lstsq(2*q*root[:, None],
                                        (d-np.average(d, weights=w))*root, rcond=rcond)
    if rank != 3:
        raise ValueError("Depth ambiguous: obtain noncoplanar globe points or specify a prior")
    radius = np.sqrt(np.average(d, weights=w)+delta@delta)
    err = np.linalg.norm(q-delta, axis=1)-radius
    return mean+delta, float(radius), float(np.sqrt(np.average(err*err, weights=w))), float(sv[0]/sv[-1])


def iris_frame(normal, up=(0., 1., 0.)):
    """Columns are right, up and visual axis. The up hint controls torsion."""
    n, y = _unit(normal), _unit(up)
    if abs(n@y) > 1.-1.e-8:
        raise ValueError("Axis parallel to up: transport the previous up vector")
    x = _unit(np.cross(y, n))
    return np.column_stack((x, np.cross(n, x), n))


def aim(center, *, target=None, direction=None):
    """Finite target or parallel direction, in the same frame as center."""
    if (target is None) == (direction is None):
        raise ValueError("Choose exactly one of target and direction")
    return _unit(_v(target)-_v(center) if target is not None else direction)


def rim_ellipse(camera, center, normal, radius, iris_radius):
    """Unclipped iris rim: projected chord centre, semiaxes in px, major axis angle."""
    if camera.distance is not None or not 0 < iris_radius < radius:
        raise ValueError("Use an orthographic camera and 0 < iris_radius < globe radius")
    n = _unit(normal)
    p = _v(center)+np.sqrt(radius**2-iris_radius**2)*n
    # Nonzero singular values of the projection restricted to the iris plane.
    nx, ny, nz = camera.R@n
    major = camera.scale*iris_radius
    angle = None if np.hypot(nx, ny) < 1.e-10 else float(np.degrees(np.arctan2(nx, ny)) % 180)
    return camera.project(p), (major, major*abs(nz)), angle


@dataclass(frozen=True)
class Eye:
    """A fitted rotation centre and an independently oriented aperture chart.

    basis columns: horizontal (+X-like), superior, anterior. width is the
    horizontal span in this chart, not the projected width or the diagonal.
    """
    side: int
    center: np.ndarray
    radius: float
    margin: float
    basis: np.ndarray
    corners: np.ndarray

    def __post_init__(self):
        b, ends = np.asarray(self.basis, float), np.asarray(self.corners, float)
        if (self.side not in (-1, 1) or not np.isfinite([self.radius, self.margin]).all()
                or self.radius <= 0 or self.margin < 0):
            raise ValueError("Invalid side, radius or margin")
        if (b.shape != (3, 3) or not np.isfinite(b).all() or
                not np.allclose(b.T@b, np.eye(3), atol=1.e-8, rtol=0.) or np.linalg.det(b) <= 0):
            raise ValueError("A right-handed orthonormal aperture basis is required")
        if (ends.shape != (2, 2) or not np.isfinite(ends).all()
                or self.side*(ends[1, 0]-ends[0, 0]) <= 0):
            raise ValueError("Use inner then outer corners in the tangent chart")
        object.__setattr__(self, 'center', _v(self.center))
        object.__setattr__(self, 'basis', b)
        object.__setattr__(self, 'corners', ends)
        self.surface(ends)

    @classmethod
    def from_corners(cls, side, inner, outer, radius, margin, *, up=(0., 1., 0.)):
        """One explicit prior: both corners on a shell, centre on its rear bisector."""
        i, o, y = _v(inner), _v(outer), _unit(up)
        d = o-i
        x = side*(d-y*(y@d))
        if side not in (-1, 1) or x[0] <= 0 or np.linalg.norm(x) < 1.e-8*np.linalg.norm(d):
            raise ValueError("Swapped, vertical or coincident corners; check the head frame")
        x = _unit(x)
        b = np.column_stack((x, y, np.cross(x, y)))
        h2 = (radius+margin)**2-.25*(d@d)
        if h2 <= 0:
            raise ValueError("Lid shell too small for the corner chord")
        c = .5*(i+o)-np.sqrt(h2)*b[:, 2]
        return cls(side, c, radius, margin, b, (np.stack((i,o))-c)@b[:, :2])

    @property
    def width(self):
        return abs(self.corners[1,0]-self.corners[0,0])

    def surface(self, uv):
        """Lift tangent-chart coordinates to the anterior lid shell."""
        q = np.asarray(uv, float)
        if q.shape[-1:] != (2,) or not np.isfinite(q).all():
            raise ValueError("Expected finite (..., 2) chart coordinates")
        h2 = (self.radius+self.margin)**2-np.sum(q*q, axis=-1)
        if np.any(h2 <= 0):
            raise ValueError("Lid leaves the anterior shell; refit rather than clamp")
        return self.center + q@self.basis[:, :2].T + np.sqrt(h2)[..., None]*self.basis[:, 2]

    def lids(self, t, *, upper, lower, closed, blink=0., power=.5, bias=0.):
        """Return (2,...,3) upper/lower points. Offsets are in units, not ratios.

        closed=(inner_dy, outer_dy, signed_arch). Negative dy means descending.
        Use 0<power<1 for rounded ends. Keep the same t per vertex for every pose.
        """
        t = np.asarray(t, float)
        if (not np.isfinite(t).all() or np.any((t < 0) | (t > 1))
                or not np.isfinite([upper, lower, blink, power, bias]).all()
                or not 0 <= blink <= 1 or min(upper, lower) < 0 or upper+lower <= 0
                or power <= 0 or abs(bias) >= 1):
            raise ValueError("Check t, opening, blink, power and bias")
        a, b, arch = _v(closed)
        line = (1.-t[..., None])*self.corners[0] + t[..., None]*self.corners[1]
        g = 4*t*(1.-t)
        bulge = g**power*(1.+bias*(2*t-1.))
        offsets = (1.-blink)*np.stack((upper*bulge, -lower*bulge))
        offsets += blink*((1.-t)*a+t*b+arch*g)
        return self.surface(line+offsets[..., None]*np.array([0., 1.]))

    def pigment(self, xy, normal, *, up=(0.,1.,0.)):
        """Lift an iris, pupil or painted motif to this one globe, not a second decal."""
        xy = np.asarray(xy, float)
        if xy.shape[-1:] != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected finite (..., 2) pigment coordinates")
        h2 = self.radius**2-np.sum(xy*xy, axis=-1)
        if np.any(h2 < 0):
            raise ValueError("Pigment extends outside the front hemisphere")
        return self.center + np.concatenate((xy,np.sqrt(h2)[...,None]), -1)@iris_frame(normal,up).T

    def rim(self, normal, size, samples=96, *, up=(0.,1.,0.)):
        if not 0 < size < self.radius or samples < 3:
            raise ValueError("Expected 0 < rim radius < globe radius and at least three samples")
        a = np.arange(samples)*2*np.pi/samples
        return self.pigment(size*np.stack((np.cos(a),np.sin(a)), -1), normal, up=up)


def pigment_samples(eye, camera, uv, normal, iris, pupil, *, up=(0.,1.,0.)):
    """Classify the near sphere intersection of each pixel ray.

    Caller supplies pixels inside the projected aperture. This is isolated
    pigment, not an occlusion test against hair, the eyelid or the face.
    0 misses the globe, 1 sclera, 2 iris excluding pupil, 3 pupil. The second
    return value is the sphere point in the rotating pigment basis, in U.
    """
    if not 0 < pupil < iris < eye.radius:
        raise ValueError("Expected 0 < pupil < iris < radius")
    origin, d = camera.ray(uv)
    oc = origin-eye.center
    b = np.sum(oc*d, axis=-1)
    nearest = oc-b[...,None]*d
    disc = eye.radius**2 - np.sum(nearest*nearest, axis=-1)
    t = -b-np.sqrt(np.maximum(0., disc))
    hit = (disc >= 0) & ((camera.distance is None) | (t > 0))
    local = (oc + t[...,None]*d)@iris_frame(normal,up)
    label = np.where(hit, 1, 0).astype(np.uint8)
    for k, size in enumerate((iris, pupil), 2):
        label = np.where(hit & (local[...,2] >= np.sqrt(eye.radius**2-size**2)), k, label)
    return label, np.where(hit[...,None], local, np.nan)


def temporal_weight(t):
    """C1 depth support from mid-chord to temple. Unchanged at the nasal half."""
    u=np.clip(2.*np.asarray(t)-1.,0.,1.)
    return u*u*(3.-2.*u)


def stationary_skew(t, slope, depth, power):
    """Set the lower-lid tangent to horizontal at one selected station.

    In an upright frontal XY chart write y=i+t*(o-i)-h*G(t) where
    G=[4t(1-t)]^power exp(k(t-1/2)). Given positive depth=hG from
    the corner chord and chord slope dy/dt, solve G'/G=slope/depth.
    This is a chosen tangency, not a claim about unobserved anatomy.
    """
    if not np.isfinite([t,slope,depth,power]).all() or not 0<t<1 or min(depth,power)<=0:
        raise ValueError('Check interior lower-lid sample, sag and power')
    return slope/depth-power*(1.-2.*t)/(t*(1.-t))


def opening_gain(t, *, power, bias, shoulder, plateau, lower_skew=None):
    """Independent arch functions with finite-width rounded turns at the two corners.

    shoulder is a pair of span fractions, not distances. plateau is the
    proportion of the upper lid carried by the nearly flat middle stroke.
    """
    u=np.asarray(t, float)
    a,b=shoulder
    if (not 0<a<1 or not 0<b<1 or a+b>1 or not 0<=plateau<=1 or
            not power>0 or not abs(bias)<1 or not np.isfinite([a,b,power,bias,plateau]).all()
            or not np.isfinite(u).all() or np.any((u<0)|(u>1))):
        raise ValueError("Invalid contour station or style parameters")
    cap=lambda x: np.sqrt(1.-(1.-np.clip(x,0.,1.))**2)
    g=4*u*(1.-u)
    weight=1.+bias*(2*u-1.)
    top=cap(u/a)*cap((1.-u)/b)*(plateau+(1.-plateau)*g)*weight
    if lower_skew is not None:
        if not np.isfinite(lower_skew) or abs(lower_skew)>15.:
            raise ValueError('Unstable lower extremum: move the observation off the corner')
        weight=np.exp(lower_skew*(u-.5))
    return np.stack((top,g**power*weight))


@dataclass(frozen=True)
class RecessedEye(Eye):
    """A lid cut into the facial bed. Globe depth and lid depth are independent.

    The chart here stores frontal head X,Y coordinates. basis describes the
    socket frame, not the pigment axis. mount is a neutral paint orientation;
    it never changes the direction of the gaze bone.
    """
    depth: tuple  # inner z, outer z, sag, dz/dy [, temporal increment]
    mount: tuple

    def __post_init__(self):
        if np.shape(self.depth) not in ((4,),(5,)) or not np.isfinite(self.depth).all():
            raise ValueError("Expected two depths, arch, slope and optional outer return")
        if not np.isclose(np.linalg.norm(_v(self.mount)),1.) or self.mount[2]<=0.:
            raise ValueError("A front-facing, unit paint axis is required")
        super().__post_init__()

    def surface(self, xy):
        q=np.asarray(xy,float)
        if q.shape[-1:]!=(2,) or not np.isfinite(q).all():
            raise ValueError("Expected finite frontal coordinates")
        i,o=self.corners
        t=(q[...,0]-i[0])/(o[0]-i[0])
        di,do,arch,slope=self.depth[:4]
        if len(self.depth)==5:
            slope=slope+self.depth[4]*temporal_weight(t)
        z=di+(do-di)*t+4.*arch*t*(1.-t)+slope*(q[...,1]-(i[1]+(o[1]-i[1])*t))
        return np.concatenate((q,z[...,None]),axis=-1)

    def lids(self, t, *, upper, lower, closed, power, bias, shoulder, plateau, blink=0., lower_skew=None):
        t=np.asarray(t,float)
        if (not 0<=blink<=1 or not np.isfinite([upper,lower]).all()
                or min(upper,lower)<0 or upper+lower<=0):
            raise ValueError("Invalid opening or closure")
        gains=opening_gain(t,power=power,bias=bias,shoulder=shoulder,plateau=plateau,lower_skew=lower_skew)
        i,o=self.corners
        line=(1.-t[...,None])*i+t[...,None]*o
        a,b,sag=_v(closed)
        dy=(1.-blink)*np.stack((upper*gains[0],-lower*gains[1]))
        dy+=blink*((1.-t)*a+t*b+4.*sag*t*(1.-t))
        return self.surface(line+dy[...,None]*np.array([0.,1.]))

    @classmethod
    def fit(cls, side, inner, outer, above, below, *, radius, margin,
            center, mount, closed, power, bias, shoulder, plateau, lower_skew=None, outer_return=0.):
        """Fit the two observed lid heights and two depth coefficients.

        The centre, radius, visual mount and expression remain explicit
        priors unless constrained separately. Return (eye, lid_kwargs, t).
        """
        i,o=_v(inner),_v(outer)
        p=np.stack((_v(above),_v(below)))
        if side not in (-1,1) or (o[0]-i[0])*side<=0:
            raise ValueError("Reversed canthi")
        e=_unit(side*(o-i)*[1.,0.,1.])
        v=np.array([0.,1.,0.])
        t=(p[:,0]-i[0])/(o[0]-i[0])
        if np.any((t<=0.)|(t>=1.)):
            raise ValueError("Lid sample outside the eye span")
        shape=dict(power=power,bias=bias,shoulder=shoulder,plateau=plateau)
        if lower_skew is not None:
            shape['lower_skew']=lower_skew
        gain=opening_gain(t,**shape)
        delta=p-(i+t[:,None]*(o-i))
        heights=delta[:,1]*[1.,-1.]/np.diag(gain)
        if np.any(heights<=0):
            raise ValueError("Upper / lower mark on wrong side of chord")
        # Scale the fitting problem to the eye width for a unitless rank test.
        w=abs(o[0]-i[0])
        mat=np.column_stack((4*t*(1-t),delta[:,1]/w))
        if np.linalg.cond(mat)>1.e5:
            raise ValueError("Unstable depth fit: add well-spaced lid samples")
        # The extra return is a specified prior; two heights alone cannot
        # identify a third depth coefficient. It rolls the outer lower lid
        # back under the hood without shifting either corner or the globe.
        dz=delta[:,2]-outer_return*temporal_weight(t)*delta[:,1]
        sag,slope=np.linalg.solve(mat,dz/w)
        depth=(i[2],o[2],sag*w,slope)+((outer_return,) if outer_return else ())
        eye=cls(side,center,radius,margin,np.column_stack((e,v,np.cross(e,v))),
                np.stack((i[:2],o[:2])),depth,_unit(mount))
        lids=dict(upper=float(heights[0]),lower=float(heights[1]),closed=closed,**shape)
        return eye,lids,t


def painted_basis(eye, direction):
    """Turn a neutral albedo chart with a gaze rotation, not a mirrored offset."""
    mounted=iris_frame(eye.mount) if isinstance(eye,RecessedEye) else np.eye(3)
    return iris_frame(direction)@mounted
