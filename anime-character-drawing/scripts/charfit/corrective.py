"""A bounded diagnostic on an actual mesh, independent of file names or actors.

+X viewer right, +Y up, +Z near. All inputs in the same local length unit.
This is an experimental deformation, not a licence to fit held silhouettes.
"""
from dataclasses import dataclass
import numpy as np
from .camera import Camera, rotation


def ease(t):
    u=np.clip(t,0.,1.)
    return u*u*(3.-2.*u)


def turn_gain(yaw,pitch):
    """Degrees in, even scalar out. Anchored at front and both profiles."""
    a,b=np.radians([yaw,pitch])
    return (np.sin(2.*a)*np.cos(b))**2


@dataclass(frozen=True)
class Jaw:
    pivot_yz: tuple
    down_range: tuple            # positive downward, from locked eye to free chin
    anterior_range: tuple        # +Z; through-neck is not a valid jaw control
    max_open_radians: float

    def apply(self,p,drive):
        points=np.asarray(p,float)
        a,b=self.down_range
        m,n=self.anterior_range
        if not (0.<=drive<=1. and a<b and m<n and 0.<=self.max_open_radians<np.pi/2):
            raise ValueError('Require increasing supports, a bounded opening, and drive in [0,1]')
        weight=ease((-points[...,1]-a)/(b-a))*ease((points[...,2]-m)/(n-m))
        M=rotation(pitch=np.degrees(self.max_open_radians*ease(drive)))
        x=points-np.r_[0.,self.pivot_yz]
        return points+weight[...,None]*(x@(M-np.eye(3)).T)


def registered_pose(pair,pixels,anchors,*,bounds,prior,angle_window):
    """A gauge from the two projected centres, then a two-angle least squares.

    pair [2,3] and pixels [2,2] are corresponding centres, not score points.
    anchors = [(position,observation,sigma_px), ...]. bounds = (lower,upper),
    prior = (means,spreads) for yaw and pitch in degrees. Roll is determined
    by the eye line, not a separately fitted shear. Reject this fit if outside
    angle_window of the observed chord. A low residual cannot identify depth.
    """
    from scipy.optimize import least_squares
    a,b=np.asarray(pair,float)
    l,r=np.asarray(pixels,float)
    if not anchors or np.linalg.norm(r-l)<=0.:
        raise ValueError('Need a pupil chord and at least one independent pose hint')
    def angle(v):
        return np.degrees(np.arctan2(v[1],v[0]))
    chord=angle(r-l)
    def camera(z):
        v=rotation(*z)@(b-a)
        v=v[:2]*[1.,-1.]
        if np.linalg.norm(v)<=1.e-8*np.linalg.norm(b-a):
            raise ValueError('Collapsed centre separation')
        roll=chord-angle(v)
        scale=np.linalg.norm(r-l)/np.linalg.norm(v)
        offset=(l+r)*.5-Camera(scale,(0.,0.),*z,roll).project((a+b)*.5)
        return Camera(scale,tuple(offset),*z,roll)
    def loss(z):
        cam=camera(z)
        return np.concatenate([(cam.project(pt)-obs)/sig for pt,obs,sig in anchors]+
                              [(z-prior[0])/prior[1]])
    fit=least_squares(loss,prior[0],bounds=bounds)
    cam=camera(fit.x)
    if not fit.success or abs(cam.roll-chord)>angle_window:
        raise ValueError('No feasible pose under locked registration controls')
    return cam,dict(signed_residual=fit.fun[:-2],prior_residual=fit.fun[-2:],
                    sensitivity=np.linalg.svd(fit.jac[:-2],compute_uv=False),
                    angle_bound=fit.active_mask)


def common_floor(views):
    """Lower bound for contradicting views of one fixed landmark.

    Each entry: (orthographic Camera, observed 2D, click radius px).
    In the common measured direction w perpendicular to both camera axes,
    any two 3D explanations must differ by at least the disjoint interval
    gap, measured in shared object units. Not a pose-independent bound.
    """
    v,q=views
    a,b=v[0].R[2],q[0].R[2]
    axis=np.cross(a,b)
    n=np.linalg.norm(axis)
    if n<1e-8 or any(c.distance is not None for c,_,_ in views):
        raise ValueError('Choose two nonparallel calibrated orthographic gates')
    axis/=n
    def interval(camera,xy,sigma):
        origin,_=camera.ray(xy)
        return origin@axis+np.array([-sigma,sigma])/camera.scale
    i,j=[interval(*e) for e in views]
    return dict(axis=axis,bands=[i,j],gap=max(0.,j[0]-i[1],i[0]-j[1]))
