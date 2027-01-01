"""Orthographic horizontal ink chords in an upright coloured eye.

The reported mark is the centre of an emblem on the pigment surface, not the
centre of the limbus. This is a design estimator, not a visibility test.
"""
import numpy as np


def fit_chords(rows, *, radius, relief, yaw_interval):
    """rows = (signed yaw toward that temple, dy, left, right, reading sd).

    All lengths in one chart. Reflect measurement columns into outward-positive
    coordinates *only for fitting the neutral shape*. Never mirror gaze.
    Compare a spherical cap to an iris seat with independently measured relief.
    """
    from scipy.optimize import least_squares
    a=np.asarray(rows,float)
    if (a.ndim!=2 or a.shape[1]!=5 or len(a)<3 or not np.isfinite(a).all()
            or np.any(a[:,3]<=a[:,2]) or np.any(a[:,4]<=0)
            or not 0<relief<radius or len(np.unique(a[:,0]))<2):
        raise ValueError('Need at least two distinct registered near/frontal/oblique angles')
    yaw,y,x0,x1,sigma=a.T
    def candidate(curved):
        def evaluate(par):
            ri,tilt=par
            theta=np.radians(yaw+tilt)
            r=np.sqrt(radius**2-y*y)
            L=np.sqrt(radius**2-ri*ri)
            k=1. if curved else min(1.,relief/(radius-L))
            # Local cap: Z = L + k (sqrt(R²-y²-X²) - L).
            # z>=L only; a negative view dot product sees the back.
            half=np.arccos(np.clip(L/r,-1.,1.))
            # Projected X at longitude t is r*(cos(theta)sin t +
            # k*sin(theta)cos t), plus a common translation.
            alpha=np.arctan2(k*np.sin(theta),np.cos(theta))
            s=np.hypot(np.cos(theta),k*np.sin(theta))
            def support(sign):
                t=np.clip(sign*np.pi/2-alpha,-half,half)
                return r*s*np.sin(t+alpha)-k*radius*np.sin(theta)
            return np.c_[support(-1),support(1)]
        if np.max(np.abs(yaw[:,None]+yaw_interval))>=90:
            raise ValueError('This limb hypothesis assumes visible anterior ink')
        def cost(x):
            return ((evaluate(x)-a[:,2:4])/sigma[:,None]).ravel()
        rmin=max(np.max(abs(y))+.001*radius,.2*radius)
        rmax=.95*radius
        if rmin>=rmax:
            raise ValueError('Sampled row lies beyond the pigment latitude')
        result=least_squares(cost,[.5*(rmin+rmax),np.mean(yaw_interval)],
                             bounds=([rmin,yaw_interval[0]],[rmax,yaw_interval[1]]))
        if not result.success:
            raise ValueError(result.message)
        pred=evaluate(result.x)
        ri,tilt=result.x
        L=np.sqrt(radius**2-ri**2)
        return dict(ri=ri,mount=tilt,sag=radius-L if curved else min(relief,radius-L),
                    rms=float(np.sqrt(np.mean((pred-a[:,2:4])**2))),measured=a,
                    singular_values=np.linalg.svd(result.jac,compute_uv=False),predicted=pred)
    return dict(sphere=candidate(True),seat=candidate(False))
