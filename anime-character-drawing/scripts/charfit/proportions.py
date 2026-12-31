"""Same-scale body controls with censored observations and explicit priors (U)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


def estimate_rail(stations, seed, observations, *, uncertainty, bend, limits=None):
    """Fit one scalar control to (station, lower, upper, sigma) rows.

    Limit equality represents a point. None at ONE end is a bound. Missing
    observations are omitted. Residuals of slopes are divided by a dimensionless
    turning scale. The working spline is not a claim about anatomy under clothes.
    """
    y,prior=np.asarray(stations,float),np.asarray(seed,float)
    sigma=np.broadcast_to(uncertainty,y.shape)
    if (y.ndim!=1 or len(y)<3 or prior.shape!=y.shape or not np.all(np.diff(y)>0)
            or not np.isfinite([*y,*prior,*sigma,bend]).all() or min(sigma)<=0 or bend<=0):
        raise ValueError('Expected increasing stations and finite controls in U')
    rows=np.array([[at,-np.inf if a is None else a,np.inf if b is None else b,s]
                   for at,a,b,s in observations],float)
    if (not len(rows) or np.isnan(rows).any() or np.any(rows[:,1]>rows[:,2])
            or np.any(~np.isfinite(rows[:,1:3]).any(axis=1))
            or rows[:,0].min()<y[0] or rows[:,0].max()>y[-1]
            or not np.isfinite(rows[:,3]).all() or min(rows[:,3])<=0):
        raise ValueError('Supply observed points or intervals inside the station domain')
    def error(values):
        at,lo,hi,s=rows.T
        z=PchipInterpolator(y,values)(at)
        return (z-np.clip(z,lo,hi))/s
    def residual(z):
        turn=np.diff(np.arctan(np.diff(z)/np.diff(y)))
        return np.r_[error(z),(z-prior)/sigma,turn/bend]
    result=least_squares(residual,prior,loss='soft_l1',
                         bounds=(-np.inf,np.inf) if limits is None else limits)
    if not result.success:
        raise ValueError('Failed rail fit: '+result.message)
    return result.x,dict(before_sigma=error(prior).tolist(),after_sigma=error(result.x).tolist())


def segment_bounds(a,b):
    """Euclidean range under independent axis-aligned endpoint boxes; not a CI."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if (a.shape!=(3,2) or b.shape!=(3,2) or not np.isfinite([a,b]).all()
            or (a[:,0]>a[:,1]).any() or (b[:,0]>b[:,1]).any()):
        raise ValueError('Each of three axes needs a finite ordered pair')
    near=np.maximum(0.,np.maximum(a[:,0]-b[:,1],b[:,0]-a[:,1]))
    far=np.maximum(abs(a[:,1]-b[:,0]),abs(a[:,0]-b[:,1]))
    return [float(np.linalg.norm(p)) for p in (near,far)]


def proportions(joints,boxes,segments,*,floor,crown,chin,inset,ruler):
    """All ordinate measurements in this function increase down the calibrated sheet."""
    if (not np.isfinite([floor,crown,chin,*inset,ruler]).all()
            or not crown<=crown+inset[0]<=crown+inset[1]<chin<floor or ruler<=0):
        raise ValueError('Check crown, anatomical inset range, chin, floor and ruler')
    required=set(v for seg in segments.values() for v in seg)
    lengths,places={},{}
    for k in sorted(required):
        point=np.asarray(joints[k],float)
        lo,hi=np.asarray(boxes[k],float).T
        if point.shape!=(3,) or not np.all((lo<=point)&(point<=hi)):
            raise ValueError(k+': working joint outside its declared box')
        places[k]=dict(height=floor-point[1],range_u=[floor-hi[1],floor-lo[1]],
                       height_over_ruler=(floor-point[1])/ruler)
    for k,(a,b) in segments.items():
        d=np.asarray(joints[b],float)-joints[a]
        norm=float(np.linalg.norm(d))
        lo,hi=segment_bounds(boxes[a],boxes[b])
        lengths[k]=dict(candidate_u=norm,range_u=[lo,hi],candidate_over_ruler=norm/ruler,
                        projected_front_u=np.linalg.norm(d[:2]),projected_side_u=np.linalg.norm(d[1:]))
    return dict(ruler=ruler,with_hair=(floor-crown)/(chin-crown),bare_head_count_range=[
                (floor-crown-d)/(chin-crown-d) for d in inset],
                bare_stature_range_u=[floor-crown-d for d in inset[::-1]],
                segments=lengths,places=places,assumptions='Independent bounded stations, not a confidence interval')


def register_heights(base,other,anchors):
    """One positive similarity in image height. Do not fit each body part separately."""
    def values(data):
        return np.array([data[k] for k in anchors],float)
    x,y=values(base),values(other)
    if len(x)<2 or not np.ptp(x)>0 or not np.isfinite([x,y]).all():
        raise ValueError('Supply at least two separated, visible height controls')
    s=float((x-x.mean())@(y-y.mean())/((x-x.mean())@(x-x.mean())))
    if s<=0:
        raise ValueError('Inconsistent up/down convention')
    b=float(y.mean()-s*x.mean())
    return dict(scale=s,shift=b,anchors=list(anchors),held_residuals_px={
        k:float(s*base[k]+b-v) for k,v in other.items()
        if k in base and k not in anchors and v is not None and base[k] is not None})
