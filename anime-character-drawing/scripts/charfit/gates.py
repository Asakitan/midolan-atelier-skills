"""A measured, registered pair of orthographic setting views. Unit=front px.

No mesh, subject constants or file paths. Input points retain their original
pixel centres. Hidden areas must be supplied as design priors, not clicks.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .eyes import RecessedEye, stationary_skew


@dataclass(frozen=True)
class Axes:
    u0: float
    v0: float
    side_u0: float
    side_v0: float
    spacing: float

    def __post_init__(self):
        if self.spacing<=0 or not np.isfinite(list(asdict(self).values())).all():
            raise ValueError('Set finite axes and positive neutral eye spacing')

    @classmethod
    def from_marks(cls,front_pair,side_eye,depth_zero,front_floor,side_floor):
        """Match the eye and sole in equal least squares. Face and body stay rigid."""
        pair=np.asarray(front_pair,float)
        u,v=pair.mean(0)
        if pair.shape!=(2,2) or pair[1,0]<=pair[0,0]:
            raise ValueError('Use anatomical right then left on a non-reversed sheet')
        dy=.5*((side_eye[1]-v)+(side_floor-front_floor))
        return cls(u,v,depth_zero,v+dy,np.linalg.norm(pair[1]-pair[0]))

    def front(self,xy):
        return (np.asarray(xy,float)-[self.u0,self.v0])*[1.,-1.]

    def profile(self,xy):
        """Returns (depth Z, height Y) for a nose-left -90° projection."""
        return [self.side_u0,self.side_v0]-np.asarray(xy,float)

    def solid(self,uvs):
        """Chart (front u, front v, profile u) to (+right,+up,+front)."""
        return (np.asarray(uvs,float)-[self.u0,self.v0,self.side_u0])*[1.,-1.,-1.]


def jaw_width(left,right):
    """Combine two observed monotone jaw segments *only where both exist*.

    Input points are (X,Y) in the registered chart. Returns (Y,halfwidth)
    from the chin upwards. Positive and negative sides remain in the source;
    this is an explicitly symmetric low-dimensional estimate.
    """
    from scipy.interpolate import PchipInterpolator
    a,b=[np.asarray(p,float)[::-1] for p in (left,right)]
    if any(len(p)<3 or np.any(np.diff(p[:,1])<=0) for p in (a,b)):
        raise ValueError('Use ordered mandible segments, no hair or turning backs')
    y=np.unique(np.r_[a[:,1],b[:,1]])
    y=y[(y>=max(a[0,1],b[0,1])) & (y<=min(a[-1,1],b[-1,1]))]
    if len(y)<3:
        raise ValueError('No common jaw stations')
    lo,hi=[PchipInterpolator(p[:,1],p[:,0])(y) for p in (a,b)]
    w=.5*(hi-lo)
    if np.any(w<-1.e-7) or np.any(np.diff(w)<=0):
        raise ValueError('Conflicting face sides; inspect the silhouette')
    return np.c_[y,w]


def latitudes(width,depth,heights):
    """PCHIP rows (Y,half-X,Z at max X,Z anterior,Z posterior,nose lift,falloff).

    Depth input has all these fields except half-X. The nose lift above the
    underlying face can be negative in a designed depression. The requested
    stations, including orbital window edges, are preserved exactly.
    """
    from scipy.interpolate import PchipInterpolator
    a,b=np.asarray(width,float),np.asarray(depth,float)
    y=np.asarray(heights,float)
    if (a.shape[1]!=2 or b.shape[1]!=6 or y.ndim!=1 or len(y)<3 or np.any(np.diff(y)<=0)):
        raise ValueError('Use ordered support tables and explicit increasing Y levels')
    w=PchipInterpolator(a[:,0],a[:,1],extrapolate=False)(y)
    d=PchipInterpolator(b[:,0],b[:,1:],extrapolate=False)(y)
    out=np.c_[y,w,d]
    s,f,r,h,rho=d.T
    if (not np.isfinite(out).all() or np.any(w<=0.) or np.any(rho<=0.) or
            np.any(f-s<=0.) or np.any(s-r<=0.) or np.any(f+h<=s)):
        raise ValueError('Missing bounds or inverted station: need front > split > back')
    return out


def front_depth(sections,x,y):
    """Anterior surface. The central crest has zero value and slope at the widest rail."""
    levels,w,split,front,back,height,sigma=np.asarray(sections).T
    if np.min(y)<levels[0] or np.max(y)>levels[-1]:
        raise ValueError('Requested height outside the chart')
    w,s,f,a,r=[np.interp(y,levels,v) for v in (w,split,front,height,sigma)]
    h=1.-(x/w)**2
    if np.min(h)<-1.e-7:
        raise ValueError('Requested width outside the chart')
    q=np.sqrt(np.maximum(h,0.))
    return s+q*(f-s)+a*q**3*np.exp(-.5*(x/r)**2)


def surface(sections,columns):
    if columns<12 or columns%4:
        raise ValueError('Provide enough columns including the four quadrant rails')
    v,w,s,f,b,h,r=np.asarray(sections,float).T
    a=np.arange(columns)*2*np.pi/columns
    x=w[:,None]*np.sin(a)
    y=np.broadcast_to(v[:,None],x.shape)
    z=front_depth(sections,x,y)
    rear=np.cos(a)<0.
    z[:,rear]=s[:,None]+np.cos(a[rear])*(s-b)[:,None]
    return np.stack([x,y,z],axis=-1)


def aperture(side,centre,rims,*,radius,iris,pupil,clearance,paint_tilt_deg,
             bend,slope,shape,close,relief=0.):
    """Recover the mounting centre from a *chord centre*, not the corneal pole.

    centre = [X,Y,Z] of the pigment plane centre, or the axial surface mark
    if relief above the plane is explicitly supplied. It is a proxy when
    measured from visible colour. Rims are [inner XYZ, outer XYZ, top XY,
    bottom XY]. Lift lengths are U; slope is dz/dy, not an angle.
    """
    if not 0<pupil<iris<radius:
        raise ValueError('Check physical pigment sizes')
    a=np.radians(paint_tilt_deg)
    n=np.array([side*np.sin(a),0.,np.cos(a)])
    chord=np.sqrt(radius**2-iris**2)
    if not 0.<=relief<=radius-chord:
        raise ValueError('Axial relief must lie inside the original support sphere')
    C=np.asarray(centre,float)-(chord+relief)*n
    if C[0]*side<=radius+clearance:
        raise ValueError('Orbit would cross the central plane')
    i,o=np.asarray(rims[:2],float)
    def lifted(point):
        x,y=point
        t=(x-i[0])/(o[0]-i[0])
        p=(1.-t)*i+t*o
        return [x,y,p[2]+bend*4.*t*(1.-t)+slope*(y-p[1])]
    top,low=map(lifted,rims[2:])
    t=(low[0]-i[0])/(o[0]-i[0])
    lag=stationary_skew(t,o[1]-i[1],i[1]*(1.-t)+o[1]*t-low[1],shape['power'])
    eye,lids,_=RecessedEye.fit(side,i,o,top,low,radius=radius,
        margin=clearance,center=C,mount=n,closed=close,lower_skew=lag,**shape)
    return dict(mode='recess',globe=asdict(eye),lids=lids,iris=iris,pupil=pupil)


def fair_width(y,w,*,uncertainty,turn):
    """Smooth in the sketch's own vertical coordinate, not by row index.

    Constrain the slope of a convex chin-to-cheek run to not increase.
    'turn' is an adjacent-slope soft scale. Pin both end supports explicitly.
    Do NOT span a designed inflection. This is a fit prior, not evidence.
    """
    from scipy.optimize import minimize,LinearConstraint
    y,w=np.asarray(y,float),np.asarray(w,float)
    if (y.ndim!=1 or y.shape!=w.shape or len(w)<4 or not np.isfinite([y,w]).all()
            or np.any(np.diff(y)<=0) or np.any(w<=0.) or w[-1]<=w[0] or
            not np.isfinite(turn) or turn<=0.):
        raise ValueError('Supply a monotone station chart from narrow chin toward cheek')
    sigma=np.broadcast_to(np.asarray(uncertainty,float),w.shape)
    if np.any(sigma<=0.) or not np.isfinite(sigma).all():
        raise ValueError('Give positive read radii or declared prior widths')
    slopes=np.diff(np.eye(len(y)),axis=0)/np.diff(y)[:,None]
    diff=np.diff(slopes,axis=0)
    C=diff.T@diff/turn**2
    def cost(x):
        return np.sum(((x-w)/sigma)**2)+x@C@x
    def grad(x):
        return 2*((x-w)/sigma**2+C@x)
    fix=LinearConstraint(np.eye(len(y))[[0,-1]],w[[0,-1]],w[[0,-1]])
    monotone=LinearConstraint(np.vstack([slopes,-diff]),0.,np.inf)
    ans=minimize(cost,w.copy(),jac=grad,constraints=[fix,monotone],
                 method='SLSQP',options={'ftol':1.e-9,'maxiter':400})
    if not ans.success or (diff@ans.x).max()>1.e-6:
        raise ValueError('Recheck taper allowance: '+ans.message)
    return ans.x
