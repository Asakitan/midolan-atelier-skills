"""Orthographic registration from one bilateral chord and one midline mark.

Right-handed, Y up on the model; Y down on paper. All lengths on the model
are expressed in *physical* chord lengths. Screen positions can be in pixels
or normalized coordinates, as long as both axes use the same unit.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera


@dataclass(frozen=True)
class Sight:
    centre: np.ndarray
    basis: np.ndarray
    span: float

    @classmethod
    def between(cls, left, right):
        """Screen-left to screen-right. Do not feed a mirrored scan unchecked."""
        a,b=np.asarray([left,right],float)
        length=float(np.linalg.norm(b-a))
        if a.shape!=(2,) or not np.isfinite([a,b]).all() or length<=0:
            raise ValueError('Two distinct finite screen locations are required')
        x,y=(b-a)/length
        return cls(.5*(a+b),np.array([[x,y],[-y,x]]),length)

    def local(self, xy):
        return (np.asarray(xy)-self.centre)@self.basis.T/self.span

    def pair(self, left, right):
        """Invariant half-span, off-axis mismatch and common shift, in projected D."""
        a,b=self.local([left,right])
        return dict(half_span=float((b[0]-a[0])*.5),vertical_difference=float(b[1]-a[1]),
                    midpoint=((a+b)*.5).tolist())

    def pose(self, alpha, beta):
        """Radians in the ocular frame -> [tx,ty,scale,yaw,pitch,roll] degrees."""
        if max(abs(alpha),abs(beta))>=np.pi/2:
            raise ValueError('This chart excludes profile and back views')
        sa,ca,sb,cb=np.sin(alpha),np.cos(alpha),np.sin(beta),np.cos(beta)
        yaw=np.arctan2(sa,ca*cb)
        pitch=np.arcsin(ca*sb)
        roll=np.arctan2(*self.basis[0,::-1])+np.arctan2(np.sin(pitch)*np.sin(yaw),np.cos(yaw))
        return np.r_[self.centre,self.span/ca,np.rad2deg([yaw,pitch,roll])]

    def solve(self, mark, drop, depth):
        """Exact front branch, fixed midline (0,-drop,depth) and forward relief.

        A three-mark exact fit has zero redundancy. Return the angles, NOT
        a confidence claim. An elevated or indistinct tint can be unstable.
        """
        u,v=self.local(mark)
        c=drop*drop+depth*depth
        if depth<=0 or not np.isfinite([u,v,c]).all():
            raise ValueError('Use a finite mark in front of the landmark chord')
        b=c-u*u-v*v
        disc=np.hypot(b,2.*np.sqrt(c)*u)
        if abs(u)<1.e-10:
            if abs(v)>=np.sqrt(c):
                raise ValueError('No unique forward solution for the centred mark')
            alpha=0.
        else:
            tan2=2.*u*u/(b+disc) if b>=0 else (disc-b)/(2.*c)
            alpha=np.arctan(np.copysign(np.sqrt(tan2),u))
        h=v*np.cos(alpha)
        beta=np.arcsin(np.clip(h/np.sqrt(c),-1.,1.))-np.arctan2(drop,depth)
        return np.array([alpha,beta])

    def register(self, mark, drop, depth, *, deviation, tilt_prior, scale_prior):
        """Only the declared control triplet enters this fit.

        Estimate the two residual angles. The chord is exact, the midline
        mark is weak. Priors are in degrees and relative scale, not pixels.
        Return both the prior-free solution and the regularized solution.
        """
        sig=np.deg2rad(np.asarray(tilt_prior,float))
        if (sig.shape!=(2,) or min(sig)<=0 or deviation<=0 or scale_prior<=0 or
                not np.isfinite([*sig,deviation,scale_prior]).all()):
            raise ValueError('Use positive finite angle, reading and scale spreads')
        uv=self.local(mark)
        def residual(x):
            delta=(ocular([0.,-drop,depth],*x)-uv)*self.span/deviation
            return np.r_[delta,x/sig,(1./np.cos(x[0])-1.)/scale_prior]
        start=self.solve(mark,drop,depth)
        lim=np.deg2rad([78.,70.])
        res=least_squares(residual,np.clip(start,-lim,lim),bounds=(-lim,lim))
        if not res.success:
            raise ValueError(res.message)
        return dict(pose=self.pose(*res.x).tolist(),angles_deg=np.rad2deg(res.x).tolist(),
                    exact_pose=self.pose(*start).tolist(),control_sigma=res.fun[:2].tolist(),
                    at_bound=res.active_mask.tolist())

    def sensitivity(self, mark, drop, depth, *, delta_mark, delta_drop, delta_depth):
        """One-factor finite perturbations. Not a covariance or coverage interval."""
        grid=[]
        for i,field in enumerate(('along','down','drop','depth')):
            for sign in (-1.,1.):
                m=np.array(mark,float)
                if i<2:
                    m+=sign*delta_mark*self.basis[i]
                a=drop+(i==2)*sign*delta_drop
                z=depth+(i==3)*sign*delta_depth
                angles=self.solve(m,a,z)
                grid.append(dict(change=field,sign=sign,pose=self.pose(*angles).tolist()))
        return grid


def ocular(xyz,alpha,beta):
    """Project in the normalized chord frame, NOT an extra screen warp."""
    x,y,z=np.moveaxis(np.asarray(xyz,float),-1,0)
    c,s=np.cos(beta),np.sin(beta)
    return np.stack((x+np.tan(alpha)*(z*c+y*s),(z*s-y*c)/np.cos(alpha)),axis=-1)


def check_pose(chord, xyz, alpha, beta):
    """Compare the closed form with an ordinary calibrated 3D rotation."""
    a,b,s,y,p,r=chord.pose(alpha,beta)
    pred=Camera(s,(a,b),y,p,r).project(xyz)
    return float(np.max(abs(chord.local(pred)-ocular(xyz,alpha,beta))))


def read_band(view,feature):
    """Upper bound in the complex, aligned chord chart. Radii are Euclidean.

    If raw click positions may move inside discs, the transformed mark is
    no farther from its nominal value than this conservative bound. A square
    Cartesian error box must be circumscribed by a disc first.
    """
    m=view['marks']
    l,r=m['pupil.R'],m['pupil.L']
    chart=Sight.between(l[0],r[0])
    v,sd,_=m[feature]
    q=chart.local(v)
    den=chart.span-l[1]-r[1]
    if den<=0.:
        raise ValueError('The control intervals allow a collapsed chord')
    radius=(sd+np.hypot(.5-q[0],q[1])*l[1]+np.hypot(.5+q[0],q[1])*r[1])/den
    return q,float(radius)


def _product(low,high,other_low,other_high):
    corners=[a*b for a in (low,high) for b in (other_low,other_high)]
    return np.minimum.reduce(corners),np.maximum.reduce(corners)


def _cos_alpha(radius2,u,v):
    # s=cos²(alpha) in [0,1]; R² = u² s/(1-s) + v² s.
    a=radius2+u*u+v*v
    disc=np.maximum(0.,a*a-4.*v*v*radius2)
    return np.sqrt(np.minimum(1.,2.*radius2/(a+np.sqrt(disc))))


def _boxes(view,nose_h,nose_z,chin_z,*,divisions,grid,extra):
    indices=np.indices((divisions,)*3).reshape(3,-1)
    def bounds(g,i):
        a,b=g
        e=np.linspace(a,b,divisions+1)
        return e[i],e[i+1]
    h0,h1=bounds(nose_h,indices[0])
    z0,z1=bounds(nose_z,indices[1])
    d0,d1=bounds(chin_z,indices[2])
    r0=h0*h0+z0*z0
    r1=h1*h1+z1*z1
    (u,v),e=read_band(view,'nose')
    (x,y),f=read_band(view,'chin')
    f+=extra
    if min(v-e,y-f)<=0.:
        raise ValueError('Need both marks strictly below the pupil chord')
    lo=np.full_like(h0,np.inf)
    hi=-lo.copy()
    # Sweep the whole control uncertainty disc, not only its centre.
    lin=np.linspace(-e,e,grid+1)
    boxes=list(zip(lin[:-1],lin[1:]))
    for a0,a1 in boxes:
        for dv0,dv1 in boxes:
            if max(0.,a0,-a1)**2+max(0.,dv0,-dv1)**2>e**2+1.e-12:
                continue
            m0,m1=u+a0,u+a1
            u0,u1=max(0.,m0,-m1),max(abs(m0),abs(m1))
            v0,v1=v+dv0,v+dv1
            c0=_cos_alpha(r0,u1,v1)
            c1=_cos_alpha(r1,u0,v0)
            b0=np.arcsin(np.minimum(1.,v0*c0/np.sqrt(r1)))-np.arctan2(h1,z0)
            b1=np.arcsin(np.minimum(1.,v1*c1/np.sqrt(r0)))-np.arctan2(h0,z1)
            s0,s1=np.sin(b0),np.sin(b1)
            cm=np.minimum(np.cos(b0),np.cos(b1))
            cM=np.where((b0<=0.)&(b1>=0.),1.,np.maximum(np.cos(b0),np.cos(b1)))
            if np.min(cm)<=1.e-8:
                raise ValueError('Pitch beyond the visible front branch')
            ds0,ds1=_product(d0,d1,s0,s1)
            low,high=_product((y-f)*c0-ds1,(y+f)*c1-ds0,1./cM,1./cm)
            # u_C = tan(alpha)/cos(beta) * (z_C - v_C cos(alpha) sin(beta)).
            ta=np.sqrt(np.maximum(0.,1.-c0*c0))/c0
            tb=np.sqrt(np.maximum(0.,1.-c1*c1))/c1
            t0,t1=(tb,ta) if m0>0 else ((-ta,-tb) if m1<0 else (-ta,ta))
            p0,p1=_product(t0,t1,1./cM,1./cm)
            a,b=_product((y-f)*c0,(y+f)*c1,s0,s1)
            l,h=_product(p0,p1,d0-b,d1-a)
            use=(l<=x+f+1.e-9)&(h>=x-f-1.e-9)
            lo[use]=np.minimum(lo[use],low[use])
            hi[use]=np.maximum(hi[use],high[use])
    return lo,hi


def common_drop(views, nose_h, nose_z, chin_z, *, divisions=17, grid=9, extra=0., pairwise=False):
    """Necessary condition for a shared rigid midline; not an existence proof.

    Unknowns in D: nose drop, its relief and the chin Z, each with a supplied
    [low,high] range. Assume neutral bilateral crosses, front branch, rigid
    nose proxy and chin below their chord. Extra is additional chin tolerance
    in projected chord units. Cells covering uncertain ink locations are NOT
    single point samples: all values in each cell are bounded. With pairwise
    enabled also record every pair, not only the most separated example.
    """
    ranges=np.array([nose_h,nose_z,chin_z],float)
    if (len(views)<2 or ranges.shape!=(3,2) or np.any(ranges[:,0]>ranges[:,1]) or
            not np.isfinite(ranges).all() or np.min(ranges[:2])<=0. or
            not isinstance(divisions,int) or divisions<1 or not isinstance(grid,int) or grid<1 or
            not np.isfinite(extra) or extra<0.):
        raise ValueError('Check observations, physical intervals, grids and tolerance')
    out=[_boxes(v,*ranges,divisions=divisions,grid=grid,extra=extra) for v in views]
    if pairwise:
        from itertools import combinations
        return [_intersect([views[i],views[j]],[out[i],out[j]],ranges,divisions,grid,extra)
                for i,j in combinations(range(len(views)),2)]
    return _intersect(views,out,ranges,divisions,grid,extra)


def _intersect(views,out,ranges,divisions,grid,extra):
    low,high=np.array(out).transpose((1,0,2))
    valid=np.isfinite(low).all(0)&np.isfinite(high).all(0)
    gap=low[:,valid].max(0)-high[:,valid].min(0)
    return dict(views=[v['id'] for v in views],divisions=divisions,grid=grid,
                domains=ranges.tolist(),extra_chin_D=extra,boxes=divisions**3,
                possible_depth_boxes=len(gap),not_excluded=int((gap<=1.e-9).sum()),
                minimum_height_gap_D=float(gap.min()) if len(gap) else None,
                excluded=bool(not len(gap) or np.min(gap)>1.e-9),
                scope='Numerical enclosure under stated priors, not formal interval arithmetic.')
