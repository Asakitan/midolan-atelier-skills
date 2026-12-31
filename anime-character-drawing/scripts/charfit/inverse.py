"""Staged robust inverse drawing. Observations are 2D, never camera-space XYZ.

A character adapter supplies (1) a dictionary of physical or design parameters
with priors and bounds, (2) make(params) -> state with .draw(view, Camera)
returning named landmarks and candidate contours, and .regularize(). The solver
knows nothing about a character, mesh, palette, bone names or body proportions.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera
from .traces import project


def camera(p):
    """Image coordinates in the units of observations: tx,ty,s,yaw,pitch,roll[,D]."""
    a,b,s,*rest=p
    return Camera(float(s),(a,b),*rest)


def mark_error(view,predicted,*,registration=False):
    residual=[]
    for key,(xy,sd,kind) in view['marks'].items():
        if registration and key not in view['register']:
            continue
        delta=(predicted[key]-np.asarray(xy))/sd
        # Some strokes are tangential sliding contacts rather than 2D points.
        if kind in ('neck_width','disk_extent'):
            delta=delta[:1]
        if kind in ('height','hair_limit'):
            delta=delta[1:]
        residual.extend(delta)
    return residual


def outline_error(line,pred):
    """Normal proximity, endpoint distance or a one-sided visible-skin bound."""
    p=np.asarray(line['xy'])
    if line.get('kind')=='skin_minimum':
        q=np.asarray(pred)
        # A lock hides an unknown true contour. Penalize only if the face
        # ends BEFORE the observed skin. Input was oriented toward +X.
        order=np.argsort(q[:,1])
        v=np.interp(p[:,1],q[order,1],q[order,0])
        return np.maximum(p[:,0]-v,0.)
    hit=project(p,pred)
    return np.where(hit.endpoint,hit.distance_px,hit.signed_px)


def observation_residual(view,state,pose):
    """Data terms before applying the robust loss. No design priors."""
    marks,curves=state.draw(view,camera(pose))
    terms=mark_error(view,marks)
    for key,obs in view['traces'].items():
        distance=outline_error(obs,curves[key])
        # Dense clicks are correlated. Give each arc an effective count.
        gain=np.sqrt(obs.get('effective',min(len(distance),8))/len(distance))
        terms.extend(gain*distance/obs['sigma'])
    return np.asarray(terms)


def report_view(view,state,pose):
    """Distances in original px and fractions of the registered view ruler."""
    cam=camera(pose)
    pred,curves=state.draw(view,cam)
    scale=view['ruler_px']
    marks,segments,observed,visible={},{},[],[]
    for k,(xy,sd,kind) in view['marks'].items():
        d=pred[k]-xy
        delta=mark_error(dict(marks={k:(xy,1.,kind)}),pred)
        e=float(np.linalg.norm(delta))
        marks[k]=dict(xy=np.asarray(pred[k]).tolist(),d_px=(scale*d).tolist(),
                      norm=e,err_px=scale*e,r_sigma=e/sd,used_for_pose=k in view['register'])
        if k not in view['register']:
            observed.append(e)
    for name,curve in view['traces'].items():
        d=outline_error(curve,curves[name])
        segments[name]=dict(n=len(d),p95=float(np.percentile(abs(d),95)),
                            p95_px=float(np.percentile(abs(d),95)*scale),
                            mean_signed_px=float(d.mean()*scale),peak_px=float(abs(d).max()*scale))
        if curve['kind']=='skin':
            visible.extend(abs(d))
    rms=float(np.sqrt(np.mean(np.square(observed)))) if observed else None
    p95=float(np.percentile(visible,95)) if visible else None
    return dict(pose=np.asarray(pose).tolist(),marks=marks,segments=segments,
                score_count=len(observed),mark_rms=rms,mark_rms_px=None if rms is None else scale*rms,
                skin_p95=p95,skin_p95_px=None if p95 is None else scale*p95)


@dataclass
class Stage:
    name:str
    parameters:dict
    cameras:dict
    evaluations:int
    cost:float
    gradient:float
    termination:str


class Inverse:
    """Bounded least squares with block updates, robust loss and held-out cameras.

    Partition test points *before* fitting. Pose-only registration may consume
    their designated control subset, not the marks whose error is to be tested.
    """
    def __init__(self,views,priors,make):
        self.make=make
        self.priors=priors
        self.params={k:float(v[0]) for k,v in priors.items()}
        self.views={v['id']:v for v in views}
        self.poses={k:np.array(v['pose'],float) for k,v in self.views.items()}
        self.training=[k for k,v in self.views.items() if v['role']=='fit']
        if not self.training or len(self.views)!=len(views):
            raise ValueError('Use unique names and at least one fit view')
        for key,(x,s,lo,hi) in priors.items():
            if not np.isfinite([x,s,lo,hi]).all() or not lo<=x<=hi or s<=0 or lo>=hi:
                raise ValueError('Invalid prior [initial, spread, low, high]: '+key)
        for k,v in self.views.items():
            count=len(self.poses[k])
            if (v['role'] not in ('fit','test','mirror') or count not in (6,7)
                    or np.shape(v['bounds'])!=(count,) or min(v['bounds'])<0
                    or not np.isfinite([*v['pose'],*v['bounds'],v['ruler_px']]).all()
                    or v['pose'][2]<=v['bounds'][2] or v['ruler_px']<=0
                    or not set(v['register']).issubset(v['marks'])):
                raise ValueError('Check camera or registration for '+k)
            for xy,s,_ in v['marks'].values():
                if np.shape(xy)!=(2,) or s<=0 or not np.isfinite([*xy,s]).all():
                    raise ValueError('Invalid landmark in '+k)
            for a in v['traces'].values():
                if (len(a['xy'])<2 or np.shape(a['xy'])[1:]!=(2,) or a['sigma']<=0
                        or not np.isfinite(a['sigma']) or not np.isfinite(a['xy']).all()):
                    raise ValueError('Invalid visible trace in '+k)

    def register(self,views=None):
        """Estimate only the indicated camera variables; exact axes stay locked."""
        state=self.make(self.params)
        for k in self.training if views is None else views:
            v=self.views[k]
            anchor=np.asarray(v['pose'],float)
            limits=np.asarray(v['bounds'],float)
            free=limits>0
            if not free.any():
                continue
            if not v['register']:
                raise ValueError('Supply pose controls or fix this camera')
            def residual(x):
                pose=anchor.copy()
                pose[free]+=x*limits[free]
                pred,_=state.draw(v,camera(pose),marks_only=True)
                return np.r_[mark_error(v,pred,registration=True),x]
            sol=least_squares(residual,np.zeros(free.sum()),bounds=(-1.,1.),loss='soft_l1')
            if not sol.success:
                raise ValueError('Camera registration failed for '+k)
            self.poses[k]=anchor.copy()
            self.poses[k][free]+=sol.x*limits[free]

    def step(self,name,keys,*,joint=False,budget=100,loss='soft_l1'):
        """A zero camera bound fixes the calibration. No test view enters the loss."""
        keys=list(keys)
        if len(set(keys))!=len(keys):
            raise ValueError('Duplicate physical parameter')
        scale,low,high=[],[],[]
        for k in keys:
            x,s,lo,hi=self.priors[k]
            scale.append(s)
            low.append((lo-self.params[k])/s)
            high.append((hi-self.params[k])/s)
        camera_indices=[]
        if joint:
            for k in self.training:
                v=self.views[k]
                for j,lim in enumerate(v['bounds']):
                    if lim<=0:
                        continue
                    camera_indices.append((k,j,lim))
                    # Camera coordinates are offsets from the original nominal pose.
                    low.append(-1.)
                    high.append(1.)
        start=np.zeros(len(low))
        for i,(k,j,lim) in enumerate(camera_indices,len(keys)):
            start[i]=np.clip((self.poses[k][j]-self.views[k]['pose'][j])/lim,-1.,1.)
        def decode(x):
            d=self.params.copy()
            for j,k in enumerate(keys):
                d[k]+=x[j]*scale[j]
            poses={k:q.copy() for k,q in self.poses.items()}
            for value,(k,j,lim) in zip(x[len(keys):],camera_indices):
                poses[k][j]=self.views[k]['pose'][j]+lim*value
            return d,poses
        def residual(x):
            d,poses=decode(x)
            state=self.make(d)
            terms=[(d[k]-self.priors[k][0])/self.priors[k][1] for k in keys]
            terms.extend(x[len(keys):])
            terms.extend(state.regularize())
            for k in self.training:
                terms.extend(observation_residual(self.views[k],state,poses[k]))
            return np.asarray(terms)
        fit=least_squares(residual,start,bounds=(low,high),loss=loss,
                          x_scale='jac',ftol=1.e-6,xtol=1.e-6,max_nfev=budget)
        if not fit.success:
            raise ValueError(f'{name}: {fit.message}')
        self.params,self.poses=decode(fit.x)
        return Stage(name,self.params.copy(),{k:v.tolist() for k,v in self.poses.items()},
                     fit.nfev,float(fit.cost),float(fit.optimality),fit.message)

    def report(self):
        state=self.make(self.params)
        return {k:report_view(v,state,self.poses[k]) for k,v in self.views.items()}


def anchor_rank(view,state,pose):
    """Camera observability at fixed shape, excluding all prior residuals.

    Columns are dimensionless perturbations of the free camera coordinates
    measured in their declared bound radii. This is local rank, not a depth
    guarantee for the shape, nor the Hessian of joint optimization.
    """
    p=np.asarray(pose,float)
    bounds=np.asarray(view['bounds'],float)
    free=np.flatnonzero(bounds>0)
    def predict(x):
        projected,_=state.draw(view,camera(x),marks_only=True)
        return np.asarray(mark_error(view,projected,registration=True))
    cols=[]
    for j in free:
        step=np.zeros(len(p))
        step[j]=bounds[j]*1.e-5
        cols.append((predict(p+step)-predict(p-step))/2.e-5)
    s=np.linalg.svd(np.column_stack(cols),compute_uv=False) if cols else np.empty(0)
    rank=int(np.sum(s>max(1.e-8,(s[0] if len(s) else 0.)*1.e-7)))
    return dict(free=free.tolist(),controls=list(view['register']),singular_values=s.tolist(),
                rank=rank,nullity=len(free)-rank,
                interpretation='local camera rank at fixed shape, controls only')


def shape_rank(views,values,priors,poses,make,*,step=1.e-5,rcond=1.e-6):
    """Local data sensitivity, removing free camera directions by projection.

    Each shape column spans one prior *scale*, not the prior cost itself.
    Each view can refit its own camera. Active bounds, robust reweighting,
    occlusion switches and nonlinear equivalences are not covariance terms.
    """
    fit=[v for v in views if v['role']=='fit']
    if not fit or not 0<step<1 or not 0<rcond<1:
        raise ValueError('Need fit views and positive fractional step and rcond')
    def data(state):
        return np.concatenate([observation_residual(v,state,poses[v['id']]) for v in fit])
    names=list(priors)
    columns=[]
    for key in names:
        hi,lo=values.copy(),values.copy()
        hi[key]+=step*priors[key][1]
        lo[key]-=step*priors[key][1]
        columns.append((data(make(hi))-data(make(lo)))/(2*step))
    raw=np.column_stack(columns)
    projected=raw.copy()
    model=make(values)
    start=0
    for v in fit:
        p=np.asarray(poses[v['id']],float)
        n=len(observation_residual(v,model,p))
        cols=[]
        for j,scale in enumerate(v['bounds']):
            if scale<=0:
                continue
            h=np.zeros(len(p))
            h[j]=step*scale
            cols.append((observation_residual(v,model,p+h)-
                         observation_residual(v,model,p-h))/(2*step))
        if cols and n:
            u,s,_=np.linalg.svd(np.column_stack(cols),full_matrices=False)
            u=u[:,s>s[0]*rcond]
            block=projected[start:start+n]
            block-=u@(u.T@block)
        start+=n
    sv=np.linalg.svd(projected,compute_uv=False)
    rank=int(np.sum(sv>sv[0]*rcond)) if sv.size else 0
    strengths=np.column_stack((np.linalg.norm(raw,axis=0),np.linalg.norm(projected,axis=0)))
    return dict(parameters=len(names),residuals=len(raw),data_rank=rank,nullity=len(names)-rank,
                fit=[v['id'] for v in fit],singular_values=sv.tolist(),rcond=rcond,step=step,
                column_norms_fixed_camera_then_free=dict(zip(names,strengths.tolist())),
                scope='Unregularized first-order data; not a confidence interval or global identifiability proof.')
