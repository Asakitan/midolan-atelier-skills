"""Observed arcs only. Distances in normalized image coordinates unless suffixed px."""
import numpy as np

from .inverse import camera, mark_error, outline_error
from .sections import Portrait


def outline_edges(xy, triangles):
    """Candidate silhouette segments of a closed, oriented, orthographic projection.

    The front sheet is triangulated with consistent winding. The farthest
    endpoint of a slice through the projection lies on its boundary. Shared
    edges cancel in pairs. UV splits may leave extra candidates inside.
    """
    uv=np.asarray(xy,float)
    f=np.asarray(triangles)
    if (uv.ndim!=2 or uv.shape[1]!=2 or f.ndim!=2 or f.shape[1]!=3 or
            not np.isfinite(uv).all() or f.dtype.kind not in 'iu' or
            f.min()<0 or f.max()>=len(uv)):
        raise ValueError('Expected projected vertices and valid triangle indices')
    a,b,c=uv[f].transpose(1,0,2)
    u,v=b-a,c-a
    area=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    f=f[area<0.]    # image Y increases downward
    edges=np.concatenate([f[:,[i,(i+1)%3]] for i in range(3)])
    keys,freq=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    if not len(keys) or freq.max()>2:
        raise ValueError('Check winding and edge valence')
    return uv[keys[freq==1]]


def support_arc(segments, observed, inside, *, step, pad):
    """Sample the outer envelope normal to one observed chord.

    Works on a visible, single-valued piece of silhouette in a direction
    specified by the reference. NOT a convex hull: the nasal recess survives.
    Split at a change of side, undercut or projected disconnection.
    """
    obs=np.asarray(observed,float)
    e=np.asarray(segments,float)
    u=obs[-1]-obs[0]
    length=np.linalg.norm(u)
    if length<=0 or step<=0 or pad<0:
        raise ValueError('Need a nonzero arc chord, positive step and nonnegative pad')
    u/=length
    v=np.array([-u[1],u[0]])
    if (np.asarray(inside)-obs.mean(0))@v>0:
        v=-v
    r=np.stack((u,v))
    ab=(e-obs[0])@r.T
    keep=np.abs(ab[:,0,0]-ab[:,1,0])>1.e-12
    ab=ab[keep]
    a,b=ab[:,0],ab[:,1]
    lo,hi=np.minimum(a[:,0],b[:,0]),np.maximum(a[:,0],b[:,0])
    span=np.linspace(-pad,length+pad,int(np.ceil((length+2*pad)/step))+1)
    t=(span[:,None]-a[:,0])/(b[:,0]-a[:,0])
    field=np.where((span[:,None]>=lo)&(span[:,None]<=hi),
                   a[:,1]+t*(b[:,1]-a[:,1]),-np.inf)
    height=field.max(axis=1)
    use=np.flatnonzero(np.isfinite(height))
    if len(use)<2 or np.any(np.diff(use)!=1):
        raise ValueError('No connected silhouette; inspect camera, segmentation and support')
    return np.column_stack((span[use],height[use]))@r+obs[0]


def evidence(view,points,curves,*,band):
    """Do not silently count a registration point as a new observation."""
    from .trace_overlap import trace_overlap
    scale=view['ruler_px']
    errors={}
    for key,(xy,sd,kind) in view['marks'].items():
        if key not in points:
            continue
        d=mark_error(dict(marks={key:(xy,1.,kind)}),points)
        norm=float(np.linalg.norm(d))
        errors[key]=dict(norm=norm,px=norm*scale,sigma=norm/sd,role=kind,
                         pose_anchor=key in view['register'],xy=np.asarray(points[key]).tolist())
    usable=[r for r in errors.values() if not r['pose_anchor']]
    traces={}
    distances=[]
    for k,line in view['traces'].items():
        if line['kind']!='skin':
            continue
        predicted=np.asarray(curves[k])
        dist=outline_error(line,predicted)
        distances.extend(abs(dist))
        result=trace_overlap(np.asarray(line['xy'])*scale,predicted*scale,
                             radius=band*scale,step=band*scale/5.)
        if result['iou'] is None or not result['valid']:
            raise ValueError('Unresolved arc: inspect support and grid for '+view['id']+'/'+k)
        traces[k]=dict(p95_px=float(scale*np.percentile(abs(dist),95)),
                       overlap=result,curve=predicted.tolist())
    def rms(key):
        return float(np.sqrt(np.mean([r[key]**2 for r in usable]))) if usable else None
    p95=float(np.percentile(distances,95)) if distances else None
    return dict(marks=errors,ignored=sorted(set(view['marks'])-points.keys()),n_free=len(usable),
                rms=rms('norm'),rms_px=rms('px'),rms_sigma=rms('sigma'),traces=traces,
                p95=p95,p95_px=None if p95 is None else scale*p95,
                mean_arc_iou=float(np.mean([a['overlap']['iou'] for a in traces.values()]))
                if traces else None)


def stages(spec,solution,*,band):
    """Re-evaluate analytic stages from normalized observations, poses and parameters."""
    if not (spec.get('schema')=='portrait-marks/1' and solution.get('schema')=='portrait-solution/1'
            and [v['id'] for v in spec['views'] if v['role']=='fit']==solution['training']
            and np.isfinite(band) and band>0):
        raise ValueError('Check measurements, solution and line half-width')
    out={}
    for name,stage in solution['stages'].items():
        state=Portrait(stage['params'],spec['style'])
        out[name]={}
        for v in spec['views']:
            k=v['id']
            score=stage['scores'][k]
            pred,traces=state.draw(v,camera(score['pose']))
            result=evidence(v,pred,traces,band=band)
            if any(not np.allclose(score['marks'][key]['xy'],p,rtol=0.,atol=1.e-7)
                   for key,p in pred.items() if key in v['marks']):
                raise ValueError('Stale prediction: '+k)
            for field,b in [('mark_rms',result['rms']),('skin_p95',result['p95'])]:
                a=score[field]
                if (a is None)!=(b is None) or (a is not None and abs(a-b)>1.e-7):
                    raise ValueError('Stale evidence: '+k)
            out[name][k]=result
    return out


def frozen_views(spec,solution,additional):
    """Fit only declared camera controls on NEW observations. No shape step.

    Return a compatible pair containing only the new views and one final
    stage. Keep the training and original residuals in the input solution.
    """
    from .inverse import Inverse, report_view
    extra=additional['views']
    if (additional.get('schema')!='external-views/1' or not extra
            or any(v['role']!='test' for v in extra)
            or not all(set(v['marks'])-set(v['register']) for v in extra)):
        raise ValueError('New views must be test-only with at least one free mark per view')
    views=spec['views']
    state=lambda p:Portrait(p,spec['style'])
    solver=Inverse([*views,*extra],spec['priors'],state)
    if (solver.training!=solution['training'] or solution.get('schema')!='portrait-solution/1'
            or set(solver.params)!=set(solution['stages']['joint']['params'])):
        raise ValueError('Mismatch between shape, adapter and earlier solution')
    solver.params=solution['stages']['joint']['params'].copy()
    solver.register([v['id'] for v in extra])
    model=state(solver.params)
    scores={v['id']:report_view(v,model,solver.poses[v['id']]) for v in extra}
    subset=dict(spec,views=extra)
    locked=dict(schema='portrait-solution/1',training=[],original_training=solver.training,
                stages={'joint':dict(params=solver.params,scores=scores)})
    return subset,locked
