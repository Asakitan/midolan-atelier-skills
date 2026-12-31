"""Landmarks on delivered surfaces. Positions, ranges and tolerances share one unit."""
import numpy as np


def lift_uv(samples, uv, positions, faces, *, tolerance=1.e-6):
    """Barycentric interpolation from one non-stacked chart to the actual pose.

    Match the UV origin and winding to the exported array. Remove mirrored
    islands from the selection first. Unmapped or ambiguous samples are errors.
    """
    q=np.asarray(samples,float)
    p=np.asarray(positions,float)
    st=np.asarray(uv,float)
    f=np.asarray(faces)
    if (p.ndim!=2 or p.shape[1]!=3 or st.shape!=(len(p),2) or f.ndim!=2
            or f.shape[1]!=3 or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(p)
            or q.ndim!=2 or q.shape[1]!=2 or not all(np.isfinite(a).all() for a in (p,st,q))
            or not np.isfinite(tolerance) or tolerance<0):
        raise ValueError('Check UV samples, positions, indices and absolute tolerance')
    a,b,c=st[f].transpose(1,0,2)
    result=[]
    def cross(x,y):
        return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    d=cross(b-a,c-a)
    keep=abs(d)>1.e-14
    for query in q:
        u=cross(query-a,c-a)/np.where(keep,d,1.)
        v=cross(b-a,query-a)/np.where(keep,d,1.)
        weights=np.column_stack((1.-u-v,u,v))
        inside=keep & (weights.min(1)>=-1.e-8)
        xyz=np.einsum('ij,ijk->ik',weights[inside],p[f[inside]])
        if len(xyz)==0 or np.linalg.norm(xyz-xyz[0],axis=1).max()>tolerance:
            raise ValueError('Missing or stacked chart; separate the queried UV island')
        result.append(xyz.mean(0))
    return np.asarray(result)


def aperture_circle(vertices,faces,*,snap,tolerance):
    """Measure the one circular boundary of a *separate* capped patch.

    Weld UV splits by a declared small step, not by material or draw order.
    Fit the boundary plane by SVD and a circle in that plane. For a closed
    globe, select the annular edge by material/UV or supply another adapter.
    """
    p=np.asarray(vertices,float)
    f=np.asarray(faces)
    if (p.ndim!=2 or p.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu'
            or f.min()<0 or f.max()>=len(p) or not np.isfinite(p).all()
            or not 0<snap<=tolerance or not np.isfinite(tolerance)):
        raise ValueError('Use a mesh with a single circular border and check tolerances')
    _,ix,inv=np.unique(np.rint(p/snap).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    tri=inv.reshape(-1)[f]
    edges=np.vstack([tri[:,[k,(k+1)%3]] for k in range(3)])
    e,n=np.unique(np.sort(edges,1),axis=0,return_counts=True)
    boundary=e[n==1]
    loop,degree=np.unique(boundary,return_counts=True)
    if (len(loop)<4 or n.max()>2 or (degree!=2).any() or (e[:,0]==e[:,1]).any()):
        raise ValueError('Open, degenerate or nonmanifold rim')
    frontier={int(loop[0])}
    connected=set()
    links={int(k):set() for k in loop}
    for a,b in boundary:
        links[a].add(b)
        links[b].add(a)
    while frontier:
        i=frontier.pop()
        connected.add(i)
        frontier.update(links[i]-connected)
    if len(connected)!=len(loop):
        raise ValueError('Expected a single rim')
    rim=p[ix[loop]]
    origin=rim.mean(0)
    _,s,axes=np.linalg.svd(rim-origin,full_matrices=False)
    uv=(rim-origin)@axes[:2].T
    z=(rim-origin)@axes[2]
    if s[1]<=tolerance or abs(z).max()>tolerance:
        raise ValueError('Boundary is not a plane circle')
    a=np.column_stack((2.*uv,np.ones(len(uv))))
    c=np.linalg.lstsq(a,(uv*uv).sum(1),rcond=None)[0]
    radius=np.sqrt(c[2]+c[:2]@c[:2])
    center=origin+c[:2]@axes[:2]
    deviation=np.max(np.abs(np.linalg.norm(rim-center,axis=1)-radius))
    if not radius>0 or deviation>tolerance:
        raise ValueError('Boundary has changed shape')
    normal=axes[2]
    if (p.mean(0)-center)@normal<0:
        normal=-normal
    return center,normal,float(radius),rim


def intercept(polyline,point,axis):
    """Closest crossing of a projected open polyline along a ruler's normal."""
    xy,p,d=[np.asarray(a,float) for a in (polyline,point,axis)]
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or p.shape!=(2,) or d.shape!=(2,)
            or not all(np.isfinite(a).all() for a in (xy,p,d)) or not np.linalg.norm(d)>0):
        raise ValueError('Expected polyline, point and 2D unit of measurement')
    v=(xy-p)@d
    hits=np.flatnonzero((v[1:]>=0)!=(v[:-1]>=0))
    if len(hits):
        t=-v[hits]/(v[hits+1]-v[hits])
        q=xy[hits]+t[:,None]*(xy[hits+1]-xy[hits])
        return q[np.argmin(np.linalg.norm(q-p,axis=1))],True
    return xy[np.argmin(abs(v))],False
