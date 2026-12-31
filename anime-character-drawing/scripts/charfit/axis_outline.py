"""Efficient true silhouette queries for a family of collinear vertex shifts."""
import numpy as np


class Outline:
    """Each vertex moves only in the projection of a fixed model axis.

    Signed projected triangle areas are affine in the coefficients. Discard
    edges whose adjacent triangles will stay on the same side of the view
    throughout the supplied box. Recompute support changes inside that box.
    Requires a closed consistently oriented triangulation, joined UV splits,
    orthographic view, +y down screen convention.
    """
    def __init__(self, xy, triangles, direction, weights, radius):
        p=np.asarray(xy,float)
        f=np.asarray(triangles)
        r=np.asarray(radius,float)
        w=np.asarray(weights,float)
        d=np.asarray(direction,float)
        if (p.ndim!=2 or p.shape[1]!=2 or f.ndim!=2 or f.shape[1]!=3 or not len(f)
                or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(p)
                or d.shape!=(2,) or r.ndim!=1 or w.shape!=(len(p),len(r)) or np.any(r<0)
                or not all(np.isfinite(x).all() for x in (p,d,r,w))):
            raise ValueError('Check chart, triangles and per-coefficient displacement bounds')

        edges=np.concatenate([f[:,[i,(i+1)%3]] for i in range(3)])
        key=np.sort(edges,axis=1)
        ids=key[:,0].astype(np.int64)*len(p)+key[:,1]
        order=np.argsort(ids,kind='stable')
        if (len(order)%2 or not np.array_equal(edges[order[::2]],edges[order[1::2],::-1])
                or np.any(np.diff(ids[order[::2]])==0)):
            raise ValueError('Join splits and check orientation of the two incident triangles per edge')
        adj=order.reshape(-1,2)%len(f)
        a,b,c=f.T
        u,v=p[b]-p[a],p[c]-p[a]

        def det(x,y):
            return x[...,0]*y[...,1]-x[...,1]*y[...,0]
        area=det(u,v)
        slope=(w[b]-w[a])*det(d,v)[:,None]+(w[c]-w[a])*det(u,d)[:,None]
        bound=abs(slope)@r
        same=np.all((area-bound)[adj]>0.,axis=1)|np.all((area+bound)[adj]<0.,axis=1)
        self.links=edges[order[::2][~same]]
        sub,inv=np.unique(adj[~same].ravel(),return_inverse=True)
        self.adj=inv.reshape(-1,2)
        self.a=area[sub]
        self.b=slope[sub]
        self.p,self.w,self.d,self.r=p,w,d,r

    def __call__(self, coefficients):
        c=np.asarray(coefficients,float)
        if c.shape!=self.r.shape or not np.isfinite(c).all() or np.any(abs(c)>self.r):
            raise ValueError('Outside the precomputed deformation box')
        front=(self.a+self.b@c)<0.
        i,j=self.adj.T
        ix=self.links[front[i]!=front[j]]
        return self.p[ix]+(self.w[ix]@c)[:,:,None]*self.d


class Sections:
    """Exact X/Z support spans of fixed Y cuts of a triangle mesh.

    An edge crosses the plane at the same barycentric coordinate for every
    X-only deformation. Choose surfaces explicitly; do not mix clothes, hair
    or outline shells with the head. Angles are degrees. Returns shape
    (number of levels, number of angles) in the mesh's length unit.
    """
    def __init__(self, vertices, triangles, weights, levels, angles):
        a=np.asarray(vertices,float)
        f=np.asarray(triangles)
        w=np.asarray(weights,float)
        y=np.asarray(levels,float)
        t=np.radians(np.asarray(angles,float))
        if (a.ndim!=2 or a.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f)
                or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(a)
                or w.ndim!=2 or len(w)!=len(a) or y.ndim!=1 or t.ndim!=1 or not len(t) or not len(y)
                or not all(np.isfinite(x).all() for x in (a,w,y,t))):
            raise ValueError('Supply triangle coordinates, X offsets, cuts and view angles')
        edges=np.concatenate([f[:,[k,(k+1)%3]] for k in range(3)])
        i,j=np.unique(np.sort(edges,axis=1),axis=0).T
        self.direction=np.array([np.cos(t),np.sin(t)])
        self.lines=[]
        for level in y:
            cut=(a[i,1]>level)!=(a[j,1]>level)
            if not cut.any():
                raise ValueError('Use only interior cuts of the measured mesh')
            p,r=i[cut],j[cut]
            alpha=(level-a[p,1])/(a[r,1]-a[p,1])
            pts=a[p]+alpha[:,None]*(a[r]-a[p])
            change=w[p]+alpha[:,None]*(w[r]-w[p])
            self.lines.append((pts[:,[0,2]]@self.direction,change))
        self.n=w.shape[1]
        self.base=self(np.zeros(self.n))

    def __call__(self,coefficients):
        x=np.asarray(coefficients,float)
        if x.shape!=(self.n,) or not np.isfinite(x).all():
            raise ValueError('Coefficient count or values do not match the field')
        return np.array([np.ptp(p+(w@x)[:,None]*self.direction[0],axis=0) for p,w in self.lines])
