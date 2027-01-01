"""Control the motion of a wide pressure stroke in physical lid coordinates.

For lenses with changing X, use another chart: the positive-area constraint
below relies on the head-frame X of every vertex remaining constant. Units
are native design U, not world metres or screen pixels.
"""
import numpy as np


def _upright(X,Y,F,pad):
    """A constant-X strip: project free Y values onto positive-area half-spaces."""
    x,y=X.ravel(),Y.ravel()
    base=F.ravel()
    ring=np.arange(len(x)).reshape(X.shape)
    a=ring[:-1]
    b=np.roll(a,-1,axis=1)
    u=np.stack([a,b,b+X.shape[1],a+X.shape[1]],-1)
    u=u.reshape(-1,4)
    n=X.shape[1]
    u[[n//2-1,n-1]]=np.roll(u[[n//2-1,n-1]],-1,axis=1)
    # The aperture strip is triangulated; all further strips need the
    # inequality on both diagonals because an exporter can choose either.
    t=np.concatenate([(u if j%2==0 else u[n:])[:,np.roll(np.arange(4),j)[:3]]
                      for j in range(4)])
    columns=x[t]
    row=np.roll(columns,1,axis=1)-np.roll(columns,-1,axis=1)
    area=(base[t]*row).sum(1)
    if np.min(area)<=0.:
        raise ValueError('Use a convex exterior with positive oriented triangles in local +X')
    margin=abs(area)*pad
    row*=np.sign(area)[:,None]
    w=row*((t>=n)&(t<len(x)-n))
    den=np.sum(w*w,1)
    for _ in range(120):
        bad=margin-(y[t]*row).sum(1)
        hits=np.flatnonzero(bad>1e-11*area.max())
        if not len(hits):
            return y.reshape(X.shape)
        for j in hits:
            if den[j]<=0:
                raise ValueError('Outer or lid rail violates orientation')
            t0=t[j]
            delta=margin[j]-row[j]@y[t0]
            if delta>0:
                y[t0]+=w[j]*delta/den[j]
    raise ValueError('Projected material folded; fit different lash support')


def pressure_patch(fields,heights,eye,bed,ctrl,sign):
    """Advect from the rim, taper the shift above the stroke into the forehead.

    ctrl=(release Y, minimum area fraction, remaining thickness at closure,
    horizontal fade in U). The lower lid diffuses into the cheek. Re-establish
    the socket seat after transport and recheck ALL interpolated triangles.
    This is a feasible projection, not a least-squares optimum.
    """
    c=eye.center
    f=fields.copy()
    base=f[0].copy()
    w=base[...,0]*sign
    y=base[...,1]
    v=base[0,:,0]*sign
    m=len(v)//2
    def ramp(x,a,b):
        t=np.clip((x-a)/(b-a),0.,1.)
        return t*t*(3.-2.*t)
    top,min_area,elastic,free=ctrl
    fade=ramp(w,v[0]-free,v[0])*ramp(w,v[m]+free,v[m])
    z0,z1=np.min(y[-1]),np.max(y[-1])
    anchor=v[:m+1]
    if (not 0.<min_area<1. or not 0.<elastic<=1. or free<=0. or
        not z0<top<z1 or np.any(np.diff(anchor)<=0.) or
        np.ptp(f[...,0],axis=0).max()>1.e-8*eye.radius or
        not np.allclose(anchor,np.r_[v[0],v[:m-1:-1]])):
        raise ValueError("Need monotone, aligned, stationary X and ordered stroke supports")
    def heights_at(frame):
        return (np.interp(w,anchor,frame[0,:m+1,1]),
                np.interp(w,anchor,np.r_[frame[0,0,1],frame[0,:m-1:-1,1]]))
    u,l=heights_at(base)
    above=y>(u+l)*.5
    taper=1.-np.linspace(0,1,len(y))[:,None]
    for layer,alpha in zip(f[1:],heights[1:]):
        a,b=heights_at(layer)
        edge=a-u-alpha*(1.-elastic)*(y-u)
        a1=ramp(y,top,z1)
        hi=(1-a1)*edge
        d=(b-l)
        q=(y-z0)/(l-z0)
        lo=np.minimum(d,0.)*q+np.maximum(d,0.)*ramp(q,0.,.83)
        y2=y+fade*np.where(above,hi,lo)
        y2[0],y2[-1]=layer[0,:,1],layer[-1,:,1]
        y2=_upright(w,y2,y,min_area)
        shell=c[2]+np.sqrt(np.maximum(0.,(eye.radius+eye.margin)**2-(base[...,0]-c[0])**2-(y2-c[1])**2))
        delta=layer[0,:,2]-bed(base[0,:,0],y2[0])
        z=bed(base[...,0],y2)+delta*taper**2
        z2=np.where(shell>c[2],np.maximum(z,shell),z)
        layer[1:-1,:,1]=y2[1:-1]
        layer[1:-1,:,2]=z2[1:-1]
    return f
