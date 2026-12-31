"""Drawing paths in the head frame. No knowledge of a specific hairstyle."""
import numpy as np


def guide(stations, steps=10):
    """Rows XYZ, full width and full thickness. Return points, tangent, extents.

    Chord-length cubic Hermite, linear positive spans. Keep each author knot.
    These samples suit inking. Do not interpret sample numbers as arc length.
    """
    q=np.asarray(stations,float)
    if (q.ndim!=2 or q.shape[1]!=5 or len(q)<2 or not np.isfinite(q).all()
            or q[:,3:].min()<0 or not isinstance(steps,int) or steps<1):
        raise ValueError("Need finite XYZ and two nonnegative diameters")
    p=q[:,:3]
    d=np.diff(p,axis=0)
    length=np.linalg.norm(d,axis=1)
    if length.min()<=length.max()*1.e-10:
        raise ValueError("Merge coincident stations")
    direction=d/length[:,None]
    m=np.vstack([direction[0],.5*(direction[1:]+direction[:-1]),direction[-1]])
    u=np.arange((len(q)-1)*steps+1)/steps
    i=np.minimum(u.astype(int),len(q)-2)
    t=(u-i)[:,None]
    a=m[i]
    b=3.*direction[i]-2.*a-m[i+1]
    c=a+m[i+1]-2.*direction[i]
    xyz=p[i]+length[i,None]*t*(a+t*(b+t*c))
    tangent=a+t*(2.*b+3.*t*c)
    norm=np.linalg.norm(tangent,axis=1)
    if norm.min()<=1.e-8:
        raise ValueError("Retraced guide; round the turn before inking")
    span=(1.-t)*q[i,3:]+t*q[i+1,3:]
    return xyz,tangent/norm[:,None],span


def envelope(camera, points, widths, *, minimum_px=0.):
    """Paper-space normal offsets. widths are apparent diameters in U.

    Use for planning strokes, not for proving 3D silhouette or contact.
    A foreshortened centreline may turn back on itself: split that stroke.
    """
    p=np.asarray(points,float)
    w=np.asarray(widths,float)
    if (p.ndim!=2 or p.shape[1]!=3 or len(p)<2 or
            w.shape!=(len(p),) or not np.isfinite(w).all() or np.any(w<0.) or
            not np.isfinite(minimum_px) or minimum_px<0):
        raise ValueError("One full width per point, minimum ink width in pixels")
    xy=camera.project(p)
    n=np.gradient(xy,axis=0)[:,::-1]*np.array([-1.,1.])
    length=np.linalg.norm(n,axis=1)
    if length.min()<=length.max()*1.e-10:
        raise ValueError("Split the projected reversal at a different station")
    scale=camera.scale
    if camera.distance is not None:
        scale=scale/(1.-(p@camera.R[2])/camera.distance)
    ink=np.maximum(minimum_px,w*scale)
    offset=.5*n*(ink/length)[:,None]
    return xy-offset,xy+offset
