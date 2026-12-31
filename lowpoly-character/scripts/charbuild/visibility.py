"""Measurements of the actual posed mesh in a calibrated orthographic view.

Input: Y-up camera coordinates in one unit, camera at +Z. Pixel centres
are integers, as in charfit.camera. Use surfaces.first_hit for arbitrary rays.
"""
import numpy as np
from numba import njit


def _mesh(vertices,triangles):
    p,f=np.asarray(vertices,float),np.asarray(triangles)
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or f.ndim!=2
            or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu'
            or f.min()<0 or f.max()>=len(p)):
        raise ValueError("Expected finite vertices and nonempty in-range triangles")
    return p,f


def section(vertices,triangles,normal,offset):
    """Intersect with dot(p,normal)=offset. Return (N,2,3) segments and face IDs.

    A vertex on the cut belongs to the positive half. Coplanar patches
    have no unique section and are excluded. No perspective or hidden-line test.
    """
    p,f=_mesh(vertices,triangles)
    n=np.asarray(normal,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or not np.linalg.norm(n) or not np.isfinite(offset):
        raise ValueError("Invalid cutting plane")
    d=p@n-offset
    signed=d[f]<0
    ids=np.flatnonzero(signed.any(1) & ~signed.all(1))
    a=f[ids]
    b=np.roll(a,-1,axis=1)
    split=(d[a]<0)!=(d[b]<0)
    i,j=a[split],b[split]
    t=d[i]/(d[i]-d[j])
    segments=(p[i]+t[:,None]*(p[j]-p[i])).reshape(-1,2,3)
    keep=np.any(segments[:,0]!=segments[:,1],axis=1)
    return segments[keep],ids[keep]


@njit
def _paint(points, faces, labels, front_only, depth, owners):
    h,w=depth.shape
    for k in range(len(faces)):
        i,j,r=faces[k]
        x,y,z=points[i]
        a,b,c=points[j]
        u,v,t=points[r]
        x0=max(0,int(np.ceil(min(x,a,u))))
        x1=min(w-1,int(np.floor(max(x,a,u))))
        y0=max(0,int(np.ceil(min(y,b,v))))
        y1=min(h-1,int(np.floor(max(y,b,v))))
        if x1<x0 or y1<y0:
            continue
        a,b,c,u,v,t=a-x,b-y,c-z,u-x,v-y,t-z
        det=a*v-b*u
        if abs(det)<1.e-12 or (front_only and det>0.):
            continue
        for row in range(y0,y1+1):
            for col in range(x0,x1+1):
                s=((col-x)*v-(row-y)*u)/det
                q=((row-y)*a-(col-x)*b)/det
                if min(s,q,1.-s-q)<-1.e-10:
                    continue
                zz=z+s*c+q*t
                if zz>depth[row,col]:
                    depth[row,col]=zz
                    owners[row,col]=labels[k]


def front_map(vertices,triangles,labels,size,scale,principal=None,*,front_only=False):
    """Tag the nearest triangle at each orthographic pixel centre (no MSAA).

    size=(width,height), scale in px/U. If principal is omitted, the
    origin is at ((w-1)/2,(h-1)/2). Empty samples: label 0, depth -inf.
    Use positive per-face tags. For a depth panorama do not enable culling.
    """
    p,f=_mesh(vertices,triangles)
    tag=np.asarray(labels)
    w,h=size
    if (not isinstance(w,(int,np.integer)) or not isinstance(h,(int,np.integer))
            or min(w,h)<=0 or not np.isfinite(scale) or scale<=0 or tag.shape!=(len(f),)
            or tag.dtype.kind not in 'iu' or tag.min()<1 or tag.max()>np.iinfo(np.int32).max):
        raise ValueError("Expected positive integer dimensions, scale and per-face labels")
    center=np.asarray(principal if principal is not None else ((w-1)/2,(h-1)/2),float)
    if center.shape!=(2,) or not np.isfinite(center).all():
        raise ValueError("Invalid principal point")
    pts=p.copy()
    pts[:,:2]=center+p[:,:2]*[scale,-scale]
    depth=np.full((h,w),-np.inf)
    owners=np.zeros((h,w),np.int32)
    _paint(pts,np.asarray(f,np.int64),np.asarray(tag,np.int32),front_only,depth,owners)
    return owners,depth


def aperture_strip(upper,lower):
    """A virtual closure across a measured aperture, never a renderable face.

    The two corners must be shared. Only a single-valued ordered window with
    an unambiguous noncrossing link at each station can use this construction.
    """
    a,b=np.asarray(upper,float),np.asarray(lower,float)
    if (a.ndim!=2 or len(a)<3 or a.shape!=b.shape or a.shape[1]!=3
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected matched eyelid stations")
    if not np.allclose(a[[0,-1]],b[[0,-1]],rtol=0.,atol=np.ptp(a,axis=0).max()*1.e-7):
        raise ValueError("Open canthus seam")
    n=len(a)
    j=np.arange(n-1)
    faces=np.vstack((np.stack((j,j+1,j+n),1)[1:],np.stack((j+1,j+1+n,j+n),1)[:-1]))
    return np.vstack((a,b)),faces

def bed_profile(face,triangles,center,radius,iris,axis,bracket):
    """Local, unposed, front-facing profile measurements in head units.

    bracket=(below,above) are positive vertical distances from the globe
    centre to the two chosen unobstructed reference rows. Inspect the labels
    before interpreting this secant as cheek-to-brow depth.
    """
    from .surfaces import first_hit
    p,f=_mesh(face,triangles)
    c,n=np.asarray(center,float),np.asarray(axis,float)
    if (c.shape!=(3,) or n.shape!=(3,) or not np.linalg.norm(n)
            or not np.isfinite([*n,*c,radius,iris]).all() or not 0<iris<radius):
        raise ValueError("Check centre, axis and radii")
    n=n/np.linalg.norm(n)
    below,above=bracket
    width=float(np.ptp(p[:,0]))
    if width<=0 or not np.isfinite([below,above]).all() or min(below,above)<=0:
        raise ValueError("Need a nonzero head width and two bracketing heights")
    origins=np.tile(c,(2,1))
    origins[:,2]=p[:,2].max()+width
    origins[:,1]+=[-below,above]
    distance,ids,_=first_hit(origins,np.array([[0.,0.,-1.]]*2),p,f)
    if np.any(ids<0):
        raise ValueError("Missing facial landmarks at the specified bracket")
    rows=origins.copy()
    rows[:,2]-=distance
    reference=(rows[0,2]*above+rows[1,2]*below)/(below+above)
    segments,_=section(p,f,[0.,1.,0.],c[1])
    if not len(segments):
        raise ValueError("Missing face at the height of the globe")
    profile=float(segments[:,:,2].max())
    arm=np.sqrt(radius**2-iris**2)
    pole=c[2]+radius
    # Frontmost point inside the spherical cap; if +Z is outside the cap,
    # the maximum is on its rim, not at the printed centre.
    foremost=pole if radius*n[2]>=arm else c[2]+arm*n[2]+iris*np.linalg.norm(n[:2])
    return dict(face_width=float(width),center=c.tolist(),radius=radius,iris_radius=iris,
                secant_hits=rows.tolist(),secant_triangles=ids.tolist(),reference_z=reference,
                center_setback=reference-c[2],front_excess=pole-reference,front_excess_ratio=(pole-reference)/width,
                globe_front_z=pole,profile_z=profile,profile_gap=profile-pole,profile_gap_ratio=(profile-pole)/width,
                chord_center=(c+arm*n).tolist(),painted_pole=(c+radius*n).tolist(),cap_front_z=foremost,
                cap_rise=radius-arm,cap_rise_ratio=(radius-arm)/width)


def closed_surface(triangles, count):
    """Edge incidence on an already mapped cage. Passing is not a self-contact test."""
    f=np.asarray(triangles)
    if (f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f)
            or f.min()<0 or f.max()>=count):
        raise ValueError("Map every exported index back to an indexed cage")
    edges=np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2)
    a,b=edges.T
    uniq,inv,freq=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_inverse=True)
    balance=np.bincount(inv.ravel(),weights=np.sign(a.astype(float)-b))
    invalid=(freq!=2)|(balance!=0)|(uniq[:,0]==uniq[:,1])
    used=len(np.unique(f))
    return dict(vertices=int(used),edges=len(uniq),triangles=len(f),unused=int(count-used),
                unpaired=int(invalid.sum()),euler=int(used-len(uniq)+len(f)))


def head_window(matrix, local_origin, view_rotation):
    """Convert a head-locked camera into world anchor and yaw/pitch/roll degrees.

    matrix maps neutral points to world in the same unit (proper rigid 4x4).
    view_rotation is the wanted world-to-camera rotation in *neutral* space.
    Decomposition deliberately refuses the pitch singularity.
    """
    m,p,r=(np.asarray(x,float) for x in (matrix,local_origin,view_rotation))
    if (m.shape!=(4,4) or p.shape!=(3,) or r.shape!=(3,3)
            or not all(np.isfinite(x).all() for x in (m,p,r))
            or not np.allclose(m[3],[0.,0.,0.,1.])):
        raise ValueError('Check transforms and origin')
    for a in (m[:3,:3],r):
        if np.linalg.det(a)<=0 or not np.allclose(a@a.T,np.eye(3),atol=1.e-6):
            raise ValueError('Use proper rigid rotations for registration')
    q=r@m[:3,:3].T
    cos_pitch=np.hypot(q[2,0],q[2,2])
    if cos_pitch<1.e-6:
        raise ValueError('Use a matrix at vertical pitch')
    angles=np.degrees([np.arctan2(-q[2,0],q[2,2]),np.arctan2(q[2,1],cos_pitch),
                       np.arctan2(q[0,1],q[1,1])])
    return m[:3,:3]@p+m[:3,3],angles
