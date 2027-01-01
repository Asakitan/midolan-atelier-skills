"""Protect original moving ink and sockets under a local frontal X retarget."""
import numpy as np
from .lidfit import projected_area_minimum


def support_shift(initial,triangles,segments,editable,*,retain=.10,iterations=2048):
    """Feasible static X offsets for all linear morph segments of one patch.

    segments is a list of (start,end) vertex arrays. Their front charts must
    be positively oriented. Each signed area changes *affinely* in time for a
    constant X correction even when the original area is quadratic in time.
    Reserve a fraction of the old segment minimum at *both* ends. These are
    sufficient (not necessary) linear half-spaces. Return a feasible point,
    not a least-squares projection. Then test the actual exported diagonals.
    """
    if not 0<retain<1 or not segments:
        raise ValueError('Missing chart constraints')
    dx=np.array(initial,float,copy=True)
    faces=np.asarray(triangles,dtype=int)
    editable=np.asarray(editable,bool)
    if dx.ndim!=1 or dx.shape!=editable.shape or not np.isfinite(dx).all():
        raise ValueError('Use one finite offset and one edit flag per chart point')
    # Prescribed (non-editable) displacements can still fold an all-fixed
    # triangle. Keep those rows too, so an infeasible lock is reported.
    active=faces[np.any(editable[faces] | (dx[faces]!=0.),axis=1)]
    if not len(active):
        raise ValueError('No patch triangles available for tangential correction')
    rows=[]
    for a,b in segments:
        base,_=projected_area_minimum(a,b,active)
        if np.any(base<=0.):
            raise ValueError('Folded source; repair the original patch first')
        for frame in (a,b):
            y=frame[active,1]
            grad=.5*(np.roll(y,-1,1)-np.roll(y,1,1))
            rows.append((active,grad,-(1.-retain)*base))
    ids,A,target=map(np.concatenate,zip(*rows))
    movable=A*editable[ids]
    norm=np.sum(movable**2,1)
    # Preserve the recorded chart solver precision, but do not let a
    # large neighbouring facet consume a tiny triangle's positive reserve.
    tol=np.minimum(1.e-8*np.max(abs(target)),.001*retain*np.abs(target))
    for _ in range(iterations):
        gap=target-(dx[ids]*A).sum(1)
        bad=np.flatnonzero(gap>tol)
        if len(bad)==0:
            return dx
        for j in bad:
            i=ids[j]
            residual=target[j]-dx[i]@A[j]
            if residual>0.:
                if norm[j]<=0.:
                    raise ValueError('Locked vertices leave no feasible direction')
                dx[i]+=movable[j]*residual/norm[j]
    raise ValueError('No convergence: widen supports or change the original rails')
