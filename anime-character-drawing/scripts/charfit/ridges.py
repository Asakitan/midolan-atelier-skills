"""Independent support rails on an uncut ring cage (+X right, +Y up, +Z front).

Geometry only; no camera, animation, texture or character constants.
Index 0 is the nose meridian, n/4 and 3n/4 are the widest (front-outline)
rails. Rear jaw and forward cheek offsets each have their own height field.
"""
from math import comb
import numpy as np


def _span(q,band,n):
    # A Bernstein spline with two zero coefficients at each end gives
    # zero value and slope on leaving its zone. Nonnegative basis, sum <= 1.
    lo,hi=band
    if not np.isfinite([lo,hi]).all() or not hi>lo or not 1<=n<=16:
        raise ValueError('Supply an ordered band and 1 to 16 controls')
    t=np.clip((q-lo)/(hi-lo),0.,1.)
    degree=n+3
    return np.column_stack([comb(degree,i)*t**i*(1.-t)**(degree-i)
                            for i in range(2,n+2)])


def influence(rings,q,*,pin,rail_fraction,jaw,cheek):
    """Linear X offsets for each column of controls; returns (rows, sides, n).

    q: monotone dimensionless station per horizontal ring (either direction).
    pin: protected anterior half width in the same units as rings.
    rail_fraction: additional anterior core as a fraction of local half width.
    jaw, cheek: ((q_min,q_max), number_of_free_coefficients), not amplitudes.
    """
    p=np.asarray(rings,float)
    h=np.asarray(q,float)
    if (p.ndim!=3 or p.shape[-1]!=3 or len(p)<2 or p.shape[1]<8 or p.shape[1]%4
            or h.shape!=(len(p),) or not np.isfinite(p).all() or not np.isfinite(h).all()
            or not (np.all(np.diff(h)>0) or np.all(np.diff(h)<0))
            or not np.isfinite([pin,rail_fraction]).all() or pin<0 or not 0<=rail_fraction<1):
        raise ValueError('Check ring order, station units, core width and protected fraction')
    n=p.shape[1]
    m=n//4
    x=p[:,:,0]
    cx=(x[:,m]+x[:,3*m])*.5
    w=(x[:,m]-x[:,3*m])*.5
    tolerance=np.maximum(w,1.e-12)*1.e-7
    if (np.any(w<=0.) or np.any(np.ptp(p[:,:,1],axis=1)>tolerance) or
            np.any(np.max(abs(x-cx[:,None]),axis=1)>w+tolerance) or
            np.any(abs(x[:,[0,2*m]]-cx[:,None])>tolerance[:,None]) or
            np.any(np.diff(x[:,m:3*m+1],axis=1)>tolerance[:,None]) or
            np.any(np.diff(x[:,np.arange(-m,m+1)%n],axis=1)<-tolerance[:,None])):
        raise ValueError('Use full horizontal sections monotone in X on each side of the widest rail')
    left=x-cx[:,None]
    protected=np.maximum(pin,w*rail_fraction)[:,None]
    mobile=np.maximum(w[:,None]-protected,0.)
    t=np.divide(abs(left)-protected,mobile,out=np.zeros_like(x),where=mobile>0)
    t=np.clip(t,0.,1.)
    bump=(27./4.)*t*t*(1.-t)
    bump[:,::m]=0.       # Exact anchors even if the midpoint is rounded
    offset=-np.sign(left)*mobile*bump
    posterior=(np.arange(n)>m)&(np.arange(n)<3*m)
    # The rear arc has no facial ink. Use an odd polynomial all the way
    # to the posterior median to control the 45 to 60 degree support as well.
    ratio=left/w[:,None]
    back=-(3.*np.sqrt(3.)/2.)*left*(1.-ratio**2)
    back[:,::m]=0.
    return np.concatenate([(delta*mask[None,:])[:,:,None]*_span(h,*track)[:,None,:]
                           for delta,mask,track in ((back,posterior,jaw),
                                                    (offset,~posterior,cheek))],axis=2)


def shift(rings,q,*,pin,rail_fraction,jaw,cheek):
    """Return new points. Each track contains band and signed coefficients.

    Positive narrows the selected rail toward the midline. Derivative bounds
    prevent X reversal within a half-section, not 3D self-intersections.
    """
    values=[]
    k=3.*np.sqrt(3.)/2.
    for row,lo,hi in ((jaw,-.5/k,1./k),(cheek,-4./27.,4./9.)):
        a=np.asarray(row['coefficients'],float)
        if a.ndim!=1 or not np.isfinite(a).all() or np.any((a<=lo)|(a>=hi)):
            raise ValueError('Do not invert the transverse map')
        values.extend(a)
    coeff=np.array(values)
    def spec(row):
        return row['band'],len(row['coefficients'])
    basis=influence(rings,q,pin=pin,rail_fraction=rail_fraction,jaw=spec(jaw),cheek=spec(cheek))
    out=np.array(rings,dtype=float,copy=True)
    out[:,:,0]+=basis@coeff
    return out
