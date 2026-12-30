"""Standing-space lock fit after ruler14.hair. Coordinates in 2 mm units."""
import numpy as np


def _r(q, start, stop):
    t = np.clip((q-start)/(stop-start), 0., 1.)
    return t*t*(3.-2.*t)


def reshape(name, points):
    """Shared C1 fields, including matching detached silk and hidden ribbon sides."""
    p = np.asarray(points, dtype=float)
    x, y, z = np.moveaxis(p, -1, 0)
    side, u = np.sign(x), np.abs(x)
    q = p.copy()
    if name in ('HairFront', 'HairSilk'):
        # Start below the lashes, leave the ear fans behind the jaw.
        lock = _r(y, 7., -13.)*_r(u, 78., 55.)
        # Preserve an ordered fan of radii at the turn. A narrow, steep
        # lateral remap makes the fine shoulder flick fold into a flat hook.
        bend = lock*_r(z, 714., 682.)
        cast = lock*_r(z, 710., 666.)
        tuck = .26*(u-7.)+.4
        cove = (lock*np.exp(-.5*((z-684.)/9.8)**2)*_r(u,17.,36.)*
                _r(u,64.,43.)*_r(y,-32.,-22.))
        q[...,0] -= side*(bend*tuck+6.2*cove+.94*cast*_r(u,40.,23.))
        q[...,1] -= cast*(10.4+.088*(u-32.))+1.8*cove
        q[...,2] += cast*(4.05-.23*(u-23.))
        # Push only the return edge off the neckline. Keep the front of
        # the lock free to curl, rather than extruding a wedge in profile.
        ridge = np.abs(q[...,0])-18.
        lip = -36.+.56*(q[...,2]-661.)+.32*ridge+.0065*ridge**2
        reach = np.clip(q[...,1]-lip+1.8,0.,3.6)
        q[...,1] -= lock*_r(z,691.,668.)*(
            reach**2/7.2+np.maximum(q[...,1]-lip-1.8,0.))
    elif name in ('HairShell', 'HairBack'):
        # Leave the coiled ends, scalp and shoulder-height channels registered.
        air = _r(z, 296., 430.)*_r(z, 697., 563.)
        # A slight off-centre bend in the middle fall; no hard V at the neck.
        drift = (_r(z, 738., 578.)*_r(z, 345., 511.)*
                 _r(y, 61., 95.)*_r(u, 72., 11.))
        q[..., 0] -= 9.0*drift
        q[..., 2] -= drift*(12.+4.*np.tanh(x/23.))
        q[..., 0] += side*air*_r(u, 6., 91.)*(7.2-4.5*_r(u, 116., 164.))
        q[..., 1] += air*(5.2+5.1*_r(u, 56., 99.))*_r(y, 4., 44.)
        # Tuck the underside behind the path of the trailing cuff. This
        # pocket exists even when both sets of secondary keys are muted.
        pocket = _r(u,59.,97.)*_r(z,569.,449.)*_r(z,305.,399.)
        q[...,1] += 14.8*pocket*_r(y,25.,52.)
    return q
