"""Jet crown. The chevron and silver turns are cuts in the horn's own chart."""
import numpy as np

from familiar import horn_rings
from ruler14 import rise


def reshape(name, points):
    """Retain the buried root, open the low shoulder and lift the swept point."""
    p = np.array(points, dtype=float, copy=True)
    if name != 'Horns':
        return p
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    u = abs(x)
    # Keep the round hair socket. The outer plane breaks below the chevron.
    flare = rise(u, 34., 47.)*rise(z, 759., 774.)*rise(z, 809., 789.)
    bevel = rise(z, 801., 825.)*np.maximum(0., u-39.)
    point = 32.*rise(y, 69., 167.)
    p[..., 0] += np.sign(x)*((2.1+.061*u)*flare-.125*bevel+point)
    # Raise the crown but leave a distinctly low notch before the final point.
    lift = np.maximum(rise(z, 776., 806.), rise(z, 769., 796.)*rise(y, 22., 45.))
    notch = np.exp(-((y-101.)/23.)**2)*(7.8-5.65*rise(z, 795., 814.))
    p[..., 2] += lift*(7.35-notch+1.4*rise(y, 112., 131.))
    p[..., 2] += .195*rise(z, 821., 829.)*np.minimum(abs(u-44.8), 9.)
    p[..., 2] += 2.8*rise(y, 99., 114.)*rise(y, 130., 114.)*rise(z, 810., 800.)
    # Recede the exposed front of the seat into the same hair mass.
    seat = np.maximum(.73*(801.-z)-5.-y, 0.)
    p[..., 1] += .70*seat**2/(seat+1.5)
    p[..., 1] += (5.2*rise(y, 21., 50.)*rise(y, 93., 48.)*rise(z, 804., 829.)
                  +4.3*rise(y, 67., 131.))
    # The HYMME front opens across X only. No YZ silhouette changes.
    x,y,z=np.moveaxis(p,-1,0)
    root=rise(np.abs(x),27.,48.)*rise(z,755.,791.)
    fold=14.3*root*rise(y,116.,57.)
    inside=rise(np.abs(x),44.,31.)*rise(y,37.,63.)*rise(y,113.,86.)*rise(z,799.,813.)
    p[...,0]+=np.sign(x)*(fold-14.*rise(y,78.,136.)-6.5*inside)
    return _bevel(p)


def _bevel(p):
    q=p.copy()
    x,y,z=np.moveaxis(p,-1,0)
    a=abs(x)
    seat=rise(y,39.,51.)*rise(y,72.,65.)*rise(z,821.,831.)
    outer=np.minimum(3.35,np.maximum(a+.48*(z-837.)-60.2,0.))
    inner=np.minimum(3.35,np.maximum(41.-a+.67*(z-837.),0.))
    roof=837.85-.14*np.maximum(61.-a,0.)
    q[...,0]+=np.sign(x)*seat*(.84*inner-.86*outer)
    q[...,2]-=.92*seat*np.maximum(z-roof,0.)
    return q


def chart(name):
    """Supply arc length and a seam-free angular vector in original mesh order."""
    if name != 'Horns':
        return None
    rows, cols = horn_rings()[1].shape[:2]
    s, j = np.indices((rows, cols)).reshape(2, -1)
    a = j * (2.*np.pi/cols)
    half = np.column_stack((s/rows, np.cos(a), np.sin(a)))
    # One fan point per horn. No stroke reaches it.
    return np.tile(np.vstack((half, (1., 0., 0.))), (2, 1))


def rim(s):
    """Release past the last silver ring, independent of horn length and pose."""
    return .92-.66*rise(s,.815,1.)


def _bend(x, half):
    """Integrated linear ramp: two straight shoulders with a tangent fillet."""
    q = np.clip(x+half, 0., 2.*half)
    return q*q/(4.*half)+np.maximum(x-half, 0.)


def _cuts(a, ca):
    # The V has a real corner. Its short outer tine lands on the same stroke.
    v = .260+.099*np.minimum(a,0.)-.062*np.maximum(a,0.)-.179*_bend(a-1.25,.16)
    v = np.maximum(.047,v)
    half = .0042+.0067*rise(a,1.06,1.40)+.0014*rise(a,-.38,-1.)
    yield v, half, rise(a,-1.34,-1.14)*rise(a,1.79,1.65)
    branch = v+.027*rise(a,1.44,.91)
    yield branch, .0037, .96*rise(a,.35,.53)*rise(a,1.35,1.20)

    # A single broad sweep is cleaner than a chain of short polyline chords.
    arch = .353+.027*a-.070*_bend(a-1.85,.27)-.105*_bend(-a-.12,.15)
    width = .00378-.00105*rise(a,-.48,-.03)*rise(a,1.56,.91)
    yield arch, width, rise(a,-1.35,-1.03)*rise(a,3.08,2.69)

    # Continuous around the tangent seam. Avoid a pair of floating rear hooks.
    sn = np.sin(a)
    yield .594+.025*sn*sn+.010*sn, .0037, .96-.20*rise(sn,.05,-.70)
    yield .786+.013*sn*sn-.010*ca, .00365, .94-.12*rise(sn,.04,-.60)


def _feather(s, width):
    # A taper in atlas texels, not screen-space antialiasing or a post blur.
    return (.00145+.13*width)*(1.-.25*rise(s,.43,.78))


def shade(name, rgb, p, n, *fields):
    """A near-black key, a turned plane and hand-pressured silver. No specular."""
    if name != 'Horns':
        return rgb
    s, ca, sa = fields
    a = np.arctan2(sa, ca)
    # The dorsal plane is intentionally quiet. Put the contrast into the cuts.
    plane = rise(ca, -.14, -.04)*rise(s, .046, .086)
    edge = rise(sa-.18*np.sin(7.*s), .56, .61)
    value = 8. + 2.*plane + 3.*plane*(1.-edge)*rise(ca, .43, .55)
    black = value[:, None] + np.array([0., 0., 1.])

    def pen(center, width, pressure):
        # Width is a half-span in material arc fraction; ~4 atlas pixels/grid.
        d = np.abs(s-center)
        aa = _feather(s, width)
        return rise(d, width+aa, width-aa)*pressure

    # Max coverage prevents hot dots where the silver arms meet.
    silver = np.maximum.reduce([pen(*cut) for cut in _cuts(a, ca)])
    return (black + (np.array([248., 248., 249.])-black)*silver[:, None])/255.
