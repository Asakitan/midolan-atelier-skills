"""Standing-space finishing wash for Midolan's six tailored panels.

Call after surface14. Work in sRGB paint values; the light is painted on
the rest cloth, never retraced in camera space or on an animated sleeve.
"""
import numpy as np


def _rise(v, lo, hi):
    t = np.clip((v-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _soft(x, width):
    return np.exp(-np.square(x/width))


def _mix(a, b, weight):
    return a+(b-a)*weight[..., None]


def _linen(depth):
    return [255., 253., 251.] - np.clip(depth, 0., 1.)[..., None]*[49., 61., 43.]


def _charcoal(light):
    return [20., 17., 21.] + np.clip(light, 0., 1.)[..., None]*[59., 55., 59.]


def _sleeve(ink, value, x, y, z, lateral, key):
    # Project onto the elbow's two tangents. The white binding is 79.2
    # units along the lower ray; its plane is not a horizontal Z cut.
    dx, dy, dz = x-72.4, y-6.55, z-528.73
    upper = .194*dx+.019*dy-.981*dz
    lower = .297*dx-.287*dy-.911*dz
    bend = _rise(upper, -24., 27.)
    arc = upper+bend*(lower-upper)
    across = dx-arc*(.194+.103*bend)
    depth = dy-arc*(.019-.306*bend)
    a = np.arctan2(across, -.736*depth)
    t = np.clip((arc+128.1)/207.3, 0., 1.)

    # A wide satin plane breaks over the elbow. Opposite flanks of a fold
    # catch light at different heights; neither follows a whole meridian.
    phase = 5.*a+.44*np.sin(a+.67*(1.-t))+.27*np.sin(2.*a-2.*t)+.73*t-.48
    crest = .5+.5*np.cos(phase)
    key = _rise(key, -.32, .82)
    field = _soft(t-.41-.13*np.sin(a-.35), .235)
    turn = _soft(t-.72+.08*np.sin(2.*a+.2), .14)
    sweep = _soft(t-.49-.20*np.sin(a+.74), .079)
    light = .18+.42*key+.105*crest-.22*_rise(t, .34, .105)
    light += key*(.22*field*crest+.14*turn*(1.-crest)+.075*sweep)
    light += .09*_rise(lateral, .32, .86)*_soft(t-.46, .30)
    pull = _rise(t, .73, .95)
    tuck = _soft(t-.915-.019*np.sin(2.*a), .047)
    light += pull*(.13*crest-.26*(1.-crest)**2)-.29*_rise(t, .921, .998)
    light += .31*tuck*key*(.5+.5*np.cos(phase-.48))**5
    # Retain the original ink and fine inward stitch. Compress the bright
    # plastic hooks over the black gather, not the thread on the inside seam.
    seam = _rise(-np.sin(a), .67, .90)*_rise(value, 73., 113.)*_rise(t, .96, .85)
    amount = (.52+.14*pull)*_rise(value, 16., 30.)*(1.-seam)
    return _mix(ink, _charcoal(light), amount)


def _cuff(ink, value, x, y, z, lateral, ny, key):
    dx, dy, dz = x-95.96, y+16.21, z-456.53
    t = np.clip((.297*dx-.287*dy-.911*dz)/47., 0., 1.)
    a = np.arctan2(dx-14.8*t, -.741*(dy+13.4*t))
    phase = 6.*a+.41*np.sin(2.*a+.36*t)+.28*t*np.sin(3.*a-.2)-.42*t
    crest = .5+.5*np.cos(phase)
    facing = lateral*np.sin(a)-ny*np.cos(a)
    # Fan the pale facets apart gradually below the black gathering stitch.
    dip = .20+.43*_rise(key, .72, -.32)+.58*_rise(t, .42, .015)
    dip += (.28+.26*t)*(1.-crest)**1.45
    dip -= .17*_soft(t-.65+.11*np.sin(a), .24)*crest
    relief = _linen(dip)
    valley = _rise(crest, .31, .045)*_rise(t, .04, .56)
    relief -= valley[..., None]*[38., 42., 34.]
    # Keep the binding, charcoal hem and inward return. Only the exterior
    # creases receive a half-tone between the white and the violet wash.
    face = _rise(facing, .08, .67)
    mask = _rise(value, 65., 168.)*_rise(t, 1., .82)
    return _mix(ink, relief, .48*face*mask)


def shade(name, rgb, points, normals):
    """Return independent Nx3 sRGB samples in [0,1], including partial UV tiles."""
    ink = np.asarray(rgb)*255.
    X, y, z = np.moveaxis(points, -1, 0)
    nx, ny, nz = np.moveaxis(normals, -1, 0)
    x, lateral = np.abs(X), np.sign(X)*nx
    key = -.235*nx-.813*ny+.533*nz
    value = ink @ np.array([.24, .68, .08])
    white = _rise(value, 126., 185.)
    if name == 'Sleeves':
        out = _sleeve(ink, value, x, y, z, lateral, key)
    elif name == 'Cuffs':
        out = _cuff(ink, value, x, y, z, lateral, ny, key)
    elif name == 'Collar':
        # Follow the ten yoke lobes and their turned rims. Leave the silver
        # thread between the charcoal shoulder and the warm white wing.
        a = np.arctan2(x/59.5, (.78-y)/43.3)
        r = np.hypot(x/59.5, (.78-y)/43.3)
        lobe = np.sin(5.*a)**2
        flow = _soft(r-.83+.044*np.sin(5.*a), .12)
        q = .14+.24*_rise(key, -.35, .81)+.23*_rise(r, .54, .88)
        q += .19*lobe*flow-.10*(1.-lobe)**3-.16*_rise(y, 7., 33.)
        q -= .28*_rise(x, 25., 10.)*_rise(-y, 12., 29.)
        velvet = _rise(value, 19., 31.)*_rise(value, 94., 67.)*_rise(r, .37, .57)
        out = _mix(ink, _charcoal(q), .56*velvet)
        wing = .13+.39*_rise(key, .75, -.4)+.33*_rise(z, 672., 684.)
        out = _mix(out, _linen(wing), .37*white*_rise(z, 659., 667.))
    elif name == 'Jabot':
        # Central cross, diamond clasp and striped bow are original paint.
        side = _rise(x, 4.15, 6.15)
        bell = .17+.49*_rise(key, .75, -.20)+.26*_rise(z, 655., 666.)
        bell += .32*_rise(value, 238., 176.)-.18*_soft(x-.54*(670.-z), 2.35)
        out = _mix(ink, _linen(bell), .46*side*white*_rise(z, 668., 660.))
    elif name == 'Torso':
        # Bright linen still reaches the sleeve socket. The scallop casts
        # onto the upper part; a short bias follows each existing waist dart.
        edge = 644.7-5.3*np.sin(5.*np.arcsin(np.minimum(1., x/59.5)))**2
        front = _rise(-y, 5., 25.)
        d = .14+.64*_rise(key, .81, -.41)+.26*_rise(z, 595., 576.)
        d += .41*_rise(z-edge, -18., -3.)+.17*_rise(lateral, .42, .92)
        d += front*(.31*_soft(x-18., 3.1)-.12*_soft(x-23., 3.7)*_soft(z-610., 16.))
        h = z-578.
        bias = x-16.8-.36*h+.003*h*h
        release = _rise(h, 0., 4.)*_rise(h, 24., 7.)*front
        d += release*(.18*_soft(bias, 1.3)-.15*_soft(bias-1.8, 1.02))
        out = _mix(ink, _linen(d), .43*white)
    elif name == 'Placket':
        # Lift the free lips with the slope of the actual leaf, not a band
        # repeated at fixed heights. Keep the disc glints and the stitched rail.
        u = _rise(x, 6.6, 17.6)
        tint = .16+.42*_rise(key, .72, -.24)+.23*_rise(nz, .1, -.57)
        tint += .23*_rise(value, 235., 183.)
        tint += .21*(1.-u)+.21*_rise(z, 620., 636.)+.17*_rise(z, 593., 578.)
        tint -= .17*_soft(u-.71+.12*nz, .24)*_rise(nz, -.24, .4)
        out = _mix(ink, _linen(tint), .42*white*_rise(x, 6.6, 8.1))
    else:
        return rgb.copy()
    return np.clip(out/255., 0., 1.).astype(rgb.dtype, copy=False)
