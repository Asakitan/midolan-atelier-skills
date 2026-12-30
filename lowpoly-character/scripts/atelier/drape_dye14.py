"""Soft charcoal wool on the standing skirt. Inputs and output are sRGB."""
import numpy as np

from drape14 import T, fold


def _ease(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _mix(a, b, weight):
    return a + (b-a)*weight[:, None]


def shade(rgb, points, normals, row, u, hem):
    """Repaint only below the four studs. Each sample is independent of its UV tile."""
    out = rgb.copy()
    active = row > 5.
    if not np.any(active):
        return out

    r = row[active]
    z = points[active, 2]
    nx, ny = normals[active, :2].T
    a = 2.*np.pi*(u[active] % 1.)
    ca, sa = np.cos(a), np.sin(a)
    t = np.interp(r, np.arange(len(T)), T)
    phase = fold(a, t)

    # Read only the sideways turn of the normal: its vertical component
    # changes rapidly across the lip. The old fixed-height glint is gone.
    face = .5+.5*(.94*ca-.32*sa)
    roll = (nx*ca+ny*sa)*(1.-_ease(r, hem-1.8, hem))
    key = .42+.36*face+.14*np.cos(3.*a-.55-.48*t)+.08*np.cos(2.*a+.72*t)
    release = _ease(t, .055+.05*np.cos(3.*a-.2), .38+.11*np.sin(2.*a+.6))
    crest = .5+.5*np.cos(phase+.22*sa-.11)
    threshold = .67-.26*t+.095*np.sin(3.*a+.45*t)
    ridge = .43*crest+.57*_ease(crest, threshold-.21, threshold+.21)
    hollow = (1.-crest)**1.65

    # Two short, offset strokes on opposite flanks of a broad fold.
    # Their ends fall at different heights instead of outlining each pleat.
    peak = .56+.24*np.sin(4.*a-.4)
    glint = (.5+.5*np.cos(phase-.83+.7*t))**11 * np.exp(-((t-peak)/.21)**2)
    tuck = (.5+.5*np.cos(phase+1.17+.46*np.sin(3.*a-t)))**26 * np.exp(-((t-peak)/.30)**2)
    # A narrow fold springs from the waistband, flattens out, and leaves
    # a soft half-tone on its neighbouring bias. This is not a pinstripe.
    bend = phase-.62*t+.39*np.sin(3.*a+.4)
    catch = (.5+.5*np.cos(bend-.96))**19
    seam = (.5+.5*np.cos(bend-1.55))**18
    origin = .21 + .06*np.cos(5.*a-.12)
    stress = (.6+.4*np.sin(3.*a+.8)**2)*np.exp(-((t-origin)/.23)**2)*_ease(t, .006, .105)
    light = .078+.275*_ease(524.-z, 1., 68.)+.106*face
    light += stress*(.1*catch - .113*seam)
    light += release*(key*(.414*ridge+.22*glint-.105*tuck)-.213*hollow-.14*roll*(sa+.28*ca))
    light -= .08*_ease(t, .64+.06*np.sin(5.*a), 1.)

    # Broken thread on the raised ridges, registered to the scalloped edge.
    light += .095*key*crest**2*np.exp(-((r-hem+.025)/.13)**2)
    wool = _mix(np.array([22.,18.,24.]), np.array([76.,70.,77.]), np.clip(light, 0., 1.))

    # Finish the falloff on the deep lining panel; the last UV strip is
    # only 1–2 texels tall and carries the same soft shade as its neighbour.
    depth = _ease(r, hem+.68, hem+2.)
    lining = _mix(np.array([36.,31.,38.]), np.array([21.,18.,24.]), depth)
    lining += ((5.5-3.2*depth)*np.cos(phase)+2.*face)[:, None]
    lining += ((1.-depth)*(.6+.4*np.sin(a*2.-.34))*4.1)[:,None]*[.77,.82,1.1]
    dye = _mix(wool, lining, _ease(r, hem, hem+1.))
    out[active] = _mix(out[active], dye/255., _ease(r, 5., 6.5))
    return out
