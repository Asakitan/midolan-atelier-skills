"""Pale silver, cool occlusion and a little reflected skin on the fitted locks.

The ink follows the same section coordinates as the drawing. No frame, camera,
UV island order, random sequence or batch extrema enter the colour field.
"""
from functools import lru_cache

import numpy as np


PEARL, SILVER, CLOUD, IRIS, SHADE, INK, BLUSH = np.array([
    [255, 253, 250], [242, 240, 246], [218, 213, 231], [188, 177, 207],
    [149, 133, 167], [90, 75, 108], [247, 202, 196],
], dtype=np.float32)/255.


@lru_cache(maxsize=3)
def chart(name):
    """Four columns in source vertex order: across, run, signed relief, lock ID.

    Both lips share their coordinates. The underside mirrors the width instead
    of wrapping a discontinuous U, so even the 7→0 triangle interpolates cleanly.
    """
    from cascade import back_paths
    from fringe import front_paths, LENS_U, LENS_H

    if name == 'HairBack':
        locks = back_paths()
    else:
        locks = [r for r in front_paths(None) if (r['group'] == 'bang') == (name == 'Bangs')]
    rows = []
    for i, lock in enumerate(locks):
        code = i+1 if name == 'Bangs' else 1+i//2
        if name == 'HairBack':
            code = 1+int(lock['name'].split('-')[-1])
        code *= lock['side']
        run = np.asarray(lock['s'])
        if lock['pointed']:
            run = run[:-1]
        sheet = np.empty((len(run), 8, 4), dtype=float)
        sheet[:, :, 0] = .5+.5*LENS_U
        sheet[:, :, 1] = run[:, None]
        sheet[:, :, 2] = LENS_H
        sheet[:, :, 3] = code
        rows.append(sheet.reshape(-1, 4))
        if lock['pointed']:
            rows.append(np.array([[.5, 1., 0., code]]))
    result = np.concatenate(rows)
    result.flags.writeable = False
    return result


def _rise(x, a, b):
    u = np.clip((x-a)/(b-a), 0., 1.)
    return u*u*(3.-2.*u)


def _soft(x, width):
    return np.exp(-np.square(x/width))


def _wash(c, tone, amount):
    c += (tone-c)*np.clip(amount, 0., 1.)[:, None]


def _mass(x, y, z, nx, ny, nz):
    """One broad crown shared by the outer shell and emerging rear locks."""
    c = np.broadcast_to(SILVER, (len(z), 3)).copy()
    a = np.abs(x)
    fall = _rise(z, 794., 341.)
    key = -.26*nx+.34*ny+.61*nz
    _wash(c, CLOUD, .11+.53*fall+.23*_rise(x, -65., 94.)-.09*key)
    # Under the mantle, close curls borrow shade from the neck and shoulders.
    cup = _rise(y, 155.-.38*a, 98.-.38*a)*_rise(z, 710., 590.)
    _wash(c, IRIS, .33*cup+.21*_rise(z, 490., 325.))
    # Seat the horns in a soft crescent, without painting a seam down the back.
    root = ((a-45.)/18.)**2 + ((z-784.)/22.)**2 + ((y-11.)/36.)**2
    _wash(c, SHADE, .66*_rise(root, 1.47, .34))
    arc = z-749.+.005*x*x-.10*x
    patch = _soft(arc, 8.)*_soft(x-13., 32.)*_rise(y, 26., 61.)
    _wash(c, PEARL, .54*patch)
    return c


def _fall(c, x, y, z, u, v, code, outer, seed):
    """Open a curved shadow on one side of each lock; stop before the curl."""
    a = np.abs(x)
    emerge = _rise(v, .09, .43)
    middle = emerge*_rise(v, 1.01, .68)
    core = _rise(a, 46., 16.)*_rise(y, 61., 96.)
    inside = np.where(code > 0., u, 1.-u)
    drift = np.cos(1.71*code-.4)
    width = (.21+.09*seed)*middle + .085*np.sin(5.*v+.6*code)
    cut = inside-width
    reach = middle*(1.-.83*core)
    _wash(c, IRIS, (.19+.13*drift)*middle+.64*reach*_rise(cut, .022, -.015))
    _wash(c, SHADE, .34*reach*_rise(cut, -.022, -.14))
    # A soft pearl flank and a shorter calligraphic return. The varying
    # cutoffs are attached to the lock, not to a horizontal band on screen.
    turn = v-.61-.13*seed
    flank = .64+.14*drift+.12*np.sin(4.8*v+.46*code)
    shine = .14*middle-.72*np.abs(turn)
    facet = _rise(np.abs(inside-flank)-shine, .038, -.012)
    _wash(c, SILVER, (.44+.14*seed)*middle*facet*outer)
    catch = np.abs(turn+.04)/.053+np.abs(inside-flank+.042)/.077
    _wash(c, PEARL, .63*_rise(catch, 1.22, .52)*outer*_rise(seed, -.33, .42))
    # Reserve a soft, asymmetric tapered line for the central overlapping
    # leaves. Mirrored razor cuts here would make a chevron through the hair.
    nib = .56+.19*np.sin(4.55*v+.31*code)+.17*seed
    taper = np.maximum(0., 1.-((v-.53-.15*seed)/.28)**2)*outer
    nib = inside-nib
    _wash(c, IRIS, .54*taper*_rise(np.abs(nib-.045)-.059*taper, .02, -.02))
    _wash(c, INK, (.29+.14*drift)*_soft(nib, .007+.008*taper)*taper)
    hook = v-.82+.10*(.43-inside)+.052*seed
    _wash(c, IRIS, .34*_rise(hook, -.019, .022)*_rise(v, 1., .92))
    _wash(c, BLUSH, .095*_rise(v, .72, 1.)*_rise(z, 615., 340.))
    stroke = _soft(np.minimum(u, 1.-u), .013)
    _wash(c, INK, .36*stroke*emerge*(1.-.75*core))


def _fore(c, name, x, y, z, u, v, code, outer, seed, value):
    # The broad light is carried across several bangs. Only a few nibs
    # split the band, with the brightest marks confined above the eyes.
    edge = np.minimum(u, 1.-u)
    line = z-771.+.004*x*x+.13*x
    if name == 'Bangs':
        cut = _rise(value, 228., 194.)*_rise(z, 773., 755.)
        _wash(c, IRIS, .78*cut)
        _wash(c, BLUSH, .31*cut*_rise(z, 764., 735.))
        _wash(c, CLOUD, .36*_rise(v, .42, .12))
        glitter = _soft(line-3.*seed+5.*(u-.5), 3.7)*_soft(u-.41-.16*seed, .24)
        _wash(c, PEARL, .96*glitter*outer*_rise(seed, -.84, .48))
        _wash(c, SHADE, .43*_rise(edge, .085, .017)*_rise(v, .28, .72))
        _wash(c, PEARL, .64*_soft(u-.21, .045)*_soft(v-.72, .125))
    else:
        inside = np.where(code > 0., u, 1.-u)
        turn = _rise(v, .60+.08*seed, .93)
        cup = _rise(inside, .49-.21*v, .12-.15*v)
        _wash(c, IRIS, .47*cup*_rise(v, .10, .56)+.43*turn)
        _wash(c, CLOUD, .35*_rise(value, 220., 176.))
        _wash(c, SHADE, .28*turn*_rise(inside, .39, .12))
        slit = inside-.30-.16*np.sin(4.3*v+.45*code)
        lean = v-.58-.13*seed
        _wash(c, IRIS, .45*_rise(slit, .04, -.022)*_soft(lean, .26))
        _wash(c, SHADE, .61*_soft(slit, .022)*_soft(lean, .19))
        glint = np.abs(slit-.21)/.103+np.abs(lean)/.11
        _wash(c, PEARL, (.61+.22*seed)*_rise(glint, 1.16, .65)*outer)
        _wash(c, BLUSH, .16*_rise(z, 748., 685.)*_rise(y, -6., -38.))


def shade(name, rgb, points, normals, s=None, v=None, h=None, k=None):
    """Return sRGB 0..1 in the neutral standing frame, before any joint motion."""
    x, y, z = points.T
    nx, ny, nz = normals.T
    value = 255.*(.23*rgb[:, 0]+.68*rgb[:, 1]+.09*rgb[:, 2])
    if name == 'HairSilk':
        c = rgb.copy()
        _wash(c, CLOUD, .32+.26*_rise(value, 193., 123.))
        return c

    c = _mass(x, y, z, nx, ny, nz)
    if name == 'HairShell':
        lining = _rise(value, 182., 163.)*_rise(ny, .19, -.15)*_rise(z, 783., 705.)
        # A shallow shell catches pale reflected light under the jaw.
        # Break up the cloak of inner hair in swept, not vertical, channels.
        rib = np.abs(x)+.083*(z-586.)+5.4*np.sin((z-586.)/41.)
        slip = np.sin(.167*rib+.3*np.sin(.062*rib))
        shadow = .72-.32*_soft(z-687.,41.)+.12*slip
        _wash(c, SHADE, shadow*lining)
        _wash(c, SILVER, .17*lining*_rise(slip,-.76,-1.))
        _wash(c, BLUSH, .125*lining*_soft(z-685., 52.))
        return c

    if s is None:
        _wash(c, IRIS, .48*_rise(value, 217., 153.)*_rise(y, 106., 26.))
        return c
    code = np.rint(k)
    seed = np.sin(2.39996*code+.46)
    outer = _rise(h, -.19, .16)
    if name == 'HairBack':
        _fall(c, x, y, z, s, v, code, outer, seed)
    else:
        _fore(c, name, x, y, z, s, v, code, outer, seed, value)
        if name == 'HairFront':
            _wash(c, rgb, .46*_rise(z, 762., 805.))

    under = (1.-outer)*_rise(v, .03, .25)
    _wash(c, SHADE, (.60+.17*_rise(y, -40., 119.)-.23*_rise(v, .73, 1.))*under)
    _wash(c, BLUSH, under*(.11+.19*_soft(z-685., 62.)*_rise(y, 62., -20.)))
    # Keep only the original fine ink, excluding the old central V pigment.
    ink = _rise(value, 145., 69.)
    if name == 'HairBack':
        ink *= 1.-.86*_rise(np.abs(x), 46., 21.)*_rise(z, 358., 423.)
    _wash(c, INK, .83*ink)
    return c
