"""Dress study in the character's rest space: +x right, +y back, +z up.

The same sections drive the support, applique and contact shadows.  Param.u is
azimuth from centre front (or across a flat panel), Param.v runs down the cloth.
Only the hem and features that change the silhouette need extra mesh loops.
"""
from math import cos, pi, sin, tau

import numpy as np

import bodice
from proportions import bands, height
from lowpoly import Shape, oval
from linen import (BELL, BUTTONS as _BUTTONS, PLEATS as _PLEATS,
                   _HEM, _WAIST, _skirt_fold, _point,
                   SKEW as _SKEW, TIE_KNOT, TIE_LINE, TIE_WING, YOKE, cape, lapel, leaf, rim)
from paint import _fade as fade, _soft as soft, _wash as wash, rgb
from sleeve import _sleeve, _satin, _flounce


def _sew(shape, rows, material, *, closed=True, levels=None):
    """Sew from neck towards hem. Keep paint positions independent of row density."""
    start = len(shape.f)
    ids = shape.grid(rows, material, close=closed)
    n = len(rows[0]) - int(not closed)
    if levels is None:
        distance = np.linalg.norm(np.diff(rows, axis=0), axis=2).mean(axis=1)
        levels = np.r_[0., distance.cumsum() / distance.sum()]
    for index in range(start, len(shape.f)):
        i, j = divmod(index - start, n)
        u, w = j / n, (j + 1) / n
        a, b = levels[i:i + 2]
        shape.f[index] = shape.f[index][::-1]
        shape.uv[index] = [(u, b), (w, b), (w, a), (u, a)]
    return ids


def _finish(shape, ring):
    shape.seams.extend(zip(ring, ring[1:] + ring[:1]))


def _torso():
    shape = Shape('Torso')
    rows = [bodice.section(z) for z in bodice.levels()]
    n = len(rows[0])
    # Exactly twelve intervals from the placket to each visible cloth seam.
    ids = _sew(shape, rows, lambda i,j: 'shirt' if min(j,n-1-j) < 12 else 'black')
    shape.ladder(ids[-1], 'black')
    return shape


def _collar():
    shape = Shape('Collar')
    flap = [[lapel(i/5,j/7) for i in range(6)] for j in range(8)]
    _sew(shape, flap, 'white', closed=False)
    shape.mirror()
    # Build the white stand and the cape on one, shared row of vertices.
    # A separate flared tube will cut an irregular black line into the white
    # stand as soon as the camera is no longer exactly level.
    # Additional samples lie on the two sides of every scallop.
    angles = [pi * (j + p) / 5 for j in range(10)
              for p in (0., .042, .15, .31, .50, .69, .85, .958)]
    levels = [t for t, *_ in YOKE[:-1]] + [.956, 1.]
    rows = [[(15.58 * sin(a), .86 - 19.44 * cos(a), 637.1) for a in angles]]
    rows.extend([cape(t, a) for a in angles] for t in levels)
    rows.append([cape(1., a, -1.5) for a in angles])
    ids = _sew(shape, rows, lambda i, j: 'shirt' if i < 2 else
               ('fold' if i == len(rows) - 2 else 'black'), levels=[-.055] + levels + [1.])
    _finish(shape, ids[-2])
    return shape


def _bow(shape):
    """Fold both ribbon wings around the bell's throat; inset the pale clasp."""
    sections = []
    for j, (upper, lower) in enumerate(zip(TIE_WING[:3], reversed(TIE_WING[3:]))):
        # Keep the broad upper lip and pinch the central fold into the binding.
        section = []
        for t, d in ((0., 0.), (.31, -.88), (.56, .05), (.78, -.62),
                     (1., 0.), (.97, 1.26), (.58, 1.8), (.04, 1.32)):
            x, y, z = (1 - t) * np.array(upper) + t * np.array(lower)
            section.append((x, y + d * (1 + .23 * j), z))
        sections.append(section)
    ids = _sew(shape, sections, 'fold')
    shape.ladder(ids[0], 'black')
    shape.ladder(ids[-1], 'black')
    shape.mirror()
    outline = np.asarray(TIE_KNOT)
    base = outline.mean(axis=0)
    rings = [base + (outline - base) * scale + (0., depth, 0.)
             for scale, depth in ((.9, 3.), (1., 0.), (.71, -.85), (.62, -1.18))]
    ids = _sew(shape, rings, lambda i, j: 'black' if i < 2 else 'shirt')
    shape.ladder(ids[0], 'black')
    shape.ladder(ids[-1], 'shirt')
    _finish(shape, ids[1])


def _jabot():
    """Swept-out linen bell. Its raised front lip reveals the shaded inside."""
    shape = Shape('Jabot')
    _bow(shape)
    n = 28
    rows = [[rim(profile,tau*j/n) for j in range(n)] for profile in BELL]
    ids = _sew(shape, rows, lambda i, j: 'white' if i < 5 else ('trim' if i == 5 else 'shade'))
    shape.ladder(ids[0], 'white')
    _finish(shape, ids[5])
    return shape


def _placket():
    shape = Shape('Placket')
    # Each box pleat is caught beneath the placket. Its lower lip stands proud
    # of the next, recessed fold. Keep v local to a single leaf for inking.
    levels = (0., .19, .45, .7, .92, 1.)
    u,t = np.meshgrid((0., .23, .55, .84, 1.),levels)
    for i in range(len(_PLEATS)-1):
        rows = leaf(i,u,t)
        _sew(shape, rows, 'white', closed=False, levels=levels)
    shape.mirror()
    trim = ((-7.4,.48), (-6.4,bodice.BAND), (0.,bodice.BAND+.09),
            (6.4,bodice.BAND), (7.4,.48))
    x,d = np.asarray(trim).T
    rows = bodice.attached(x,bodice.BAND_LEVELS[:,None],d)
    _sew(shape,rows,'shirt',closed=False)
    for z in _BUTTONS:
        # True disc on the local tangent, rather than a bent oval on global Z.
        theta = np.arange(16)*tau/16
        rows = [bodice.button(z,r,d,theta) for r,d in bodice.BUTTON_PROFILES]
        ids = _sew(shape, rows, 'button')
        shape.ladder(ids[0], 'button')
        shape.ladder(ids[-1], 'button')
    return shape


def _skirt():
    shape = Shape('Skirt')
    rows, levels = [], []
    n = 80
    for z, half, front, back in _WAIST + _HEM:
        t = max(0., (457 - z) / 246)
        cy = (front + back) / 2
        row = []
        for i, (x, y, _) in enumerate(oval(n, -half, half, front, back, z, 2.05)):
            a = tau * i / n
            wave = cos(_skirt_fold(a, t))
            pleat = wave + .24 * (1 - wave ** 2)
            scale = 1 + (.034 + .008 * cos(3 * a)) * t * (1.55 - .55 * t) * pleat
            side = sin(a) ** 2
            # A bell rolls under towards the lining. Raising the flanks by
            # themselves turns a front-view scallop into an arch in profile.
            lift = 2.6 * side + 3.1 * sin(2 * a) ** 2
            lift -= (2.85 + 1.19 * cos(3 * a)) * (1 - .19 * side) * pleat
            lift += 1.15 * sin(2 * a) * sin(5 * a)
            belt = 1.9 * cos(a) ** 2 if z >= 498 else -_point(x, y) if 457 <= z <= 460 else 0.
            row.append((x * scale, cy + (y - cy) * scale, z + t ** 3 * lift + belt))
        rows.append(row)
        levels.append((500 - z) / 289)
    rows.append([(.989 * x, cy + (y - cy) * .989, z + .57) for x, y, z in rows[-1]])
    # Turn the waistband back towards the tucked-in shirt at its actual
    # centre of depth, so the edge stays legible from above and in profile.
    mid = (_WAIST[0][2] + _WAIST[0][3]) * .5
    rows.insert(0, [(.973*x, mid+.973*(y-mid), z+.32) for x,y,z in rows[0]])
    ids = _sew(shape, rows, lambda i, j: 'trim' if i in (0, len(rows)-2) else
               ('fold' if i < len(_WAIST) else 'black'), levels=[0.] + levels + [1.])
    for ring in (ids[1], ids[2], ids[4], ids[len(_WAIST)], ids[-2]):
        _finish(shape, ring)
    return shape


def parts():
    return [_torso(), _collar(), _jabot(), _placket(), _sleeve(False), _sleeve(True), _skirt()]


# Colours are sRGB, the same convention as the shared atlas. Reserve the strongest
# dark-to-light edges for the face; even a white binding picks up a violet bounce.
_INK, _WOOL, _FACET, _SATIN = map(rgb, ('#151214', '#2B2829', '#484245', '#766B6F'))
_IVORY, _LINEN, _SHADE, _PIPING = map(rgb, ('#FFFDFC', '#F9F4F5', '#D7C7D9', '#9D879F'))
_THREAD, _CHARCOAL = map(rgb, ('#D4C5CE', '#41323F'))
_CAPE_EDGE = np.array([cape(1., a) for a in np.linspace(0., .8, 64)]).T


def _blouse(c, m, x, y, z, u, v):
    # The white panel ends on the turning edge of the rib cage. The two
    # separate panels share the exact seam; do not colour by world X or Y.
    up=height(z)
    sx,_=bands(z)
    side=np.abs(x)*sx
    b=bodice.chart(up)[2]
    if m!='shirt':
        c[:]=_WOOL
        near=fade(y,10.,-25.)
        wash(c,_FACET,.53*near*soft((side-b)-4.,2.7)*fade(z,500.,538.))
        wash(c,_INK,.76*fade(z,531.,498.)+.42*soft(side-b,1.9)*near+.57*fade(y,0.,27.))
        wash(c,_THREAD,.48*soft(side-b-1.25,.30)*near*fade(z,583.,558.))
        return

    n=bodice.outward(x*sx,up)
    light=n@np.array([-.235,-.813,.533])
    # Estimate clearance along the surface, not the foreshortened front X.
    edge=(b-side)/np.sqrt(np.maximum(.10,1.-n[:,0]**2))
    c[:]=_LINEN
    wash(c,_IVORY,.96*fade(light,.42,.8))
    wash(c,_SHADE,.86*fade(light,.54,.42)+.16*fade(light,.75,.37))
    wash(c,_IVORY,.83*soft(light-.886,.105)*soft(side-23,10))
    # The shoulder cast follows a scallop. Two different short darts at the
    # waistband release before they reach the projecting plane of the blouse.
    hem=np.interp(np.abs(x),_CAPE_EDGE[0],_CAPE_EDGE[2])
    wash(c,_PIPING,.62*fade(z-hem,-14,-6)+.46*fade(up,585.,575.)
         +.43*fade(side,21.,17.)+.59*fade(edge,4.5,1.1))
    t=up-576.
    for start,angle,run in ((16.95,.39,21.),(20.7,.54,14.)):
        d=side-start-angle*t+.0045*t*t
        pressure=fade(t,-3.,2.)*fade(t,run,run*.24)
        wash(c,_IVORY,pressure*.95*soft(d+1.02,.86))
        wash(c,_CHARCOAL,pressure*.82*soft(d,.21+.12*pressure))
    wash(c,_INK,.98*soft(edge,.68))


def _yoke(c, m, x, y, z, u, v):
    if m == 'white':
        c[:] = _IVORY
        wash(c, _SHADE, .78 * fade(v - .31 * u, .52, .44) + .32 * fade(u, .48, .92))
        wash(c, _PIPING, .47 * soft(x, 6) + .36 * soft(u, .06))
        border = np.minimum(np.minimum(u, 1 - u), 1.6 * (1 - v))
        wash(c, _CHARCOAL, .97 * fade(border, .068, .012))
    elif m == 'shirt':
        c[:] = _SHADE
        wash(c, _IVORY, fade(y, 8, -22))
        wash(c, _PIPING, .89 * soft(z - 636.82, .54))
        wash(c, _CHARCOAL, .72 * fade(v, .146, .17))
    elif m == 'fold':
        c[:] = _INK
    else:
        a = tau * u
        crown = np.abs(np.sin(5 * a))
        c[:] = _WOOL
        wash(c, _FACET, (.37 + .48 * crown) * fade(v + .10 * crown, .66, .71))
        wash(c, _INK, .77 * fade(v, .78, .21) + .46 * fade(y, 0, 32)
             + .73 * fade(np.abs(x), 9 + 19 * v, 4 + 18 * v) * (y < -20))
        wash(c, _THREAD, (.49 + .26 * crown) * soft(v - .974, .012))
        wash(c, _INK, fade(v, .981, 1.))


def _bell(c, m, x, y, z, u, v):
    if m in ('black', 'fold', 'shirt'):
        c[:] = _INK
        if m == 'fold':
            h = z - np.interp(np.abs(x), *np.array(TIE_LINE).T[[0, 2]])
            wash(c, _FACET, .73 * fade(u, .35, .08))
            wash(c, _THREAD, (u < .5) * fade(np.abs(h), 1.06, .53))
        elif m == 'shirt':
            c[:] = _IVORY
            wash(c, _SHADE, .96 * fade(x - .2 * (z - 619), -.12, .32))
        return
    if m != 'white':
        c[:] = _CHARCOAL if m == 'trim' else _PIPING
        if m == 'shade':
            wash(c, _CHARCOAL, .86 * fade(z, 591, 599))
        return
    c[:] = _LINEN
    a = tau * u
    front = np.cos(a)
    wash(c, _SHADE, .87 * fade(front, .82, .67) + .71 * fade(z, 611, 616))
    wash(c, _PIPING, .80 * fade(front, .37, -.20) + .36 * fade(z, 612, 616))
    wash(c, _IVORY, .88 * soft(np.sin(a) + .28, .16) * (front > 0))
    wash(c, _INK, fade(z, 619., 621.))
    wash(c, _CHARCOAL, .95 * soft(z - 594.5 - 4.7 * front, .50))
    # Union of stem and crossbar in the local frontal coordinates, not a
    # camera projection. A fine dark outline surrounds a light thread core.
    stem = np.maximum(np.abs(x) - 1.10, np.abs(z - 607.6) - 5.95)
    bar = np.maximum(np.abs(x) - 3.62, np.abs(z - 609.5) - 1.08)
    d = np.minimum(stem, bar)
    wash(c, _INK, (front > .50) * fade(d, .28, -.12))
    wash(c, _IVORY, (front > .50) * fade(d, -.53, -.86))


def _ruffle(c, m, x, y, z, u, v):
    if m in ('button','shirt'):
        sx,sy=bands(z)
        X,Y,Z=x*sx,1.+sy*(y-1.),height(z)
        # Project each sample onto the local raised button plane. The button
        # is pitched over the cloth; its glint and shadow must tilt with it.
        tangents=[]
        for z0 in _BUTTONS:
            level=height(z0)
            n=bodice.outward(0.,level)
            tangents.append((Y-bodice.surface(0.,level))*n[2]-(Z-level)*n[1])
        T=np.stack(tangents)
        h=T[np.abs(T).argmin(axis=0),np.arange(len(x))]
        if m=='button':
            c[:]=_INK
            wash(c,_FACET,.85*soft(X,2.1)*soft(h,2.1))
            wash(c,_THREAD,.88*soft(X+.9,.66)*soft(h-.98,.48))
            return
        c[:]=_LINEN
        wash(c,_SHADE,.66*fade(np.abs(x),4,7)+.61*fade(Z,605.,584.))
        wash(c,_CHARCOAL,.92*soft(np.abs(x)-6.45,.52))
        wash(c,_PIPING,.75*fade(np.hypot(X-.28,h+.52),4.2,2.2))
    else:
        c[:]=_LINEN
        # A fan of pressure lines, white across the lifted plane and lilac
        # underneath. Its edges respond to the actual lip, not to a z stripe.
        # Undo the fall of the leaf to sample its bias at the sewn edge.
        index = np.searchsorted(-_PLEATS[1:],-z)
        tilt = np.asarray(_SKEW)[np.clip(index,0,len(_SKEW)-1)]
        pinch = v - .31 - .1 * u - tilt * (.56 * u - .14)
        reach = fade(u, .76, .44)
        wash(c, _IVORY, .94 * fade(u, .15, .66))
        wash(c, _SHADE, .83 * fade(v - (.15 - .15 * tilt) * u, .53, .63) + .69 * fade(u, .32, .04))
        wash(c, _PIPING, .78 * reach * fade(np.abs(pinch), .22 - .1 * u, .12 - .09 * u)
             + .58 * fade(v, .26, .04))
        wash(c, _IVORY, .63 * reach * soft(pinch + .14, .066))
        wash(c, _CHARCOAL, .86 * (soft(pinch, .032) * reach + fade(u, .951, .996)
                                    + fade(v, .93, .987)))
    wash(c, _PIPING, .63 * fade(z, 575, 586) + .33 * fade(z, 507, 498))


def _wool(c, m, x, y, z, u, v):
    c[:] = _WOOL
    if m == 'trim':
        c[:] = _INK
        return
    if m == 'fold':
        notch = _point(x, y)
        wash(c, _FACET, .61 * soft(z - 481, 18) * soft(x - 16, 40))
        wash(c, _SATIN, .42 * fade(np.abs(x) + .17 * (z - 478), 40, 44) * (y < -12))
        wash(c, _INK, .85 * fade(z + notch, 468, 460) + .85 * fade(v, .015, .004))
        wash(c, _THREAD, .51 * soft(z - 461.4 + notch, .59))
        # Two columns of inset gunmetal buttons. Reserve the bright glints
        # for the blouse above; the waist stays one uninterrupted dark shape.
        dx = np.abs(x) - 21
        dz = np.abs(z - 479.5)
        r = np.hypot(dx, dz - 8.4)
        wash(c, _INK, (y < 0) * fade(r, 3.16, 2.45))
        wash(c, _SATIN, (y < 0) * .82 * fade(r, 2.08, 1.46))
        h = dz - 8.4
        h = np.where(z > 479.5, h, -h)
        wash(c, _THREAD, (y < 0) * .72 * soft(r - 1.84, .43) * fade(dx - h, 1., -2.))
        wash(c, _THREAD, (y < 0) * .64 * soft(dx + .51, .71) * soft(h - .68, .43))
        return
    t = np.clip((289 * v - 43) / 246, 0., 1.)
    a = tau * u
    peak = .5 + .5 * np.cos(_skirt_fold(a, t))
    bright = .62 + .19 * np.cos(a - .48) + .16 * np.cos(4 * a - .6)
    facet = fade(peak, .78 - .29 * t, .84 - .28 * t)
    wash(c, _FACET, bright * (.76 * facet + .14 * peak ** 2) * fade(t, .04, .46))
    wash(c, _SATIN, .12 * bright * peak ** 7 * soft(t - .61, .34))
    wash(c, _INK, .78 * fade(t, .18, 0.) + .57 * fade(peak, .29, .10)
         + .38 * fade(y, 28, 105) + .63 * soft(np.abs(x) - 91, 19) * soft(z - 385, 58))
    wash(c, _SATIN, .20 * bright * soft(t - .958, .010))
    wash(c, _INK, .68 * fade(t, .965, 1.))


PAINT = {'Torso': _blouse, 'Collar': _yoke, 'Jabot': _bell, 'Placket': _ruffle,
         'Sleeves': _satin, 'Cuffs': _flounce, 'Skirt': _wool}
