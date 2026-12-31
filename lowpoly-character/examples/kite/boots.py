"""Kite's stockings and Mary Janes. Drawing stations (x, v down, z forward).

One sewn grid per leg. The throat, raised strap, buckle and welt have their
own edges, not overlapping shells. The sole closes across the arch, not to
a single central pole. This is the standing costume, not a deforming rig.
"""
import numpy as np

from charfit.volumes import loft, measure_sections


def _ease(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _rail(stations):
    # Keep the fitted calf extents. Turn the last instep station into a
    # short round toe box; the widest point is forward of the midsole.
    toe = [[846., 17.55, 10.9, 15.05, 47.28, -25.35],
           [849., 17.50, 12.4, 15.18, 50.55, -25.38],
           [852., 17.50, 12.98, 15.20, 51.36, -25.40]]
    v, x, z, w, front, rear = np.vstack((stations, toe))[::-1].T
    rows = np.column_stack([135.-v, x, z, 2.*w, front-z, z-rear])
    y, x, z, width, high, low = measure_sections(loft(rows, 8, subdivisions=2)[0])[::-1].T
    return 135.-y, (x, z, width/2., z+high, z-low)


def _stocking(stations):
    levels, rails = _rail(stations)
    # Insert narrow gold inlay columns on the two matching halves. Sector
    # zero is the front. Negative sectors return along the inside of the foot.
    half = np.sort(np.r_[np.arange(25.), 7.33, 8.22, 9.12, 9.45])
    k = np.r_[half, -half[-2:0:-1]]
    c, s = np.cos(k*np.pi/24.), np.sin(k*np.pi/24.)
    edge = .5*(k + np.r_[k[1:], 0.])
    edge[len(half)-1] -= 24.
    j = abs(k)
    fore = np.interp(j, np.arange(25), [
        0., 4., 7.4, 10.1, 12.1, 13.55, 14.50, 14.96, 15.2, 15.17,
        14.82, 14.16, 13.26, 12.31, 11.64, 11.34, 11.48, 11.67,
        11.43, 10.46, 9.0, 7.23, 5., 2.53, 0.])
    fore *= np.sign(s)/15.2
    shift = 3.22*_ease(j, 10., 20.) - .92*_ease(j, 7., 0.)

    def ring(v, relief=0., gleam=None):
        x, z, w, front, rear = (np.interp(v, levels, r) for r in rails)
        t = _ease(v, 813., 851.)
        if gleam is not None:
            # Redistribute the front light's columns; the silhouette is locked.
            angle = np.where((k >= 1.) & (k <= 3.), gleam, k)*np.pi/24.
            a, b = np.cos(angle), np.sin(angle)
        else:
            a, b = c, s
        u = x + shift*t + w*(b + (fore-b)*t) + b*relief
        d = z + a*np.where(a > 0., front-z, z-rear) + a*relief
        return np.column_stack((u, 135.-v+0.*c, d))

    rings, groups = [], []
    def add(row, paint):
        if rings:
            groups.extend(np.broadcast_to(paint, k.shape).tolist())
        rings.append(row)

    # The hem shadow is a separate curved cut. A pale narrow front plane
    # ends before the ankle instead of drawing a long specular cylinder.
    socks = np.where((edge < -6.) | (edge > 11.), 'linen', 'sock').astype(object)
    socks[(edge < -9.) & (edge > -18.)] = 'sock_fold'
    for v in levels[(levels <= 812.) & (np.arange(len(levels)) != 1)]:
        level = v + (4.6*s - 3.2*c)*_ease(v, 610., 626.)*_ease(v, 650., 626.)
        shade = socks.copy()
        gleam = None
        if v <= 626.:
            shade[:] = 'sock_fold'
        elif 638. <= v <= 760.:
            t = (v-638.)/122.
            gleam = 2.5-t + (k-2.)*(.10+2.8*t*(1.-t))
            if v > 638.:
                shade[(edge > 1.) & (edge < 3.)] = 'white'
        add(ring(level, gleam=gleam), shade)

    # Lay the strap across the white instep, ending at the side of the
    # shoe. Vary the throat height along the same rail to avoid a saw cut.
    lip = 836.2 + 5.3*s*s - 6.4*_ease(j, 14., 22.)
    drop = np.minimum(j/14., 1.)**2.3
    top = 817.4 + (lip-5.8-817.4)*drop
    strap = abs(edge) < 14.
    trim = (edge > 7.) & (edge < 9.45)
    gold = (k >= 7.) & (k <= 9.45)
    for i, t in enumerate((0., .11, .23, .76, .89, 1.)):
        relief = (0., .46, .58, .58, .46, 0.)[i]*_ease(j, 17., 12.)
        relief += gold*(.25 if 1 <= i <= 4 else 0.)
        color = np.where(strap, ('sock','crease','leather','midnight','leather','deep')[i], 'boot').astype(object)
        if i == 0:
            color = socks
        elif i == 1:
            color[:] = 'crease'
        if i in (2, 4):
            color[trim] = 'accent' if i == 2 else 'gold_edge'
        if i == 3:
            color[trim & ((edge < 7.33) | (edge > 9.12) |
                          ((edge > 8.) & (edge < 8.22)))] = 'accent'
        add(ring(top + t*4.9, relief), color)
    under = np.where(strap, socks, 'boot')
    add(ring(.5*(top+4.9+lip)), under)
    add(ring(lip), under)
    add(ring(lip+.72, .38), np.where(strap, 'crease', 'boot'))
    shoe = np.where(abs(edge) < 13., 'midnight', 'boot')
    stroke = np.clip((k-1.)*(6.-k)/6.25, 0., 1.)
    roll = .47 - .11*np.clip((k-1.)/5., 0., 1.)
    add(ring(lip+(roll-.12*stroke)*(852.-lip), .39), shoe)
    add(ring(lip+(roll+.045+.061*stroke)*(852.-lip), .19),
        np.where((edge > 1.) & (edge < 6.), 'leather', shoe))
    add(ring(847.), shoe)
    add(ring(849.), shoe)
    last = ring(852.)
    add(last, shoe)

    # Two load patches at v=861: rear and ball. The waist of the outsole
    # rises between them; a small rocker lifts only the end of the toe.
    for inset, lift, color in ((.12, 4., 'boot'), (.24, 3.45, 'leather'),
                                (1.18, 1.45, 'deep'), (3.45, 0., 'crease')):
        p = last.copy()
        p[:, 0] -= inset*s
        z = p[:, 2] - .86*inset*c
        arch = _ease(z, -10., -3.)*_ease(z, 19., -2.)
        p[:, 1] = 135.-861. + 4.15*arch + 3.12*_ease(z, 38., 53.) + lift
        p[:, 2] = z
        add(p, color)
    return np.array(rings), groups


def boots(figure):
    """Two independent, closed meshes on the common standing base."""
    rings, paint = _stocking(figure['leg'])
    n, m, _ = rings.shape
    a = np.arange((n-1)*m).reshape(-1, m)
    b = np.roll(a, -1, axis=1)
    faces = list(np.stack((a, b, b+m, a+m), -1).reshape(-1, 4))
    top, last = n*m, (n-1)*m
    faces.extend([top, (i+1) % m, i] for i in range(m))
    paint += ['sock_fold']*m
    for i in range(m//2):
        corners = (i, i+1, m-i-1, (m-i) % m)
        faces.append([last+j for j in dict.fromkeys(corners)])
        paint.append('crease')
    points = np.vstack([rings.reshape(-1, 3), rings[0].mean(axis=0)])
    # Ring order follows the drawing downward. Reflection reverses it.
    yield 'Leg.L', 'Base', paint, (points, [[f[0], *f[:0:-1]] for f in faces])
    yield 'Leg.R', 'Base', paint.copy(), (points*[-1., 1., 1.], faces)
