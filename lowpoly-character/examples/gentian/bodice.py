"""Gentian: princess seams, standing collar and the laced waist.

Drawing-chart coordinates throughout: front x, common height v (down),
profile u (smaller means nearer the front). All the numbers are local to
this costume; they are neither skin measurements nor anthropometric ratios.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin, tube, lathe


# v, centre x, half width, anterior, plane of greatest width, posterior,
# shaping exponent. Take the contact surface *behind* the attached flowers.
# Side depths under the sleeves are construction choices. In particular an
# armhole stripe is not the lateral extent of the underlying jacket.
_CUT = np.array([
    [191, 277.0, 16.8, 653.7, 668.5, 682.0, 1.00],
    [196, 277.0, 20.8, 652.0, 668.5, 685.8, 1.00],
    [200, 277.1, 27.6, 650.7, 668.7, 686.9, 1.00],
    [204, 277.1, 34.2, 648.9, 669.3, 688.0, 1.02],
    [208, 277.3, 39.8, 646.3, 670.0, 689.4, 1.08],
    [214, 277.5, 43.2, 642.3, 669.0, 690.5, 1.17],
    [222, 277.7, 44.1, 636.5, 665.4, 691.0, 1.52],
    [232, 277.9, 44.8, 629.2, 662.0, 690.6, 2.00],
    [246, 278.0, 44.7, 621.5, 658.2, 689.8, 3.06],
    [257, 278.0, 43.1, 618.1, 656.2, 688.6, 2.93],
    [267, 278.0, 40.1, 616.9, 654.1, 687.0, 2.78],
    [276, 278.0, 37.2, 617.3, 652.8, 684.5, 2.60],
    [285, 278.0, 34.9, 618.9, 651.2, 682.4, 2.46],
    [292, 277.9, 32.0, 619.9, 650.0, 680.0, 2.15],
    [297, 277.8, 30.7, 620.45, 649.5, 678.2, 1.51],
    [299, 277.7, 30.6, 620.6, 649.4, 677.9, 1.00],
    [301, 277.6, 31.1, 620.1, 649.1, 677.5, .78],
    [309, 277.6, 30.3, 620.3, 648.6, 676.8, .75],
    [316, 277.7, 29.5, 620.9, 648.3, 676.0, .74],
    [322, 277.8, 29.1, 621.45, 648.1, 675.5, .74],
    [328, 277.8, 29.9, 621.5, 648.4, 675.7, .76],
    [334, 277.8, 31.1, 620.7, 648.6, 676.5, .80],
    [338, 277.8, 31.8, 618.4, 648.6, 677.3, .89],
])
_STATIONS = sample(_CUT, 2, along=_CUT[:, 0])


def _at(v, columns):
    return tuple(np.interp(v, _STATIONS[:, 0], _STATIONS[:, i]) for i in columns)


def body_bounds(v):
    """The jacket's projected left/right limits, ignoring trims and sleeves."""
    centre, half = _at(v, (1, 2))
    return centre-half, centre+half


def front_u(x, v):
    """Jacket or corset contact u at absolute x, v. Clamp beyond the side."""
    x, v = np.broadcast_arrays(x, v)
    centre, half, front, side, power = _at(v, (1, 2, 3, 4, 6))
    offset = np.clip((x-centre)/half, -1., 1.)
    curve = 1.-np.sqrt(np.maximum(0., 1.-offset**2))
    return front+(side-front)*(.10*curve+.90*curve**power)


def _surface(v, t):
    """One loop with a dart-shaped front and a separate, rounder back."""
    v, t = np.broadcast_arrays(v, t)
    centre, half, side, back = _at(v, (1, 2, 4, 5))
    x = centre+half*np.sin(t)
    c = np.cos(t)
    u = np.where(c >= 0., front_u(x, v), side-(back-side)*c)
    return np.stack([x, v, u], -1)


def _neck():
    # The first and final rings sit inside the lower head and coat respectively.
    profile = np.array([
        [153, 266.0, 288.0, 654.7, 678.3],
        [165, 265.5, 288.4, 654.3, 678.1],
        [171, 265.4, 288.1, 655.1, 677.8],
        [177, 265.6, 288.0, 656.6, 678.5],
        [184, 265.2, 288.9, 657.6, 679.0],
        [194, 262.3, 292.0, 656.5, 680.8],
        [205, 258.9, 295.6, 654.4, 683.0],
    ])
    # Route rings along the projected chin arc itself. Classifying the
    # centres of normal horizontal quads would leave a stepped cast shadow.
    n = 32
    a = np.arange(n)*2.*np.pi/n
    s, c = np.sin(a), np.cos(a)
    shadow = 172.1+1.75*c+2.35*c*c+.35*s
    v = np.stack(np.broadcast_arrays(153., 165., shadow-1.45, shadow,
                                     shadow+.64, 181., 185., 194., 205.))
    l, r, front, back = (np.interp(v, profile[:, 0], q) for q in profile[:, 1:].T)
    x = .5*(l+r+(r-l)*s)
    u = .5*(front+back-(back-front)*c)
    p, f = skin(np.stack([x, v, u], -1))
    tone = ['#f4d3d7', '#f4d3d7', '#f8dce0', '#fce8ea']+['skin']*4
    colour = np.repeat(tone, n).tolist()+['skin']*(2*n)
    return Piece('Neck.Stock', p, f, colour, pen=.38, tone='skin_ink')


def _belt_edge(t):
    c = np.cos(t)
    return 333.95+3.75*np.maximum(c, 0.)**1.34+.85*np.minimum(c, 0.)**2


def _jacket():
    # A continuous shoulder-to-waist shell: the lacing is carried by the
    # same surface as the buttons, without a second, intersecting cylinder.
    n = 56
    t = np.arange(n)*2.*np.pi/n
    v = _STATIONS[:, :1]
    v = v+np.maximum(0., v-328.)*(_belt_edge(t)-338.)/10.
    p, f = skin(_surface(v, t))
    a = t+np.pi/n
    h = .5*(v[1:]+v[:-1])
    # Dark, narrow returns at the sides; keep the centre matte and quiet.
    colour = np.where(np.cos(a) < .36, 'dim', 'sable')
    colour = np.where(h >= 299., 'velvet', colour)
    return Piece('Bodice.Yoke', p, f, colour.ravel().tolist()+['dim']*(2*n),
                 pen=.51, tone='#110f1a')


def _closed_band(rings):
    """Close the transverse section around an annular opening, not across it."""
    p, f = skin(rings, ends=False)
    n = rings.shape[1]
    for i in range(n):
        j = (i+1) % n
        q = [len(p)-n+i, len(p)-n+j, j, i]
        f.append(q if f[0][0] == 0 else q[::-1])
    return p, f


def _welt(name, path, radius, colour):
    """Thin sewn binding around a complete, non-planar rail."""
    tangent = np.roll(path, -1, axis=0)-np.roll(path, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    outward = np.cross([0., 1., 0.], tangent)
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    across = np.cross(tangent, outward)
    a = np.arange(6)[:, None]*np.pi/3.
    ring = path[:, None]+radius*(outward[:, None]*np.cos(a)+across[:, None]*np.sin(a))
    return Piece(name, *_closed_band(ring), colour)


def _ruff():
    # The back lobes stand proud, the front notch falls BETWEEN the leaves.
    # The lower rail runs along the shoulder grade instead of bisecting it.
    n = 72
    a = np.arange(n)*2.*np.pi/n
    s, c = np.sin(a), np.cos(a)
    fold = -np.cos(12.*a)
    t = np.arctan2(.65*s, c)
    bottom = 194.3+8.2*np.maximum(0., c)**1.4
    rail = _surface(bottom, t)
    normal = np.stack([s, 0.*s, -c], -1)
    x = 277.45+s*(21.5+1.08*fold)
    forward = np.clip((c+.06)/.56, 0., 1.)
    forward = forward**2*(3.-2.*forward)
    front_lip = (181.+5.1*np.exp(-(s/.126)**2)
                 +.95*np.exp(-((abs(s)-.68)/.14)**2))
    v = (176.9+.32*fold)*(1.-forward)+front_lip*forward
    u = 669.25-c*(19.4+.98*fold)
    lip = np.stack([x, v, u], -1)
    # Shoulder, throat, flare, and the narrow rolled return are actual rings.
    flare = lip+normal*(1.24+1.32*s**2)[:, None]
    flare[:, 1] += 2.6+1.4*s*s
    throat = np.stack([277.15+(19.1+.54*fold)*s, bottom-4.35,
                       668.55-(16.55+.56*fold)*c], -1)
    base = rail-normal*.13
    midway = .52*flare+.48*throat+.34*normal
    outer = np.stack([base, throat, midway, flare, .66*lip+.34*flare, lip])
    lining = outer[::-1].copy()-1.15*normal
    lining[0, :, 1] += .28
    p, f = _closed_band(np.concatenate([outer, lining]))
    # Fold returns on the dark side of each pleat; charcoal underside.
    face_col = ['dim', 'sable', 'sable', 'sable', 'dim', 'fold']
    paint = [colour if i % 6 not in (0, 5) else 'velvet'
             for colour in face_col for i in range(n)]
    paint += ['velvet']*(len(f)-len(paint))
    yield Piece('Ruff.Standing', p, f, paint, pen=.4, tone='#100e19')

    # Thin strokes along the pleat returns, sunk at both ends.
    for i in (-12, -6, 0, 6, 12, 23, -23):
        route = outer[::-1, i]
        pts = np.stack([.64*route[1]+.36*route[2],
                        route[2], route[3], route[4], .6*route[4]+.4*route[5]])
        pts += np.array([-.02, .03, .08, .04, -.04])[:, None]*normal[i]
        yield Piece('Ruff.Return.%+d' % i,
                    *tube(pts, [.10, .31, .45, .32, .09], sides=5, steps=2),
                    '#403d50')

    # Carry the thin neck piping just onto the bodice. At the back this
    # remains dark; there is no bright necklace in the source.
    welt = _surface(bottom+.35, t)+.26*normal
    yield _welt('Ruff.Piping', welt, .54, '#5a5567')


def _cord(name, rows):
    """Use the original cord gauge; a small shadow return rather than chrome."""
    # Relieve tight bends in the return at the eyelets without moving
    # either end. Raw cubic tangents alone can fold the inside of the tube.
    a = sample(rows, 3)
    for _ in range(2):
        a[1:-1] = .5*a[1:-1]+.25*(a[:-2]+a[2:])
    points, faces = tube(a[:, :3], a[:, 3], steps=1, sides=8)
    tri = np.array([q[:3] for q in faces])
    p, q, r = points[tri].transpose(1, 0, 2)
    normal = np.cross(q-p, r-p)
    light = normal@[-.28, -.65, -.70]/np.linalg.norm(normal, axis=1)
    colour = np.where(light < -.25, 'silver', np.where(light < .24, 'lace', 'pearl'))
    return Piece('Corset.'+name, points, faces, colour.tolist(), pen=.21)


def _on_stays(name, route):
    # Front coordinates first. The attachment points deliberately sink
    # into the cloth, and one diagonal rises over the other at the X.
    x, v, lift, width = np.asarray(route).T
    return _cord(name, np.column_stack((x, v, front_u(x, v)-lift, width)))


def _lacing():
    t = np.arange(56)*np.pi/28.
    rail = _surface(_belt_edge(t), t)
    rail[:, 0] += .15*np.sin(t)
    rail[:, 2] -= .22*np.cos(t)
    yield _welt('Corset.Hem', rail, .64, '#726f83')
    yield _on_stays('Bridge', [
        [266.2, 303.8, .06, .79], [266.3, 302.6, .72, .86],
        [268., 302.1, 1., 1.23], [274., 302., 1.02, 1.22],
        [280., 302., 1.04, 1.25], [286., 302.1, 1., 1.25],
        [291.8, 302., .97, 1.23], [293.3, 302.5, .68, .86],
        [293.4, 303.8, .06, .78]])
    yield _on_stays('Under', [
        [292.4, 305.1, .10, .65], [290.8, 306.4, .76, 1.05],
        [286., 309.5, .86, 1.11], [279.75, 313.5, .84, 1.11],
        [273.7, 317.4, .91, 1.16], [267.6, 321.4, .86, 1.13],
        [266.4, 323., .78, .93], [267.3, 324.9, .98, 1.16],
        [271., 325.1, 1.12, 1.21], [275.1, 325.4, 1.3, 1.15],
        [278.8, 327.1, 1.42, .96]])
    yield _on_stays('Over', [
        [267., 305.1, .12, .7], [268.6, 306.1, .87, 1.14],
        [273.1, 309.1, 1., 1.18], [276.2, 311.1, 1.63, 1.16],
        [279.8, 313.5, 3.38, 1.14], [283.5, 315.9, 1.66, 1.09],
        [287.3, 318.4, 1., 1.13], [291.5, 321., .85, 1.10],
        [292.9, 322.8, .88, .8], [291.9, 324.4, 1., 1.16],
        [288.2, 324.9, 1.22, 1.22], [284.4, 325.4, 1.5, 1.12],
        [281.3, 326.8, 1.56, 1.]])


def _bow():
    # The long profile loop sits farther forward than the other. Preserve
    # frontal stations: the two source heights do not agree at its fold.
    yield _cord('Loop.R', [
        [278.7, 328., 618.4, 1.05], [275.8, 329.6, 616.5, 1.20],
        [271.5, 333.4, 612.2, 1.27], [266., 339., 606.9, 1.3],
        [262.7, 344.6, 603.1, 1.27], [263.1, 348.1, 602.2, 1.23],
        [265.7, 349.3, 602.7, 1.19], [268.2, 347.9, 604.8, 1.25],
        [271.8, 343.5, 610.2, 1.29], [275.1, 337.1, 616.42, 1.19],
        [277., 332.6, 619.62, 1.17], [279., 330., 619.6, 1.04]])
    yield _cord('Loop.L', [
        [281., 327.6, 619.3, 1.], [284.1, 329.9, 620., 1.17],
        [290.1, 334.3, 620.4, 1.23], [295.5, 340.4, 618.96, 1.26],
        [297.5, 345.4, 617.74, 1.28], [296.5, 348.1, 615.75, 1.24],
        [294.1, 348.9, 614.45, 1.18], [291., 346., 614.77, 1.22],
        [286.7, 339.7, 616.91, 1.28], [284.4, 333.5, 618.9, 1.14],
        [281., 330.6, 618.5, 1.]])
    # The narrow terminal tips meet the independently modelled skirt piping.
    yield _cord('Drop.R', [
        [279.1, 330.4, 618.5, 1.02], [278.4, 334., 616.2, 1.24],
        [276., 344., 610.3, 1.21], [274.1, 353., 606.6, 1.18],
        [272.2, 366., 602.5, 1.19], [270.3, 380.5, 599.7, 1.16],
        [270.4, 383., 600.7, 1.05], [270.8, 384.5, 601.2, .49]])
    yield _cord('Drop.L', [
        [280.8, 330.3, 618.3, .97], [281.6, 333.4, 616.0, 1.21],
        [284.7, 344., 613.65, 1.24], [286.8, 353., 610.2, 1.17],
        [289.1, 366., 605.6, 1.18], [291.5, 380.5, 599.84, 1.16],
        [291.6, 383., 600.25, 1.06], [291.2, 384.5, 600.8, .49]])
    p, f = lathe([
        [324.6, 278.8, 281., 617.4, 620.8],
        [326., 277.7, 282.1, 616.1, 621.3],
        [328.6, 277.45, 282.55, 615.8, 621.6],
        [330.7, 277.7, 282.3, 616.1, 621.3],
        [332.3, 278.65, 281.45, 617.2, 620.8],
    ], sides=12, steps=2)
    # Show the fold of the short wrapping band over the four white roots.
    x, v, u = np.array([p[q].mean(0) for q in f]).T
    edge = (v > 331.1) | (v < 325.3) | (abs(x-280.) > 1.68)
    col = np.where(edge, 'silver', np.where(x > 280., 'lace', 'pearl'))
    yield Piece('Corset.Knot', p, f, col.tolist(), pen=.37)


def pieces(plan, data):
    """Yield independent editable parts on the body carrier."""
    yield _neck()
    yield _jacket()
    yield from _ruff()
    yield from _lacing()
    yield from _bow()
