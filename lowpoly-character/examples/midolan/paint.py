"""Midolan texture: flat cel colours and ink evaluated from model position and strip parameters."""
import numpy as np

import atlas


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


SKIN, SKINSHADE, BLUSH = rgb('#FDF3F1'), rgb('#E3C3D2'), rgb('#FBD9DD')
HAIR, SHADE, DEEP, LINE = rgb('#EBE3F4'), rgb('#C2B0DA'), rgb('#9F8ABD'), rgb('#6F5D87')
BLACK, FOLD, SEAM, TRIM = rgb('#1F1C20'), rgb('#393238'), rgb('#0D0C0E'), rgb('#94829C')
WHITE, WSHADE, STOCK = rgb('#FAF7FC'), rgb('#CDBEDF'), rgb('#F1E9F4')
INK, RED, EAR, HORNHI, HORNEDGE = rgb('#15121A'), rgb('#8C2323'), rgb('#F3BFCB'), rgb('#4B4049'), rgb('#A996AE')


def put(c, mask, color):
    c[mask] = color


def stroke(x, z, points, width):
    """Mask of a polyline of the given width."""
    d = np.full(x.shape, 1e9, np.float32)
    for (ax, az), (bx, bz) in zip(points, points[1:]):
        vx, vz = bx - ax, bz - az
        t = np.clip(((x - ax) * vx + (z - az) * vz) / (vx * vx + vz * vz), 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * vx, z - az - t * vz))
    return d <= width / 2


def eyebrow(c, lateral, z, front):
    brow = 722.8 - .008 * (lateral - 25) ** 2
    put(c, front & (lateral > 15) & (lateral < 43) & (np.abs(z - brow) < .54), INK)


def head(c, m, x, y, z, u, v):
    c[:] = SKIN
    neck = z < 639.8
    put(c, neck | ((z < 652) & (y > -18)), SKINSHADE)
    face = y < 6
    ax = np.abs(x)
    glow = np.exp(-(((ax - 31) / 8.5) ** 2 + ((z - 671) / 6.5) ** 2) ** 2)[:, None] * face[:, None]
    c[:] = c * (1 - 0.85 * glow) + BLUSH * 0.85 * glow
    put(c, face & (z > 700.6 - .00085 * ax ** 2), SKINSHADE)
    ex, ez = ax - 28.5, z - 688
    put(c, face & (np.hypot(ex, ez - .7) < 11.2) & (z < 697), INK)
    put(c, face & (((np.abs(ez) < 0.48 * (1 - (ex / 10.5) ** 4)) & (np.abs(ex) < 9.8)) | ((np.abs(ex) < 0.45) & (ez < 8) & (ez > -9.4))), WHITE)
    top = np.interp(ax, [13.4, 17, 22, 28, 34, 40, 45, 48.4], [696, 698, 699, 699.4, 698.8, 696.9, 694.2, 691.2])
    low = np.interp(ax, [13.4, 15, 19, 26, 34, 40, 45, 48.4], [695.6, 694, 694.6, 695.6, 695.2, 693.9, 692.2, 690.8])
    lid = (ax > 13.2) & (ax < 48.6) & (z < top + 0.6) & (z > low - 0.6)
    spike = np.abs(ax - 30.2) < np.interp(z, [698, 706.4], [2.6, 0]) * (z > 698)
    put(c, face & (lid | spike), INK)
    lid = (ax > 13.9) & (ax < 47.6) & (z < top - 0.2) & (z > low + 0.2)
    spike = np.abs(ax - 30.2) < np.interp(z, [698, 705.2], [1.9, 0]) * (z > 698)
    put(c, face & (lid | spike), WHITE)
    put(c, face & lid & (ax < 17.8), RED)
    for dx, dz in ((41, 678.5), (37.4, 677)):
        put(c, face & (np.hypot(ax - dx, z - dz) < 0.75), INK)
    put(c, face & (ax < 2.6) & (np.abs(z - 658.8) < 0.46), INK)
    eyebrow(c, ax, z, face)


def _wash(c, color, weight):
    c += (color - c) * np.clip(weight, 0, 1)[:, None]


def _fade(value, start, end):
    amount = np.clip((value - start) / (end - start), 0, 1)
    return amount * amount * (3 - 2 * amount)


def _soft(distance, width):
    return np.exp(-np.square(distance / width))


def ears(c, m, x, y, z, u, v):
    reach = np.clip((np.abs(x) - 56) / 60, 0, 1)
    height = (z - 677 - 7 * reach) / (15 - 14 * reach)
    front = _fade(y - 40 * reach, 29, 12)
    bowl = front * _fade(reach, .92, .58) * _fade(np.abs(height + .07), .76, .33)
    c[:] = SKIN
    _wash(c, BLUSH, .48 + .32 * reach)
    _wash(c, EAR, bowl)
    _wash(c, rgb('#C6809B'), bowl * (.36 + .54 * _soft(height - .26, .23)))
    _wash(c, SKIN, front * _soft(height - .68, .16))
    _wash(c, rgb('#AD7799'), .55 * _fade(reach, .39, 0) + .27 * _fade(height, -.35, -.94))


def torso(c, m, x, y, z, u, v):
    c[:] = BLACK
    lateral = np.abs(x)
    edge = 44 + .03 * (z - 495) - lateral
    shirt = (edge > 0) & (y < -8)
    put(c, shirt, WHITE)
    drape = _soft(z - 548 + .22 * lateral, 5 + .18 * lateral)
    crease = _soft(lateral - 30 - .18 * (z - 500), 2.8) * _soft(z - 513, 19)
    _wash(c, WSHADE, shirt * (.65 * drape + .56 * crease + .72 * _fade(edge, 13, 0)))
    contact = _fade(z - .003 * lateral ** 2, 575, 591) + .66 * _fade(z, 512, 496)
    _wash(c, rgb('#A58BAF'), shirt * (.74 * contact + .54 * _soft(lateral - 18, 6)))
    _wash(c, SEAM, (y < -8) * _soft(edge, .85))


def collar(c, m, x, y, z, u, v):
    if m == 'white':
        c[:] = WHITE
        _wash(c, WSHADE, .8 * _fade(y, -38, -14) + .48 * _soft(u, .21))
        put(c, (v > 0.93) | ((u > 0.94) & (y < -22)), TRIM)
    else:
        c[:] = BLACK
        _wash(c, FOLD, .78 * wedge(u, v, 12, 0, .31, .16))
        _wash(c, SEAM, .64 * _fade(v, .64, .15) + .46 * _fade(y, 0, 34))
        put(c, (v > 0.93) & (v < 0.975), TRIM)
        put(c, (np.abs(x) < 9) & (y < -15) & (v < 0.6), WSHADE)


def jabot(c, m, x, y, z, u, v):
    c[:] = WHITE if m == 'white' else WSHADE
    if m == 'white':
        _wash(c, WSHADE, .85 * _soft(np.abs(x) - (634 - z) * .33, 2.2) + .68 * _fade(y, -58, -40))
        put(c, (v > 0.93), TRIM)
        put(c, (y < -40) & (((np.abs(x) < 0.7) & (z > 597) & (z < 611)) | ((np.abs(x) < 3) & (np.abs(z - 607) < 0.7))), LINE)


def placket(c, m, x, y, z, u, v):
    if m == 'button':
        c[:] = INK
        height = np.minimum.reduce([np.abs(z - center - 1) for center in (590, 571, 546, 521, 502)])
        _wash(c, TRIM, _soft(x + .85, 1.24) * _soft(height, .86))
        return
    c[:] = WHITE
    lateral = np.abs(x)
    ruffle = lateral > 7.2
    _wash(c, WSHADE, ruffle * (.72 * _fade(u, .62, .06) + .31 * _fade(u, .63, 1)))
    if m == 'shade':
        _wash(c, WSHADE, .72 * _fade(u, .53, .18))
    _wash(c, TRIM, np.where(ruffle, _fade(u, .91, 1), _soft(lateral - 5.6, .56)))
    _wash(c, LINE, .42 * _fade(z, 581, 593) + .26 * _fade(z, 506, 496))


def wedge(u, v, count, phase, width, start):
    angle = 2 * np.pi * u
    bias = np.sin(angle + .45) * np.cos(3 * angle - .6)
    fall = _fade(v, start + .11 * bias, .84 - .12 * bias)
    axis = u * count + phase + .15 * (1 - fall) * bias
    distance = np.remainder(axis, 1) - .5
    spread = width * (.32 + .68 * fall) * (1 + .34 * bias)
    return _soft(distance, spread) * (.25 + .75 * fall) * (.79 + .21 * np.cos(5 * angle - .7))


def sleeves(c, m, x, y, z, u, v):
    c[:] = BLACK
    pull = _soft(v - .56, .39)
    ridge = _soft(u - .14 + .045 * v ** 2, .018 + .033 * pull)
    _wash(c, FOLD, pull * (ridge + .65 * (m == 'fold')) + .58 * wedge(u, v, 4, .2, .2, .22))
    _wash(c, SEAM, .78 * _fade(z, 573, 606) + .87 * _fade(z, 430, 403) + .37 * _soft(u - .73, .14))


def cuffs(c, m, x, y, z, u, v):
    c[:] = WHITE
    _wash(c, WSHADE, wedge(u, v, 7, 0, .24, .05) + .32 * (m == 'shade') + .83 * _fade(v, .46, .04))
    _wash(c, TRIM, .72 * _fade(v, .14, .02) + .86 * _fade(v, .95, 1))


def skirt(c, m, x, y, z, u, v):
    c[:] = BLACK
    cloth = _fade(z, 478, 450)
    ridge = wedge(u, v, 12, .5, .21, .16)
    _wash(c, FOLD, cloth * (ridge + .12 * (m == 'fold')) + .28 * _soft(z - 491, 6))
    _wash(c, SEAM, .72 * cloth * wedge(u, v, 12, 0, .29, .12) + .65 * _soft(z - 476, 9))
    _wash(c, SEAM, .58 * _fade(y, 21, 98) + .4 * _soft(np.abs(x) - 94, 22) * _soft(z - 397, 52))
    _wash(c, FOLD, .32 * _fade(v, .976, 1))
    put(c, np.abs(z - 478.8) < 1.1, SEAM)


def limbs(c, m, x, y, z, u, v):
    c[:] = STOCK
    _wash(c, WSHADE, .89 * _fade(z, 349, 368) + .39 * _fade(y, -40, -22))


def legs(c, m, x, y, z, u, v):
    c[:] = STOCK
    hem = 184 + .012 * (np.abs(x) - 32) ** 2
    _wash(c, WSHADE, .96 * _fade(z - hem, -8, 21) + .32 * _fade(y, 2, 37))


def horns(c, m, x, y, z, u, v):
    c[:] = BLACK
    if m == 'hornedge':
        _wash(c, HORNEDGE, _fade(np.abs(x), 91, 85) * .79 + .2 * _fade(z, 767, 798))
        return
    angle = 2 * np.pi * (u + .0625)
    crest = _fade(np.cos(angle), .04, .97)
    _wash(c, SEAM, .76 * _fade(v, .29, .02) + .46 * (1 - crest))
    sweep = v - .058 * np.sin(angle)
    _wash(c, HORNHI, crest * (.3 + .7 * _soft(sweep - .37, .26)))
    gleam = _soft(sweep - .275, .045) + .76 * _soft(sweep - .42, .064) + .42 * _soft(sweep - .72, .032)
    _wash(c, HORNEDGE, crest * gleam * .87)
    for joint, width in ((2, .006), (3, .009), (4, .008), (5, .011)):
        offset = v - joint / 6
        _wash(c, SEAM, .83 * _soft(offset - .012, .019))
        _wash(c, HORNEDGE, (.52 + .46 * crest) * _soft(offset, width))


def shell(c, m, x, y, z, u, v):
    lateral = np.abs(x)
    if m not in ('hair', 'shade'):
        c[:] = DEEP
        _wash(c, LINE, .38 * _soft(z - 647, 74) + .23 * _fade(y, 104, 8))
        return
    c[:] = HAIR
    depth = _fade(z, 780, 524)
    _wash(c, SHADE, .18 + .57 * depth + .15 * _fade(y, 16, 95))
    hollow = _fade(735 - lateral * 1.4 - z, -12, 12) * _fade(y, 47, 78)
    valley = _fade(lateral, 5 + .13 * (z - 484), .13 * (z - 484))
    _wash(c, DEEP, .66 * hollow * valley + .34 * _fade(z, 610, 435))
    roots = _soft(lateral - 53, 21) * _soft(z - 757, 31) * _soft(y - 14, 35)
    _wash(c, LINE, .53 * roots)
    part = lateral - .26 * (804 - z)
    _wash(c, DEEP, .54 * _soft(part, 2 + .055 * (805 - np.minimum(z, 805))) * _fade(z, 728, 800))
    _wash(c, WHITE, .58 * _soft(z - 770 + .005 * x ** 2, 23) * _soft(x + 22, 51))


def _ribbon(c, m, x, y, z, u, v, fringe):
    across = 1 - np.abs(2 * u - 1)
    lateral = np.abs(x)
    rear = _fade(y + .24 * (671 - z), -9, 75)
    bend = np.sin(.051 * x + .018 * y + .009 * (z - 690))
    root = _fade(v, .26, .01)
    tip = _fade(v, .63, 1)
    c[:] = HAIR
    if fringe:
        _wash(c, SHADE, .09 + .39 * root + .59 * tip + .13 * _fade(lateral, 28, 54))
    else:
        _wash(c, SHADE, .28 + .28 * rear + .37 * root + .13 * tip)
        overlap = _soft(z - 660, 49) * _soft(lateral - 69, 21) * _fade(y, -34, 17)
        _wash(c, DEEP, .36 * overlap + .23 * rear * root)

    under = (u > .5) | (m == 'shade')
    shadow = .82 - .22 * v ** 2 + .07 * bend
    _wash(c, DEEP, .54 * _fade(across - shadow, -.045, .08) + .19 * _soft(across, .12))
    _wash(c, DEEP, under * (.56 + .22 * rear))
    _wash(c, LINE, under * (.23 * root + .17 * _soft(across - .53, .22)))

    exposure = 1 - .48 * rear if fringe else .78 - .26 * rear
    lit = (~under) * exposure * (1 - .78 * root)
    flow = across - .34 - .09 * bend - .13 * (v - .38) ** 2
    _wash(c, WHITE, lit * .39 * _soft(flow, .24) * _soft(v - .49, .38))
    if fringe:
        crest = (z - 754 + .005 * lateral ** 2 + 4.5 * bend) / 11
    else:
        crest = (v - .38 - .115 * bend - .08 * flow) / (.09 + .026 * bend)
    glint = _soft(crest, 1) * _soft(flow, .15 + .06 * bend)
    split = _soft(crest - .41, .64) * _soft(flow - .235, .044)
    _wash(c, rgb('#FFF9FE'), lit * (.92 * glint + .58 * split))

    pressure = _soft(v - .56 - .14 * bend, .24)
    filament = across - .62 - .074 * bend + .16 * (v - .6) ** 2
    _wash(c, DEEP, .67 * lit * pressure * _soft(filament, .009 + .016 * pressure))
    _wash(c, WHITE, .81 * lit * pressure * _soft(flow + .18, .012 + .021 * pressure))
    edge = np.minimum(across, 1 - across)
    _wash(c, LINE, (.53 + .31 * tip + .15 * root) * _soft(edge, .018 + .014 * pressure))


def locks(c, m, x, y, z, u, v):
    _ribbon(c, m, x, y, z, u, v, False)


def bangs(c, m, x, y, z, u, v):
    _ribbon(c, m, x, y, z, u, v, True)


PAINT = {'Head': head, 'Ears': ears, 'Torso': torso, 'Collar': collar, 'Jabot': jabot, 'Placket': placket, 'Sleeves': sleeves, 'Cuffs': cuffs, 'Hands': limbs,
         'Skirt': skirt, 'Legs': legs, 'Horns': horns, 'HairShell': shell, 'HairBack': locks, 'HairFront': locks, 'Bangs': bangs}
ROUGH = {'Head': 0.6, 'Ears': 0.6, 'Hands': 0.75, 'Legs': 0.75, 'Horns': 0.32, 'HairShell': 0.5, 'HairBack': 0.5, 'HairFront': 0.5, 'Bangs': 0.5}


def run(objects, folder, size=2048):
    atlas.unwrap(objects, {'Head': 3.0, 'IrisLeft': 6., 'IrisRight': 6., 'Bangs': 1.45,
                           'Collar': 1.2, 'Jabot': 1.5, 'Placket': 1.3, 'HairShell': 0.7})
    pos, par, key, keys = atlas.raster(objects, size * 2)
    color = np.zeros((size * 2, size * 2, 3), np.float32)
    rough = np.full((size * 2, size * 2), 0.85, np.float32)
    for i, (part, mat) in enumerate(keys):
        at = key == i
        if at.any():
            c = np.zeros((int(at.sum()), 3), np.float32)
            p, q = pos[at], par[at]
            PAINT[part](c, mat, p[:, 0], p[:, 1], p[:, 2], q[:, 0], q[:, 1])
            color[at] = c
            rough[at] = ROUGH.get(part, 0.85)
    filled = key >= 0
    color, rough = atlas.half(atlas.pad(color, filled, 10)), atlas.half(atlas.pad(rough, filled, 10))
    folder.mkdir(parents=True, exist_ok=True)
    normal = np.zeros((size, size, 3), np.float32) + np.array([128 / 255, 128 / 255, 1], np.float32)
    return {
        'BaseColor': atlas.save('Midolan_BaseColor', color, folder / 'Midolan_BaseColor.png'),
        'Normal': atlas.save('Midolan_Normal', normal, folder / 'Midolan_Normal.png', data=True),
        'Roughness': atlas.save('Midolan_Roughness', rough, folder / 'Midolan_Roughness.png', data=True),
        'Metallic': atlas.save('Midolan_Metallic', np.zeros((size, size), np.float32), folder / 'Midolan_Metallic.png', data=True),
    }
