"""Paint silver-lilac hair in sheet space, before posing or rotating the camera.

The atlas passes flat arrays of rest positions (x right, y back, z up) and
intrinsic coordinates. On a lock, u goes round the section, with [0, .5]
exposed; v runs from the root to the tip. All colours are stored sRGB.
"""
import numpy as np


def _rgb(code):
    return np.frombuffer(bytes.fromhex(code), dtype=np.uint8).astype(np.float32) / 255


# Leave a little headroom above the silver plane for unpainted paper.
PEARL, SILVER, MIST, LILAC, ROOT, DEPTH, INK, ROSE = map(
    _rgb, ('fffdfb', 'eeebf2', 'ddd6e4', 'bcaec6', '9a8da7', '786b86', '342b39', 'e9b3bd'))


def _rise(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _soft(d, width):
    return np.exp(-np.square(d / width))


def _wash(c, dye, opacity):
    c += (dye - c) * np.clip(opacity, 0, 1)[:, None]


def _shell(c, m, x, y, z, u, v):
    """On the inside, a dark recess at the neck and two swept folds, not stripes."""
    a = np.abs(x)
    fall = _rise(z, 790, 345)
    if m == 'inner':
        c[:] = ROOT
        _wash(c, DEPTH, .86 * _soft(z - 641, 108) * _soft(x, 70))
        fold = a - 28 - .20 * (646 - z)
        lift = _rise(fold, -2, 1) * _rise(fold, 4 + 18 * fall, -1)
        _wash(c, LILAC, .34 * fall + .34 * lift)
        _wash(c, DEPTH, .33 * _rise(a, 74, 34) * _soft(fold + 12, 3.5))
        return

    c[:] = SILVER
    _wash(c, MIST, .12 + .67 * fall)
    _wash(c, LILAC, .58 * fall * _rise(y, 175, 97))
    # Hollow under each horn, with one narrow split at the centre of the crown.
    seat = ((a - 57) / 21) ** 2 + ((z - 760) / 27) ** 2 + ((y - 13) / 46) ** 2
    _wash(c, LILAC, .89 * _rise(seat, 1.09, .94))
    _wash(c, DEPTH, .46 * _rise(seat, 1.05, .26))
    drop = np.maximum(801 - z, 0)
    split = a - .48 * drop
    _wash(c, ROOT, .62 * _soft(split, 1 + .07 * drop) * _rise(z, 740, 796))
    _wash(c, PEARL, .52 * _soft(split - 4, 1.5) * _soft(z - 773, 21))
    _parting(c, a, y, z)


def _parting(c, a, y, z):
    """The crown and mantle make two nested V cuts across several meshes."""
    t = np.clip((725 - z) / 179, 0, 1)
    reach = _rise(y, 74, 94) * _rise(z, 737, 692) * _rise(z, 542, 557)
    seam = a - 17 * (1 - t ** 1.78)
    blade = _rise(seam, 1, -1) * _rise(seam + 16 * t, -1, 1)
    _wash(c, LILAC, reach * blade)
    _wash(c, DEPTH, .65 * reach * _soft(seam, .85))
    # The inner drape flares out below the first point. Its shadow is a
    # single chevron, not two mirrored highlights meeting on the spine.
    fold = z - 409 - 1.68 * a - .071 * a * a
    width = np.maximum(0, 46 - .040 * a * a)
    vane = _rise(fold, -2, 2) * _rise(fold - width, 2, -2)
    reach = _rise(a, 33, 24) * _rise(y, 105, 127)
    _wash(c, LILAC, reach * vane)
    _wash(c, ROOT, .55 * reach * _soft(fold, 2))


def _line(distance, width, footprint):
    """Convolve the nib and texel footprint, conserving pigment across the stroke."""
    spread = np.sqrt(width * width + footprint * footprint)
    return (width / spread) * _soft(distance, spread)


def _hem(c, s, v, x, y, z):
    """A single broken shadow cut across the fringe, not a glint on each leaf."""
    # Pull a few chips of the silver into the lavender. The long and short
    # corners are placed in sheet units, independent of the number of wisps.
    q = x + .24 * (z - 730)
    cut = np.interp(q,
                    (-63, -43, -42, -38, -34, -33, -31, -22, -20, -17, -12, -9, -8,
                       0,   6,   7,  12,  13,  19,  21,  22,  29,  35,  36, 46, 63),
                    (717, 724, 729, 727, 721, 727, 724, 731, 730, 735, 731, 724, 730,
                     734, 727, 732, 731, 736, 733, 726, 732, 729, 720, 726, 718, 715))
    shadow = _rise(z - cut, 1.17, -1.17)
    _wash(c, LILAC, .98 * shadow)
    _wash(c, ROSE, .17 * shadow * _rise(z, 723, 701) * _rise(y, -31, -68))
    # The fringe emerges from beneath the parted arches, not eight roots
    # separately painted to the top. Stop the incision before the temple.
    a = np.abs(x)
    curl = z - 787.5 - .22 * a + .0135 * a * a
    fork = _rise(a, 2, 13) * _rise(a, 49, 28) * _rise(y, -25, -38)
    _wash(c, ROOT, .78 * fork * _rise(curl, -3.6, -.36))
    _wash(c, INK, .87 * fork * _soft(curl + 3, .47))
    # A picked-out edge stays silver right down to the cut. Let the short
    # brush marks change weight together rather than repeat at even intervals.
    rim = _soft(s - .085, .046) * _rise(v, .52, .78)
    _wash(c, PEARL, .95 * rim)
    for xc, zc, radius, length in ((-29, 737, 1.5, 6), (-24, 734, .72, 3.5),
                                    (-5, 733, .86, 6), (10, 738, 1.8, 7), (15, 741, .74, 3)):
        nib = np.abs(q - xc) / radius + np.abs(z - zc) / length
        _wash(c, PEARL, .92 * _rise(nib, 1.32, .57))


def _side(c, s, v, x, y, z, drift):
    # The arches stay light above the temples; on the cheek, carve the
    # shadow progressively further up the inside of the returning curl.
    # Mirrored guides have opposite across axes; choose the lip towards the
    # face on each side. At the crown this is the underside of the arch.
    s = np.where(x > 0, s, 1 - s)
    arch = _rise(z, 749, 788) * _rise(y, -63, -49)
    fork = s - .37 + .29 * v
    _wash(c, LILAC, arch * _rise(fork, .024, -.024))
    _wash(c, INK, .74 * arch * _line(fork, .022, .011))
    inward = _rise(y, 12, -26) * _rise(z, 733, 692)
    turn = v - .81 + .08 * drift + .09 * (s - .45)
    blade = np.maximum(0, 1 - np.abs(s - .32 - .11 * drift) / .16)
    split = np.maximum(0, 1 - np.abs(s - .65 + .08 * drift) / .077)
    cut = turn + .072 * inward - .076 * blade - .053 * split
    _wash(c, LILAC, (.29 + .68 * inward) * _rise(cut, -.014, .014))
    _wash(c, ROSE, .13 * inward * _rise(np.abs(x), 63, 39) * _rise(v, .65, .98))
    _wash(c, PEARL, .68 * inward * _soft(turn, .032) * (blade + .69 * split))
    crease = _rise(s - .07 - .11 * v + .056 * drift, .02, -.02)
    _wash(c, ROOT, .62 * crease * _rise(v, .12, .51))
    _wash(c, SILVER, .89 * _rise(s, .071, .032) * _rise(v, .38, .8))


def _back(c, s, v, x, y, z, drift):
    # Keep the broad, unbroken outside of each curl. Carve an unequal wedge
    # along the inside that opens at the belly and dies just before the hook.
    breadth = _rise(v, .12, .65) * _rise(v, 1.04, .72)
    inside = np.where(x > 0, s, 1 - s)
    width = (.32 + .12 * drift) * breadth
    a = np.abs(x)
    flank = _rise(a, 27, 62)
    cut = _rise(inside - width, .016, -.016) * flank
    _wash(c, LILAC, cut)
    _wash(c, ROOT, .54 * cut * _rise(inside, .16, .06))
    # Leave a streak of paper just before the broad lilac shape, not a
    # matching white stripe at every seam.
    gleam = _line(inside - width - .049, .021 * breadth, .008)
    _wash(c, PEARL, .61 * gleam * flank * _rise(drift, -.17, .63))
    _wash(c, LILAC, .36 * _rise(z, 488, 366) * _rise(y, 182, 115))
    # Give the outward flicks behind the big side wave their own value.
    # The wave turns forward at y≈90, the flicks recede past y≈130.
    wing = _rise(a, 96, 114) * _rise(y, 79, 108) * _rise(z, 631, 580)
    recess = _rise(y + 18 * (inside - .5), 107, 132) * _rise(v, 1.06, .84)
    _wash(c, LILAC, .81 * wing * recess)
    _wash(c, DEPTH, .48 * wing * _rise(np.minimum(s, 1 - s), .109, .019))
    # The final stroke slips under the belly, catching a short cast shadow.
    # Its taper bends with the centre hook rather than splitting at x = 0.
    hook = x + 11 * _rise(z, 335, 305)
    taper = np.abs(hook) - .35 * (z - 307)
    # At the overlap the centre stroke is still at v≈.7; the higher, paired
    # strokes have already reached their tips. Do not cast onto those tips.
    shade = _rise(v, .94, .79) * _rise(y, 139, 161) * _rise(z - .014 * a * a, 383, 370)
    _wash(c, ROOT, .74 * shade * _rise(taper, 1.3, -1.3))
    _parting(c, a, y, z)


def _lock(c, m, x, y, z, u, v, *, bangs=False, back=False):
    # Fold the underside onto the same width coordinate. Baked lighting stays
    # fixed on the character; moving the camera never swaps the brush direction.
    s = 1 - np.abs(2 * u - 1)
    edge = np.minimum(s, 1 - s)
    a = np.abs(x)
    rear = _rise(y, -26, 90)
    crown = _rise(z, 760, 794)
    root = _rise(v, .30, .02)
    tip = _rise(v, .65, .95)
    drift = np.sin(.032 * x + .023 * y + .009 * (z - 688))
    c[:] = SILVER
    _wash(c, MIST, .09 + .23 * rear + .18 * _rise(x, -42, 101))
    _wash(c, LILAC, .41 * root + .32 * crown * _rise(y, -47, -13))

    if bangs:
        _hem(c, s, v, x, y, z)
    elif back:
        _back(c, s, v, x, y, z, drift)
    else:
        _side(c, s, v, x, y, z, drift)

    # Keep the narrow lids of the fringe and the undersides in one family.
    under = (u > .5) | (m == 'shade')
    _wash(c, ROOT, under * (.72 + .18 * rear - .25 * tip) * _rise(edge, 0, .09))
    _wash(c, DEPTH, under * (.46 * root + .30 * _rise(a, 101, 50) * rear))
    # Each group has a different texel footprint. The broad strokes have a
    # calligraphic start, a loaded inside edge and a short release at the tip.
    footprint = .018 if bangs else .008 if back else .011
    pressure = _rise(v, .18, .60) * (1 - .44 * crown)
    if back:
        # The nested cut already defines the centre. Keep the overlapping
        # inner edges quiet, restoring their weight below the mantle.
        pressure *= 1 - .74 * _rise(a, 48, 19) * _rise(z, 397, 538)
    line = (.035 if bangs else .011 if back else .023) * (.42 + .63 * pressure)
    _wash(c, INK, (.38 + .66 * pressure) * _line(edge, line, footprint))
    if bangs:
        _wash(c, INK, .96 * _soft(v - 1, .0046))
    if back:
        # Colours meet continuously at the emergence from the shell, including
        # the carved V. There is no UV seam at the shell material boundary.
        shared = np.empty_like(c)
        _shell(shared, 'hair', x, y, z, u, v)
        _wash(c, shared, _rise(v, .47, .17) * (.62 + .38 * _rise(z, 617, 725)))


def hair_paint(distance=57., eye_height=688.):
    """Calibrate to the neutral interpupillary distance and eye height in sheet units."""
    if distance <= 0:
        raise ValueError('Expected positive interpupillary distance')
    k = 57. / distance

    def region(brush, **options):
        def paint(c, m, x, y, z, u, v):
            # The back alone can cover millions of supersampled atlas texels.
            block = 1 << 18
            for first in range(0, len(c), block):
                b = slice(first, first + block)
                brush(c[b], m, x[b] * k, y[b] * k, (z[b] - eye_height) * k + 688.,
                      u[b], v[b], **options)
        return paint

    return {'HairShell': region(_shell), 'HairBack': region(_lock, back=True),
            'HairFront': region(_lock), 'Bangs': region(_lock, bangs=True)}


PAINT = hair_paint()
