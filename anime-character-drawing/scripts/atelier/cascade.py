"""Long hair in sheet coordinates. The same swept sections feed ink and mesh.

The hidden core stops inside the overlapping curls. Broad strokes start beneath
the crown; a curl is a continuation of its stroke, never a spike on the shell.
"""
import numpy as np

from fringe import LENS_H, LENS_U, arc_sample, hair_mesh, record_lock


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3 - 2 * t)


def _frames(path, out, roll):
    """Transport the broad axis by the least rotation, including through hooks."""
    step = np.diff(path, axis=0)
    length = np.linalg.norm(step, axis=1)
    direction = step / length[:, None]
    tangent = np.vstack((direction[0], direction[:-1] + direction[1:], direction[-1]))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.empty_like(path)
    side[0] = np.cross(tangent[0], out)
    if np.linalg.norm(side[0]) < 1e-8:
        raise ValueError('Initial lock normal is parallel to its tangent')
    side[0] /= np.linalg.norm(side[0])
    for i, (a, b) in enumerate(zip(tangent, tangent[1:])):
        # Rodrigues' formula without normalizing the often tiny rotation axis.
        v = np.cross(a, b)
        c = np.cross(v, side[i])
        side[i + 1] = side[i] + c + np.cross(v, c) / (1 + a @ b)
    side = side * np.cos(roll[:, None]) + np.cross(tangent, side) * np.sin(roll[:, None])
    curvature = np.zeros_like(path)
    curvature[1:-1] = 2 * np.diff(direction, axis=0) / (length[:-1] + length[1:])[:, None]
    return side, np.cross(side, tangent), curvature


def sweep(guide, width, thick, out, belly, twist, count):
    """Lens-shaped nib. Width and thickness are full spans, twist in degrees."""
    t = 1 - (1 - np.linspace(0., 1., count)) ** 1.32
    path = arc_sample(guide, t)
    side, normal, bend = _frames(path, out, np.deg2rad(twist) * _ease(t))
    root = np.minimum(t / belly, 1.)
    tail = np.maximum((t - belly) / (1 - belly), 0.)
    # Carry a full brush around the turn; only release the point after it.
    # Thinning the whole second half of a lock makes a row of wire hooks.
    pressure = (.19 + .81 * np.sin(np.pi / 2 * root)) * (1 - tail ** 2.2) ** 1.27
    # Limit the *support in the direction of curvature*, not the whole width
    # arbitrarily. This keeps the inner edge from folding back on a tight hook.
    half = np.hypot(width * np.sum(side * bend, axis=1), thick * np.sum(normal * bend, axis=1)) / 2
    pressure = np.minimum(pressure, .81 / np.maximum(.81, half))
    a = side * (width / 2 * pressure[:, None])
    height = thick * pressure * (.46 + .54 * _ease(t / .42))
    b = normal * (height[:, None] / 2)
    return path[:, None] + a[:, None] * LENS_U[:, None] + b[:, None] * LENS_H[:, None]


# Midolan. Full width, thickness, initial outward (x,y), belly, terminal roll,
# then a few guides in (x, y towards the back, z above the soles). Measure the
# silhouette on the original sheet; use the side view for the depth of each curl.
_PAIRS = (
    # Crown parting: the narrowing pair meets in a long V above the lower swell.
    (36, 10, (.18, 1), .33, -8, (
        (11, 54, 772), (13, 70, 755), (14, 79, 740), (15, 91, 696), (14, 101, 651),
        (10, 117, 600), (4, 133, 563), (0, 141, 546))),
    (62, 16, (.44, 1), .56, -10, (
        (21, 45, 776), (28, 61, 760), (35, 73, 733), (39, 85, 689), (42, 95, 640),
        (51, 111, 589), (65, 133, 532), (68, 154, 480), (57, 168, 436), (42, 175, 414))),
    # The inner tier bows out, then sweeps back in over the lower tier.
    # Keep the crest of this broad plane behind both neighbouring sections.
    (78, 24, (.26, 1), .61, -7, (
        (25, 89, 651), (20, 107, 593), (19, 130, 529), (22, 154, 464),
        (20, 170, 421), (11, 177, 389), (3, 179, 367), (0, 178, 355))),
    (72, 30, (.98, 1), .61, 11, (
        (48, 82, 604), (70, 99, 550), (85, 119, 493), (91, 139, 445),
        (84, 152, 399), (64, 158, 368), (42, 157, 358))),
    (65, 30, (.72, 1), .60, 13, (
        (54, 100, 533), (66, 119, 480), (76, 130, 427), (72, 136, 376),
        (57, 139, 343), (36, 139, 322), (17, 136, 312))),
    (50, 24, (.36, 1), .54, -17, (
        (26, 124, 473), (43, 147, 424), (47, 154, 382),
        (48, 153, 351), (55, 155, 331), (69, 163, 321), (86, 170, 323))),
    # Two large outward flicks behind the ear. The standing fit compresses
    # the upper fall: leave a long run below the short temple feathers.
    (51, 29, (1, .53), .62, -12, (
        (51, 53, 739), (63, 64, 683), (73, 77, 637), (89, 88, 597),
        (110, 105, 570), (128, 124, 565), (142, 135, 571), (152, 145, 584))),
    (62, 34, (1, .52), .60, 12, (
        (53, 64, 683), (64, 80, 625), (81, 98, 576), (100, 119, 540),
        (127, 138, 513), (147, 152, 510), (164, 165, 516), (179, 177, 531))),
    (68, 39, (1, .18), .60, -17, (
        (65, 70, 633), (84, 83, 566), (107, 96, 511), (130, 97, 482),
        (136, 91, 463), (130, 83, 441), (119, 77, 430), (106, 69, 429))),
    # A smaller lift at the cuff grows from the inside of the waist wave.
    # The return beneath it gathers forward again, leaving two open scallops.
    (56, 30, (1, .4), .56, 10, (
        (70, 84, 584), (85, 110, 522), (111, 133, 467),
        (128, 150, 435), (145, 166, 416), (159, 181, 410), (177, 195, 419))),
    (73, 37, (1, .34), .58, -12, (
        (76, 78, 552), (102, 102, 492), (116, 115, 436),
        (131, 110, 397), (126, 100, 374), (115, 86, 359), (97, 70, 350))),
    (54, 30, (1, .64), .60, 14, (
        (72, 95, 498), (99, 125, 456), (111, 150, 425),
        (115, 157, 402), (104, 146, 370), (89, 132, 353), (74, 119, 345))),
    # Hooks seen in profile. Their fronts clear the puff sleeves and cuffs.
    (39, 18, (1, -.14), .60, 14, (
        (68, 47, 691), (76, 55, 635), (83, 58, 594),
        (87, 54, 569), (89, 43, 554), (87.5, 26.5, 549))),
    (43, 21, (1, -.31), .57, 9, (
        (70, 53, 654), (82, 56, 579), (97, 60, 532),
        (105, 52, 506), (110.5, 37, 490), (109.8, 21, 485))),
    (45, 24, (1, -.21), .58, -14, (
        (80, 54, 578), (96, 60, 529), (112, 66, 482),
        (117, 58, 458), (118, 43, 445), (115, 23, 443))),
    (54, 27, (1, -.12), .55, 10, (
        (92, 67, 524), (103, 80, 477), (113, 82, 436),
        (116, 72, 408), (113, 54, 392), (108, 35, 389))),
    (51, 26, (1, -.24), .58, -7, (
        (96, 79, 465), (106, 95, 429), (112, 99, 397),
        (111, 91, 368), (105, 75, 352), (94.5, 53., 350))),
)

_CENTRE = (
    # Asymmetric brush tips against the skirt. The smaller one turns under
    # the first, rather than separating into a pale gap on the centreline.
    (78, 32, (0, 1), .57, 8, (
        (-3, 107, 564), (-6, 129, 502), (-5, 148, 435), (4, 164, 376),
        (6, 164, 342), (1, 158, 320), (-11, 150, 305), (-30, 145, 295))),
    (39, 23, (.29, 1), .53, -10, (
        (14, 124, 456), (24, 137, 407), (26, 146, 362),
        (19, 150, 332), (18, 149, 313), (24, 147, 301), (35, 145, 296))),
)


def back_paths(samples=None):
    """Both sides, root first. The terminal section collapses to a single point."""
    locks = []
    for i, (width, thick, (nx, ny), belly, roll, anchors) in enumerate(_PAIRS + _CENTRE):
        for sign in ((1, -1) if i < len(_PAIRS) else (1,)):
            path = np.asarray(anchors, dtype=float)
            path[:, 0] *= sign
            if i < len(_PAIRS):
                # The root is locked. Let the ends drift a few units instead
                # of exposing the mirror plane as a perfect repeated comb.
                weight = np.linspace(0., 1., len(path))[:, None] ** 1.6
                path += weight * [1.9 * np.cos(i), 2.4 * sign * np.sin(i), 3.2 * sign * np.cos(2 * i)]
            count = samples or (19 if width >= 50 else 15)
            rings = sweep(path, width, thick, (sign * nx, ny, 0.), belly, sign * roll, count)
            locks.append(record_lock(f'cascade-{i}', 'back', sign, rings))
    return locks


def back():
    """Use the exact preview sections; Param.v measures distance, not row number."""
    return hair_mesh('HairBack', back_paths())


# Height, half width, front guide, rear depth, wall. Preserve the old crown
# anchors through ear height; below it, sweep the hair behind the sleeve.
_SHELL = (
    (803, 9, -20, -5, 4), (801, 18, -23, 10, 6), (797, 29, -25, 26, 7),
    (791, 40, -28, 41, 8), (782, 51, -31, 53, 9), (766, 63, -36, 69, 9),
    (750, 69, -33, 77, 9), (732, 73, -26, 84, 9), (700, 75, -10, 89, 10),
    (660, 75, 6, 96, 14), (610, 81, 35, 104, 17), (570, 91, 44, 113, 23),
    (515, 102, 47, 127, 26), (464, 107, 57, 143, 34), (430, 106, 64, 149, 28),
    (399, 97, 83, 152, 18), (380, 83, 100, 146, 10), (368, 69, 108, 137, 5))


def shell_sections(profile=_SHELL, n=23):
    """Crescent from temple to temple: n outward samples and n on the inside."""
    rows = []
    for z, radius, front, rear, thickness in profile:
        opening = np.radians(60 - 52 * _ease((z - 745) / 58))
        angle = np.linspace(opening, 2 * np.pi - opening, n)
        lateral = np.sin(angle)
        depth = (rear - front) / 1.5
        side = np.sign(lateral) * np.abs(lateral) ** (.85 + .15 * _ease((z - 763) / 38))
        cleft = 7 * _ease((z - 787) / 16) * np.exp(-(radius * side / 13) ** 4)
        hem = _ease((545 - z) / 177) * (42 * lateral ** 2 + 5 * np.sin(5 * angle))
        row = []
        for inset, order in ((0, 1), (thickness, -1)):
            x = (radius - inset) * side
            y = rear - depth - (depth - inset) * np.cos(angle)
            # At the crown the surface normal turns up. A radial inset alone
            # leaves a paper-thin part through which the far horn can peek.
            height = z - cleft + hem - .74 * inset * _ease((z - 750) / 40)
            row.extend(np.column_stack((x, y, height))[::order])
        rows.append(row)
    return np.asarray(rows)


def shell():
    """Closed crescent, ending in a tucked, swept hem behind the lower locks."""
    from lowpoly import Shape
    rows = shell_sections()
    n = rows.shape[1] // 2
    shape = Shape('HairShell')

    def region(i, j):
        height = _SHELL[i][0]
        if j < n - 1:
            return 'hair' if height >= 660 else 'shade'
        # The two exposed lips above the fringe face out, unlike the lining.
        if j in (n - 1, 2 * n - 1) and height > 750:
            return 'hair'
        return 'inner'

    ids = shape.grid(rows, region, seam=n)
    shape.seams.extend((a[0], b[0]) for a, b in zip(ids, ids[1:]))
    shape.ladder(ids[0], 'hair')
    shape.ladder(ids[-1], 'shade')
    return shape
