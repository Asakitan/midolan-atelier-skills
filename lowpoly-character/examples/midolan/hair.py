"""Midolan hair: one thick shell plus separate flicked clumps. x > 0 side is modelled, then mirrored."""
import math

from body import HEAD, SKIRT
from lowpoly import Shape, table

# z, half width, y of the front edge, y of the back, shell thickness
SHELL = [(803, 9, -20, -5, 4), (801, 18, -23, 10, 6), (797, 29, -25, 26, 7), (791, 40, -28, 41, 8),
         (782, 51, -31, 53, 9), (766, 63, -36, 69, 9), (750, 69, -33, 77, 9), (732, 73, -26, 84, 9), (700, 75, -10, 89, 10), (660, 75, 6, 96, 14),
         (610, 81, 24, 106, 20), (555, 94, 36, 122, 30), (500, 107, 42, 138, 40), (445, 113, 50, 154, 46), (390, 110, 62, 166, 48), (338, 92, 90, 164, 30)]

# azimuth at the root and tip (0 front, 180 back), root z, lowest z of the curl, tip z, tip reach from the shell axis, width, thickness, extra bulge
TIERS = [
    (158, 178, 770, 547, 511, None, 56, 15), (137, 176, 728, 432, 393, None, 65, 20), (119, 158, 644, 386, 364, None, 64, 21),
    (99, 99, 747, 559, 580, 168, 55, 23), (124, 134, 734, 541, 556, 151, 53, 21),
    (94, 94, 704, 605, 614, 132, 21, 10),
    (106, 104, 689, 501, 529, 187, 63, 28), (126, 136, 676, 485, 503, 172, 60, 27), (151, 161, 668, 465, 474, 135, 59, 24),
    (101, 105, 630, 425, 404, 151, 69, 34, 16), (126, 134, 609, 411, 437, 174, 61, 27),
    (106, 111, 553, 340, 312, 151, 72, 35, 28), (131, 143, 532, 321, 280, 125, 65, 32, 18), (153, 162, 504, 282, 250, 82, 62, 31, 21),
]
# points (x, y, z), width, thickness, direction the broad side faces
BACK = [
    ([(70, 46, 684), (91, 61, 616), (99, 51, 577), (103, 27, 557), (101, 9, 560)], 32, 15, (1, 0.1, 0)),
    ([(79, 66, 614), (105, 77, 556), (117, 64, 505), (121, 38, 482), (115, 15, 478)], 38, 19, (1, 0.1, 0)),
    ([(94, 85, 549), (117, 98, 496), (134, 78, 449), (137, 46, 425), (131, 24, 429)], 35, 18, (1, 0.1, 0)),
    ([(98, 105, 462), (121, 121, 406), (135, 103, 355), (137, 78, 321), (125, 54, 302)], 42, 21, (1, 0.2, 0)),
]
CENTRE = ([(0, 152, 470), (0, 186, 392), (0, 196, 330), (0, 184, 282), (0, 172, 245)], 64, 26, (0, 1, 0))
FRONT = [
    ([(8, -30, 791), (34, -47, 782), (60, -40, 748), (71, -16, 698), (75, -12, 654), (68, -19, 631), (55, -28, 617)], 39, 16, (0.85, -0.53, 0.1)),
    ([(15, -20, 792), (47, -24, 774), (69, -6, 738), (82, 9, 713), (96, 26, 701), (108, 44, 704), (112, 55, 711)], 43, 18, (0.8, -0.55, 0.2)),
    ([(50, -11, 765), (70, 1, 720), (80, 8, 674), (91, 20, 646), (106, 39, 639), (116, 54, 649)], 39, 17, (0.8, -0.55, 0.2)),
    ([(61, -12, 739), (75, 4, 687), (81, 16, 652), (94, 31, 624), (109, 44, 618), (117, 51, 623)], 32, 14, (0.8, -0.6, 0.1)),
    ([(66, 1, 718), (77, 15, 680), (82, 22, 643), (94, 32, 607), (111, 49, 603)], 24, 12, (1, -0.2, 0)),
    ([(19, -41, 782), (43, -60, 751), (56, -46, 718), (59, -26, 692), (54, -32, 677), (44, -45, 668), (33, -51, 665)], 21, 10, (0.78, -0.64, 0)),
    ([(47, -40, 740), (63, -30, 706), (66, -20, 683), (59, -29, 663), (44, -41, 653), (28, -48, 654)], 24, 12, (0.78, -0.63, 0)),
    ([(57, -12, 727), (69, -8, 680), (68, -15, 649), (56, -26, 629), (41, -34, 622), (25, -37, 620)], 33, 15, (0.78, -0.63, 0)),
]
LOOPS = [
    ([(0, -31, 786), (7, -42, 796), (16, -46, 800), (27, -47, 796), (43, -45, 776), (55, -39, 747)], 15, 10, (0.4, -0.85, 0.4)),
    ([(2, -41, 783), (11, -53, 789), (21, -57, 787), (34, -57, 771), (44, -55, 741)], 8, 5, (0.4, -0.9, 0.3)),
]


def off_skirt(shape, gap=3):
    for i, (x, y, z) in enumerate(shape.v):
        if z < 470:
            hx, y0, y1 = table(SKIRT, z)
            cy, hy = (y0 + y1) / 2, (y1 - y0) / 2
            r = math.hypot(x / (hx * 1.03 + gap), (y - cy) / (hy * 1.03 + gap))
            if 1e-6 < r < 1:
                shape.v[i] = (x / r, cy + (y - cy) / r, z)
    return shape


def shell():
    s = Shape('HairShell')
    outer = 15
    rows = []
    for z, hx, yf, yb, th in SHELL:
        hy = (yb - yf) / 1.5
        cy = yb - hy
        opening = 60 - 52 * smooth((z - 745) / 58)

        def at(k, d):
            angle = math.radians(opening + (360 - 2 * opening) * k)
            lateral = math.sin(angle)
            crown = smooth((z - 763) / 38)
            parting = 5 * crown * math.exp(-((hx * lateral) / 11) ** 2) * (1 + math.cos(angle)) / 2
            return ((hx - d) * math.copysign(abs(lateral) ** (0.85 + 0.15 * crown), lateral),
                    cy - (hy - d) * math.cos(angle), z - parting)
        rows.append([at(index / (outer - 1), 0) for index in range(outer)] +
                    [at(index / (outer - 1), th) for index in reversed(range(outer))])
    ids = s.grid(rows, lambda row, col: ('hair' if SHELL[row][0] >= 660 else 'shade') if col < outer - 1 else 'inner', seam=outer)
    s.ladder(ids[0], 'hair')
    s.ladder(ids[-1], 'shade')
    return off_skirt(s)


def smooth(value):
    value = min(1, max(0, value))
    return value * value * (3 - 2 * value)


def flow(shape, points, width, thick, out, rings, bias, *, belly=0.38, root=0.35, blunt=0, across=None, sides=6):
    start = len(shape.uv)
    material = 'hair' if blunt else lambda row, col: 'hair' if col < sides // 2 else 'shade'
    shape.lock(points, width, thick, out, material, rings=rings, sides=sides, root=root,
               belly=belly, blunt=blunt, across=across, bias=bias)
    phase = 0.054 * points[-1][2] + 0.025 * abs(points[-1][0])
    span = 1 if blunt else (rings - 2) / (rings - 1)

    def param(cross, length):
        arc = 1 - (1 - length) ** bias
        grain = 0.026 * math.sin(math.pi * arc) * math.sin(phase + 3.7 * arc)
        return cross + grain * math.sin(4 * math.pi * cross), arc

    for index in range(start, len(shape.uv)):
        face = shape.uv[index]
        if len(face) == 3:
            shape.uv[index] = [param(cross, span if corner < 2 else 1) for corner, (cross, _) in enumerate(face)]
        elif index < start + sides * (rings - (1 if blunt else 2)):
            shape.uv[index] = [param(cross, length * span) for cross, length in face]


def axes(z):
    hx, yf, yb, _ = table(SHELL, z)
    hy = (yb - yf) / 1.5
    return hx, hy, yb - hy


def on_shell(deg, z, lift=0.0):
    hx, hy, cy = axes(z)
    a = math.radians(deg)
    return ((hx + lift) * math.sin(a) ** 0.85, cy - (hy + lift) * math.cos(a), z)


def tier(s, a0, a1, z0, low, z1, reach, w, th, bulge=0):
    phase = math.radians(a0 * 3 + z0)
    start = z0 + 14
    leave = z1 if reach is None else low + min(94, 0.56 * (start - low))
    points = []
    for step in range(6):
        travel = step / 5
        swell = math.sin(math.pi * travel)
        angle = a0 + (a1 - a0) * smooth(travel) + 4 * swell * math.sin(phase)
        lift = -9 + (9 + th * 0.42) * smooth(travel / 0.65) + bulge * smooth(travel)
        if reach is None:
            lift += 4 * swell - (th * 0.42 - 2) * smooth((travel - 0.76) / 0.24)
        points.append(on_shell(angle, start + (leave - start) * travel, lift))
    if reach is not None:
        angle = math.radians(a1)
        tip = (reach * math.sin(angle), axes(low)[2] - reach * math.cos(angle))
        base = points[-1]
        for step in range(1, 7):
            curl = step / 6
            spread = curl ** 1.65
            height = low + (leave - low) * (1 - curl) ** 2 + (z1 - low) * curl ** 4
            points.append(tuple(origin + (end - origin) * spread for origin, end in zip(base, tip)) + (height,))
    mid = math.radians((a0 + a1) / 2)
    rings = 8 if w < 25 else (10 if reach else 9)
    flow(s, points, w, th * (1.28 if reach else 1), None, rings, 1.38 if reach else 1.1,
         belly=0.43 + 0.08 * math.cos(phase), across=(-math.cos(mid), -math.sin(mid), 0), sides=4 if w < 25 else 6)


def back():
    s = Shape('HairBack')
    for row in TIERS:
        tier(s, *row)
    for points, w, th, out in BACK:
        flow(s, points, w * 1.28, th * 1.2, out, 9, 1.32, root=0.55, sides=4)
    s.mirror()
    points, w, th, out = CENTRE
    flow(s, points, w, th, out, 10, 1.12, belly=0.46)
    return off_skirt(s)


def fringe():
    s = Shape('HairFront')
    for points, w, th, out in FRONT + LOOPS:
        crown = points[-1][2] > 730
        flow(s, points, w, th, out, 12, 1.0 if crown else 1.26,
             belly=0.31 if crown else 0.43 + 0.07 * math.cos(w * 0.31), root=0.21 if crown else 0.34)
    return s.mirror()


def bangs():
    s = Shape('Bangs')
    eye, distance = 688, 57

    def hem(horizontal, wave):
        lateral = abs(horizontal) / distance
        clearance = math.exp(-((lateral - 0.53) / 0.15) ** 2)
        return eye + 16.4 - 0.88 * smooth((lateral - 0.62) / 0.52) + 3.65 * clearance + 0.32 * wave

    for strand in range(-4, 5):
        lane = strand / 4
        angle = math.radians(53) * lane * (0.96 + 0.04 * lane ** 2)
        wave = math.cos(2.6 * strand)
        end = hem(72 * math.sin(angle), wave)
        path = []
        for height, spread, lift in ((798, .36, 1), (788, .58, 20), (774, .76, 12), (752, .91, 10),
                                     (731, 1, 10), (718, 1.02, 9), (end, 1, 6)):
            radius, near, far = table(HEAD, height)
            turn = angle * spread
            lift += (1.3 * wave + 1.7 * (1 - lane ** 2)) * math.sin(math.pi * (798 - height) / (798 - end))
            path.append(((radius + lift) * math.sin(turn), (near + far) / 2 - ((far - near) / 2 + lift) * math.cos(turn), height))
        width = 20.8 + 2.6 * lane ** 2 + 0.8 * wave
        flow(s, path, width, 7 + wave, (math.sin(angle), -math.cos(angle), 0.12), 10, 1.05,
             root=0.17, belly=0.66, blunt=0.88)
        for index in range(len(s.v) - 6, len(s.v)):
            horizontal, depth, height = s.v[index]
            s.v[index] = horizontal, depth, hem(horizontal, wave) + 0.08 * (height - end)
    return s


PARTS = [shell, back, fringe, bangs]
ANGLES = {'HairShell': 70, 'HairBack': 75, 'HairFront': 75, 'Bangs': 60}
