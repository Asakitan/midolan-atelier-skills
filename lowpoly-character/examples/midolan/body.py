"""Midolan body, clothes and horns. x > 0 side is modelled, then mirrored."""
import math

from mathutils import Vector

from lowpoly import Shape, curve, oval, table

COLORS = {
    'skin': '#F6E9F3', 'stocking': '#EFE6F1', 'shirt': '#F1EAF6', 'white': '#FBF8FD', 'black': '#1D1B1E', 'fold': '#352F34',
    'trim': '#8E7C95', 'ear': '#F3C3CE', 'horn': '#1B191C', 'hornedge': '#A48FA8', 'button': '#2A262C',
    'hair': '#E9E0F2', 'shade': '#B9A5D2', 'inner': '#A08BBE',
}

HEAD = [(640.5, 3, -43, -38), (641.5, 7, -45, -32), (644, 14, -47, -21), (648, 23, -50, -8),
    (653, 32, -53, 9), (658.5, 40, -55.5, 26), (663, 46, -56, 36), (668, 51, -57.5, 43),
    (673, 55, -58, 49), (676, 57, -58, 51), (679, 58.5, -58, 54), (683, 60, -58.5, 57),
    (688, 62, -59, 61), (693, 63, -60, 64), (698, 64, -61.5, 66), (704, 66, -64, 68),
    (718, 67, -69, 71), (733, 66, -69, 71), (748, 63, -65, 67), (762, 56, -58, 59), (774, 45, -48, 48),
        (784, 30, -32, 32), (790, 12, -12, 13)]
TORSO = [(494, 47, -55, 27), (510, 49, -57, 27), (530, 51, -60, 29), (548, 54, -63, 31), (566, 57, -64, 34), (584, 60, -60, 37), (600, 62, -52, 39),
         (611, 52, -42, 36), (620, 36, -32, 30), (628, 23, -23, 23)]
SKIRT = [(497, 48, -57, 28), (480, 53, -60, 30), (478, 54, -61, 31), (460, 59, -66, 43), (440, 64, -73, 55), (405, 74, -85, 75), (370, 85, -95, 94),
      (330, 99, -105, 114), (290, 115, -115, 132), (250, 133, -123, 145), (212, 151, -128, 152)]
LEG = [(300, 8, 60, -23, 34), (250, 7, 60, -19, 36), (205, 6, 59, -15, 38), (180, 6, 59, -10, 43), (158, 6.5, 57, -6, 46), (135, 8, 54, -3, 45), (110, 9, 47, 1, 41),
    (85, 8, 41, 4, 36), (71, 6, 38, 4, 34), (62, 5, 38, 3, 35), (54, 4, 38, 1, 35), (46, 4, 37, -4, 36), (39, 4, 37, -11, 36), (33, 3, 38, -20, 37),
    (25, 2.5, 40, -33, 38), (19, 1.5, 41, -41, 39), (14, 1, 42, -45, 40), (10, 1, 42, -46, 40), (6, 2, 41, -44, 39), (3, 5, 38, -39, 35)]
SLEEVE = [(613, 42, 64, -12, 26), (605, 42, 75, -17, 31), (588, 44, 84, -21, 33), (560, 46, 92, -24, 33), (530, 48, 100, -28, 31), (500, 49, 110, -33, 28),
          (470, 53, 121, -40, 27), (445, 58, 130, -47, 25), (435, 60, 132, -51, 24), (427, 63, 131, -52, 22), (418, 68, 128, -50, 18), (412, 73, 124, -47, 13), (402, 82, 115, -37, 3)]
CUFF = [(405, 83, 114, -36, 2), (400, 82, 117, -40, 3), (392, 83, 123, -46, 4), (382, 86, 131, -54, 7), (372, 91, 137, -60, 9), (364, 96, 139, -62, 9)]


def front(rows, x, z, p=2.0):
    """y of the front surface of a symmetric (z, hx, y0, y1) table."""
    hx, y0, y1 = table(rows, z)
    k = max(0, 1 - abs(x / hx) ** p) ** (1 / p)
    return (y0 + y1) / 2 - (y1 - y0) / 2 * k


def rings(rows, n, p=2.0):
    return [oval(n, -hx, hx, y0, y1, z, p) for z, hx, y0, y1 in rows]


def head():
    s = Shape('Head')
    rows = rings(HEAD, 40, 2.15)
    for row in rows:
        for index, (horizontal, depth, height) in enumerate(row):
            if depth >= -21 or not 648 <= height <= 704:
                continue
            lateral = abs(horizontal)
            nose = 5.0 * math.exp(-(lateral / 7.5) ** 2 - ((height - 676) / 4.7) ** 2)
            mouth = 1.1 * math.exp(-(lateral / 9) ** 2 - ((height - 658) / 3.8) ** 2)
            cheek = 2.5 * math.exp(-((lateral - 32) / 16) ** 2 - ((height - 673) / 10) ** 2)
            orbit = 1.2 * math.exp(-((lateral - 29) / 15) ** 2 - ((height - 690) / 7) ** 2)
            row[index] = (horizontal, depth - nose - mouth - cheek + orbit, height)
    ids = s.grid(rows, 'skin')
    s.ladder(ids[0], 'skin')
    s.ladder(ids[-1], 'skin')
    s.grid(rings([(616, 15, -18, 19), (636, 15, -18, 20), (656, 16, -20, 22)], 12), 'skin')
    return s


def ears():
    s = Shape('Ears')
    section = [(0, 1), (0.65, 0.84), (1, 0.22), (0.88, -0.5), (0.3, -0.94),
               (-0.45, -1), (-0.94, -0.74), (-0.58, -0.41), (-0.52, 0.35), (-1, 0.76)]
    rows = []
    for along in (0, 0.22, 0.48, 0.73, 0.9):
        depth = 19 + 31 * along
        height = 678 + 6 * along - 10 * along * (1 - along)
        radius = (1 - along) * (1 + 0.32 * along)
        rows.append([(49 + 67 * along, depth + 13 * radius * back, height + 16 * radius * up)
                     for back, up in section])
    ids = s.grid(rows, lambda band, column: 'ear' if 6 <= column <= 8 else 'skin', seam=2)
    s.tip(ids[-1], (116, 50, 684), 'skin', seam=2)
    return s.mirror()


def torso():
    s = Shape('Torso')
    rows = rings(TORSO, 24, 2.3)
    s.grid(rows, lambda i, j: 'shirt' if (j < 4 or j > 19) and i < 8 else 'black')
    return s


def collar():
    s = Shape('Collar')
    n = 48
    rows = []
    for hx, y0, y1, z, wave in ((22, -23, 23, 634, 0), (43, -42, 34, 620, 0), (58, -53, 40, 604, 0.4), (66, -59, 44, 591, 1)):
        ring = []
        for i, (x, y, _) in enumerate(oval(n, -hx, hx, y0, y1, 0, 2.1)):
            side = abs(math.sin(2 * math.pi * i / n))
            scallop = wave * (0, 0.8, 1, 0.8)[i % 4]
            ring.append((x * (1 + 0.05 * scallop), y * (1 + 0.05 * scallop), z + 13 * side ** 2 * (1 if hx > 30 else 0) * (hx / 66) - 6 * scallop))
        rows.append(ring)
    s.grid(rows, 'black')
    s.grid([oval(16, -20, 20, -22, 21, 630), oval(16, -18.5, 18.5, -21, 21, 635)], 'white')
    flap = []
    for step in range(7):
        phase = step / 6
        inner = 1 + 15 * phase
        outer = 18 + 11 * math.sin(phase * math.pi) + 1.6 * phase
        flap.append([(inner, -34 - 25 * phase, 629 - 24 * phase),
                     ((inner + outer) / 2, -32 - 27 * phase, 633 - 27 * phase),
                     (outer, -24 - 33 * phase, 637 - 31 * phase)])
    m = Shape('')
    m.grid(flap, 'white', close=False)
    m.mirror()
    base = s.add(m.v)[0]
    for f, uv in zip(m.f, m.uv):
        s.face([base + i for i in f], 'white', uv)
    return s


def jabot():
    s = Shape('Jabot')
    ids = s.grid([oval(12, -5, 5, -45, -36, 628), oval(12, -7, 7, -53, -42, 618), oval(12, -14, 14, -62, -46, 604), oval(12, -20, 20, -67, -48, 592)], 'white')
    s.ladder(ids[0], 'white')
    s.ladder(ids[-1], 'shade')
    return s


def placket():
    s = Shape('Placket')
    zs = [592, 574, 555, 536, 517, 497]
    s.grid([[(x, front(TORSO, x, z, 2.3) - d, z) for x, d in ((-7, 0.5), (-6, 2.5), (6, 2.5), (7, 0.5))] for z in zs], 'white', close=False)
    m = Shape('')
    rows = []
    for i in range(25):
        z = 592 - i * 95 / 24
        w = math.sin(i * math.pi / 2)
        edge = 21 + 2.5 * w
        rows.append([(7, front(TORSO, 7, z, 2.3) - 1, z), (13, front(TORSO, 13, z, 2.3) - 4.5 - 1.5 * w, z), (edge, front(TORSO, edge, z, 2.3) - 3 + 2.5 * w, z - 1.5)])
    m.grid(rows, lambda i, j: 'white' if j or i % 4 < 2 else 'shade', close=False)
    m.mirror()
    base = s.add(m.v)[0]
    for f, uv, mat in zip(m.f, m.uv, m.m):
        s.face([base + i for i in f], mat, uv)
    for z in (590, 571, 546, 521, 502):
        y = front(TORSO, 0, z, 2.3) - 3
        ring = s.add([(2.8 * math.sin(k * math.pi / 3), y, z + 2.8 * math.cos(k * math.pi / 3)) for k in range(6)])
        top = s.add([(1.6 * math.sin(k * math.pi / 3), y - 1.4, z + 1.6 * math.cos(k * math.pi / 3)) for k in range(6)])
        for k in range(6):
            s.face((ring[k], ring[(k + 1) % 6], top[(k + 1) % 6], top[k]), 'button')
        s.ladder(top, 'button')
    return s


def sleeves():
    s = Shape('Sleeves')
    rows = []
    for height, left, right, near, far in SLEEVE:
        center = (left + right) / 2
        depth = (near + far) / 2
        drop = (613 - height) / 211
        gather = 0.026 * math.sin(math.pi * drop) + 0.06 * drop ** 4
        ring = []
        for index, (lateral, back, _) in enumerate(oval(18, left, right, near, far, height, 2.1)):
            phase = 4 * math.tau * index / 18 - 0.6 * math.pi + 0.35 * (1 - drop)
            scale = 1 - gather * math.cos(phase)
            ring.append((center + (lateral - center) * scale, depth + (back - depth) * scale, height))
        rows.append(ring)
    ids = s.grid(rows, lambda band, column: 'fold' if column in (1, 10) and band > 1 else 'black')
    s.ladder(ids[0], 'black')
    s.ladder(ids[-1], 'black')
    return s.mirror()


def cuffs():
    s = Shape('Cuffs')
    rows = []
    for height, left, right, near, far in CUFF:
        center = (left + right) / 2
        depth = (near + far) / 2
        drop = (405 - height) / 41
        ring = []
        for index, (lateral, back, _) in enumerate(oval(42, left, right, near, far, height)):
            angle = math.tau * index / 42
            wave = math.sin(7 * angle + 0.3 * (1 - drop))
            scale = 1 + 0.095 * drop * wave
            hem = drop ** 2 * (6 * math.sin(angle) - 3.2 * wave)
            ring.append((center + (lateral - center) * scale, depth + (back - depth) * scale, height + hem))
        rows.append(ring)
    s.grid(rows, lambda band, column: 'shade' if column % 6 == 4 and band else 'white')
    return s.mirror()


def _sweep(path, radii, sides, upper_start=False):
    rows = []
    for index, (width, depth) in enumerate(radii):
        tangent = (path[index + 1] - path[max(0, index - 1)]).normalized()
        normal = tangent.cross(Vector((1, 0, 0))).normalized()
        across = normal.cross(tangent)
        if upper_start:
            normal.negate()
        rows.append([path[index] + across * (width * math.sin(angle)) + normal * (depth * math.cos(angle))
                     for angle in (math.tau * sample / sides for sample in range(sides))])
    return rows


def hands():
    s = Shape('Hands')
    palm = [(406, 91, 107, -28, -8), (382, 101, 117, -38, -18), (368, 105, 120, -40, -20),
            (356, 109, 123, -47, -21), (345, 111, 124, -50, -22), (337, 112, 123, -49, -23)]
    ids = s.grid([oval(12, left, right, near, far, height, 2.6) for height, left, right, near, far in palm], 'stocking')
    s.ladder(ids[-1], 'stocking')
    for depth, end, radius, curl in ((-45.5, 309, 3.3, 3.4), (-39, 305, 3.45, 4.2), (-32.5, 307, 3.3, 5), (-26.5, 314, 2.9, 5.6)):
        root = 340 + 0.025 * (depth + 38) ** 2
        spread = (depth + 38) * 0.14
        path = [Vector((117.5 + 1.1 * math.sin(math.pi * along) - curl * along ** 2,
                        depth + spread * along + 1.5 * along ** 2, root + (end - root) * along))
                for along in (0, 0.32, 0.45, 0.66, 0.79, 0.94, 1)]
        radii = [(radius * weight, 0.91 * radius * weight) for weight in (1.04, 0.93, 0.97, 0.82, 0.84, 0.61)]
        finger = s.grid(_sweep(path, radii, 6), 'stocking')
        s.tip(finger[-1], path[-1], 'stocking')
    path = [Vector(point) for point in ((115, -40, 361), (111, -46, 355), (108.5, -50, 350),
                                        (107, -52, 343), (107, -52.5, 339), (107.5, -52, 331), (108, -51.5, 329))]
    thumb = s.grid(_sweep(path, [(radius, radius * 0.92) for radius in (4.6, 4.2, 4.3, 3.5, 3.6, 2.4)], 6), 'stocking')
    s.tip(thumb[-1], path[-1], 'stocking')
    return s.mirror()


def skirt():
    s = Shape('Skirt')
    rows = []
    for height, width, near, far in SKIRT:
        drop = max(0, (478 - height) / 266)
        depth = (near + far) / 2
        ring = []
        for index, (lateral, back, _) in enumerate(oval(96, -width, width, near, far, height, 2.05)):
            angle = math.tau * index / 96
            wave = math.cos(12 * angle)
            pleat = wave + 0.16 * (1 - wave ** 2)
            scale = 1 + 0.04 * drop * (1.5 - 0.5 * drop) * pleat
            lift = (60 * 57 / 176) * math.sin(angle) ** 2 - 4 * pleat
            ring.append((lateral * scale, depth + (back - depth) * scale, height + drop ** 3 * lift))
        rows.append(ring)
    s.grid(rows, lambda band, column: 'fold' if band > 1 and column % 8 in (0, 7) else 'black')
    return s


def legs():
    s = Shape('Legs')
    rows = []
    for height, left, right, near, far in LEG:
        foot = max(0, 1 - height / 46)
        center = (left + right) / 2
        ring = []
        for lateral, back, _ in oval(16, left, right, near, far, height, 2.1 + 0.7 * foot):
            length = (back - near) / (far - near)
            arch = math.exp(-((length - 0.57) / 0.19) ** 2)
            scale = 1 - foot * (0.14 * length + 0.085 * arch)
            ring.append((center + (lateral - center) * scale, back, height))
        rows.append(ring)
    ids = s.grid(rows, 'stocking')
    s.ladder(ids[-1], 'stocking')
    return s.mirror()


def horns():
    s = Shape('Horns')
    path = curve([(49, 10, 746), (60, 24, 761), (69, 53, 793), (72, 86, 804),
                  (71, 114, 797), (69, 138, 790), (68, 159, 800), (67, 176, 822)], 14)
    profile = [(0, 20, 28), (1.5, 25, 34), (4, 27, 31), (6, 23, 26),
               (8, 16, 20), (10, 10, 15), (11.5, 5, 9), (13, 0, 0)]
    rows = _sweep(path, [table(profile, index) for index in range(len(path) - 1)], 12, upper_start=True)
    ids = s.grid(rows, 'horn')
    s.tip(ids[-1], path[-1], 'horn')
    spur = s.add([rows[2][3].lerp(path[2], 0.16), rows[4][4].lerp(path[4], 0.16),
                  rows[3][2].lerp(path[3], 0.16), (99, 42, 801)])
    for face in ((0, 1, 3), (1, 2, 3), (2, 0, 3)):
        s.face([spur[index] for index in face], 'hornedge')
    return s.mirror()


PARTS = [head, ears, torso, collar, jabot, placket, sleeves, cuffs, hands, skirt, legs, horns]
ANGLES = {'Horns': 0, 'Skirt': 60, 'Cuffs': 60, 'Collar': 50, 'Torso': 60, 'Head': 80, 'Hands': 60, 'Legs': 60, 'Sleeves': 60}
