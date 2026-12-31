"""Kite's relaxed gloves. Each glove is a closed cage with shared finger webs.

Work in (X, down, Z), in drawing units. The radial strip turns toward the
viewer. In the final pass, register to the supplied wrist, lip, knuckle and
longest fingertip, then reflect both geometry and winding.
"""
import numpy as np


# The paper study: transverse half-width, dorsovolar half-thickness and
# obliquity at each station. The cap stays inside the contrast cuff.
_PALM = [
    #    x     v     z     w     h    turn
    (84.25, 433, 54.2,  8.6,  5.6, 21),
    (85.00, 437, 55.0,  8.7,  5.4, 22),
    (86.30, 445, 56.8,  9.8,  5.1, 23),
    (87.40, 451, 57.9, 11.0,  4.9, 25),
    (89.00, 458, 59.1, 12.4,  4.53, 27),
    (90.68, 465, 60.0, 13.30,  4.02, 30),
    (91.50, 469, 60.0, 12.95,  3.56, 30),
]

# Four long fingers, little to index. Each row: (x, v, z, width radius,
# pad radius). Fingertips are rounded independently of the grip bend.
_REST = (
    ((97.05, 476.5, 51.8, 2.12, 2.18), (97.45, 479.0, 51.6, 2.06, 2.11),
     (97.30, 483.1, 51.7, 2.00, 2.04), (96.20, 487.4, 52.3, 1.85, 1.92),
     (94.75, 490.0, 53.1, 1.62, 1.74), (93.78, 492, 53.45, 0, 0)),
    ((94.2, 477.5, 57.0, 2.38, 2.36), (95.2, 481.0, 57.1, 2.23, 2.34),
     (95.65, 485.6, 57.4, 2.22, 2.26), (94.8, 492.0, 58.2, 2.04, 2.19),
     (92.7, 496.8, 59.0, 1.82, 1.86), (91.4, 499, 59.4, 0, 0)),
    ((91.8, 477.9, 62.4, 2.44, 2.47), (92.85, 482.0, 62.55, 2.30, 2.4),
     (93.30, 486.45, 62.85, 2.29, 2.32), (92.1, 494, 63.48, 2.12, 2.18),
     (90.8, 499.7, 63.85, 1.87, 1.97), (90.3, 502, 64, 0, 0)),
    ((88.48, 477, 67.6, 2.41, 2.42), (89.34, 481.0, 67.9, 2.32, 2.39),
     (89.70, 486.1, 68.2, 2.25, 2.29), (88.7, 492.7, 68.65, 2.10, 2.19),
     (87.65, 497.8, 69.0, 1.77, 1.88), (87.35, 500, 69.15, 0, 0)),
)

# The thumb leaves a window in the thenar slope, not the knuckle strip.
# The last value tips each ellipse out of the long-finger plane.
_THUMB = (
    (82.38, 465.2, 72.3, 2.65, 3.18, 47),
    (82.45, 468.2, 72.6, 2.55, 2.78, 21),
    (82.55, 472.0, 73.4, 2.38, 2.54, 13),
    (82.80, 476.0, 74.1, 2.29, 2.30,  6),
    (83.65, 481.6, 75.1, 1.95, 1.87,  0),
    (84.0, 484.0, 75.2, 0, 0, 0),
)


def _frame(turn):
    angle = np.deg2rad(turn)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([-s, 0, c]), np.array([c, 0, s])


def _sections():
    """Dorsal arc, radial edge, palmar arc, little edge. Last ring has scallops."""
    grid = np.arange(-8, 9)
    for x, v, z, width, height, angle in _PALM:
        a, n = _frame(angle)
        t = grid / 8.4
        mid = [x, v, z] + width*t[:, None]*a
        thick = height * np.sqrt(1-t**4)
        # The radial pad swells on the palm side below the thumb.
        pad = 1.0 + .18*np.exp(-((t-.6)/.26)**2 - ((v-457)/9)**2)
        yield np.vstack((mid+thick[:, None]*n, [x, v, z]+a*width,
                         (mid-(pad*thick)[:, None]*n)[::-1], [x, v, z]-a*width))

    a, n = _frame(29)
    mid = [92.15, 0, 60.] + 1.48*grid[:, None]*a
    mid[:, 1] = np.interp(grid, [-8,-4,0,4,8], [471.9,474,475.5,474.8,472.8])
    thick = 1.57 + 1.21*np.abs(np.sin(grid*np.pi/4))
    yield np.vstack((mid+thick[:, None]*n, mid[-1]+.46*a,
                     (mid-thick[:, None]*n)[::-1], mid[0]-.46*a))


def _rounded(track):
    """A short compression crease at the bend and a cosine cap to a single pole."""
    track = np.asarray(track)
    for row, p in enumerate(track[:-1]):
        if row == 2:
            delta = track[3]-track[1]
            yield p-.34*delta/delta[1], False
        yield p, row == 2
        if row < len(track)-2:
            # A half-step of cubic Hermite softens the path across each joint.
            a, b, c = track[max(row-1, 0)], track[row+1], track[min(row+2, len(track)-2)]
            left = (b-a)/(b[1]-a[1])
            right = (c-p)/(c[1]-p[1])
            yield .5*(p+b)+.125*(b[1]-p[1])*(left-right), False
    a, b = track[-2:]
    for angle in (35, 65, 80):
        phi = np.deg2rad(angle)
        p = a + np.sin(phi)*(b-a)
        p[3:5] = a[3:5]*np.cos(phi)
        yield p, False


def _glove():
    verts, faces, paint = [], [], []

    def point(p):
        verts.append(p)
        return len(verts)-1

    def face(ids, colour):
        faces.append(ids)
        paint.append(colour)

    def bridge(start, end, colours):
        for i, colour in enumerate(colours):
            if colour:
                j = (i+1) % len(start)
                face([start[i], start[j], end[j], end[i]], colour)

    def cap(ring, p, colour):
        pole = point(p)
        for i in range(len(ring)):
            face([ring[i-1], ring[i], pole], colour)

    rows, ridges = [], []
    for r, section in enumerate(_sections()):
        # Scoop a saddle into the radial lip so the web recedes under the thumb.
        if r in (5, 6):
            recess = 1. if r == 5 else .66
            weights = [0.16,.36,.58,.89,1.,.82,.45,.14]
            section[15:23] += np.outer(weights, [1.32, 0., -.87])*recess
        # The three internal nodes of the thumb window do not belong to the skin.
        new = [None if r == 4 and 17 < i < 21 else point(p) for i,p in enumerate(section)]
        if not r:
            cap(new[::-1], section.mean(axis=0), 'sock_fold')
        else:
            colours = ['white']*16 + ['sock']*10 + ['linen']*7 + ['sock_fold']*3
            if r in (4, 5):
                colours[17:21] = [None]*4
            if r <= 2:
                colours = ['sock_fold']*len(section)
            if r == 6:
                ridges = [len(faces)+i for i in (3, 7, 11)]
            bridge(rows[-1], new, colours)
        rows.append(new)

    # Adjacent roots share a short dorsal-to-palmar edge pair, not overlapping
    # caps. Staggering these three passages gives a shallow continuous web.
    rim = rows[-1]
    webs = [rim[35]]
    for i in (4, 8, 12):
        webs.append(point(.5*(verts[rim[i]]+verts[rim[34-i]])+[0,.65,0]))
    webs.append(rim[17])
    roots = []
    for i in range(4):
        j = 4*i
        roots.append([webs[i]] + rim[j:j+5] + [webs[i+1]] + rim[30-j:35-j])
    roots.append(rows[3][17:22] + [rows[4][21]] + rows[5][17:22][::-1] + [rows[4][17]])

    theta = np.arange(12)*np.pi/6
    for finger, (ring, track) in enumerate(zip(roots, (*_REST, _THUMB))):
        if finger == 4:
            thumb_collar = range(len(verts), len(verts)+12)
        for p, crease in _rounded(track):
            w, h = p[3:5]
            if finger == 4:
                a, n = _frame(30)
                phi = np.deg2rad(p[5])
                up = np.cos(phi)*a - [0, np.sin(phi), 0]
                t = theta + np.pi/6
                section = p[:3] + w*np.cos(t[:,None])*n + h*np.sin(t[:,None])*up
                colours = ['white']*3 + ['sock']*3 + ['linen']*3 + ['sock']*3
                if crease:
                    colours[5:8] = ['hair_dark']*3
            else:
                a, n = _frame(np.interp(p[1], [475, 495], [29, 15]))
                strip = -w*np.cos(theta[:,None])*a
                section = p[:3] + strip + h*np.sin(theta[:,None])*n
                colours = ['sock'] + ['white']*5 + ['sock']*3 + ['linen']*3
                if crease:
                    colours[7:9] = ['hair_dark']*2
            new = [point(q) for q in section]
            bridge(ring, new, colours)
            ring = new
        cap(ring, np.asarray(track[-1][:3]), 'sock')
    # Relax only the opening and first knuckle saddles. The web then turns
    # through the crease instead of making a needle at a shared endpoint.
    p = np.asarray(verts)
    adjacent = [set() for _ in p]
    for loop in faces:
        for j, k in zip(loop, loop[1:]+loop[:1]):
            adjacent[j].add(k)
            adjacent[k].add(j)
    webs = {i for row in roots[:4] for i in row}
    band = set(roots[-1]).union(thumb_collar)
    for ids, count, mix in ((webs, 2, .38), (band, 3, .52)):
        ids = sorted(ids)
        for _ in range(count):
            mean = np.array([p[sorted(adjacent[j])].mean(axis=0) for j in ids])
            p[ids] += mix*(mean-p[ids])
    # Inset three tapered darts on the hand back. They use the cage surface,
    # not a decal hovering over it or another thin shell that needs an outline.
    marks = []
    for index, start, stop in zip(ridges, (.33, .19, .27), (.84, .86, .81)):
        corners = faces[index]
        a, b, c, d = p[corners]
        stroke = []
        for u, v in ((.49,start), (.71,start), (.43,stop), (.34,stop)):
            stroke.append(len(p)+len(marks))
            marks.append((1-v)*(a+u*(b-a)) + v*(d+u*(c-d)))
        faces[index], paint[index] = stroke, 'hair_dark'
        bridge(corners, stroke, ['white']*4)
    return np.vstack((p, marks)), faces, paint


def hands(figure):
    """A single unbroken glove per side; no independent animation channels."""
    p, faces, paint = _glove()
    joint = figure['joint']
    target = np.array([joint[k] for k in ('wrist','lip','mcp','middle')])
    design = np.array([[85,437,55], [89,462,60], [88,468,60], [90.3,502,64]])
    # Transport station offsets, not absolute centres: the drawn curl survives.
    p += np.column_stack([np.interp(p[:,1], design[:,1], d) for d in (target-design).T])
    p[:,1] = 135 - p[:,1]
    yield 'Glove.L', 'Base', paint, (p, faces)
    # Keep the same quad diagonal if the consumer splits faces from corner 0.
    other = [[f[0], *f[:0:-1]] for f in faces]
    yield 'Glove.R', 'Base', paint.copy(), (p*[-1,1,1], other)
