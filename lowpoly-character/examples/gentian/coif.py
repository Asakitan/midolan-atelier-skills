"""Gentian: offset part, overlapping cheek blades and two open, turning loops.

Each section uses the common drawing chart (front u, v, profile u). Smaller
profile u is nearer the frontal viewer. Ends of a blade share one vertex.
"""
from functools import lru_cache

import numpy as np

from charbuild.locks import sweep_lock
from charbuild.patterns import Piece, sample, skin, tube
from charbuild.surfaces import first_hit


def _rise(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _cap():
    # Equal-angle sectors end above the eyes but continue to the nape. No
    # horizontal closing disk: the hem returns on a shaded inner shell.
    # v, half width, foremost support, rearmost support.
    rows = np.array([
        (55.6, 0., 668., 668.), (56.4, 9., 660., 678.),
        (59., 18.5, 651., 687.), (63., 26., 642., 694.),
        (70., 34.5, 634., 702.), (78., 40.8, 627., 707.),
        (90., 46.3, 620., 713.), (105., 49., 616., 717.),
        (119., 49.3, 618., 718.5), (132., 47.6, 624., 717.),
        (146., 44., 635., 713.), (158., 37., 646., 707.),
        (167., 30., 654., 700.), (174., 21., 661., 690.)])
    a = np.arange(72)*(2.*np.pi/72)
    c, s = np.cos(a), np.sin(a)
    hem = 166. + 2.6*np.sin(4.*a-.2) - 64.*_rise(c, -.15, .43)
    v = rows[0, 0] + (hem-rows[0, 0])*np.linspace(.028, 1., 27)[:, None]**1.53
    chart = sample(rows, 6, along=rows[:, 0])
    radius, fore, aft = (np.interp(v, chart[:, 0], q) for q in chart.T[1:])
    cx = 277.225 + .65*np.sin(2.*a)*_rise(v, 70., 104.)
    x = cx + s*radius
    d = .5*((1.+c)*fore + (1.-c)*aft)
    outer = np.stack((x, v, d), axis=-1)
    inner = np.stack((cx+.925*(x-cx), v+3.-4.*_rise(v, 74., 162.),
                      666.+.925*(d-666.)), axis=-1)
    verts, faces = skin(np.concatenate((inner, outer[::-1])))
    verts[-1] = [277.225, rows[0,0], 668.]
    cols = len(a)
    tint = []
    for i, face in enumerate(faces):
        level = i//cols
        if level >= 53:
            tint.append('shade' if i%2==0 else 'frost')
        elif level < 27:
            tint.append('shade')
        else:
            tint.append('frost')
    return Piece('Coif.Crown', verts, faces, tint, .43, 'hair_ink', joint='Head')


def _blade(name, rows, *, fill='frost', turn='cloud', pen=.53):
    """v, first edge (u, d), other edge (u, d), lens thickness.

    The two edges vary independently. Rigidly rotating a flat frontal
    silhouette would either obscure the temporal corner or bury the tip.
    """
    a = np.asarray(rows, float)
    v, x, d, u, z, h = sample(a, 3, along=a[:, 0])[:-1].T
    w = np.hypot(u-x, z-d)
    # A flattened lens with rails at the two endpoints of each chord.
    i = np.arange(12)
    t = np.abs(i-6)/6.
    k = 2.*t*(1.-t)*np.where(i<6, 1., -1.)
    xx = x[:, None] + np.outer(u-x, t) + np.outer((z-d)*h/w, k)
    dd = d[:, None] + np.outer(z-d, t) - np.outer((u-x)*h/w, k)
    vv = np.broadcast_to(v[:, None], xx.shape)
    p, f = skin(np.stack((xx, vv, dd), axis=-1))
    p[-1] = [a[-1,1], a[-1,0], a[-1,2]]
    if name.startswith('Wisp.Cheek'):
        # Lift only the final inward edge. The outside of the arc still
        # drops a little farther, changing a spear into a curved return.
        lift = np.exp(-np.square((np.abs(p[:,0]-277.225)-25.5)/4.8))
        p[:,1] -= 1.65*lift*_rise(p[:,1], 149., 156.)
    # Keep the broad lit plane uninterrupted. Reserve a narrow cool edge
    # for the turn and the sheltered side of each section.
    order = 1 if np.median(u-x)>0. else -1
    ridge = np.arange(len(f)) % 12
    if order < 0:
        ridge = (ridge+6) % 12
    paint = np.where((ridge==0) | (ridge>=6), turn, fill)
    if name.startswith('Fringe.'):
        paint[:12*6] = fill
    paint[-24:] = fill
    q = (v-a[0,0])/(a[-1,0]-a[0,0])
    weight = np.interp(q, [0., .24, .60, .89, 1.], [0., .45, .88, 1., .8])
    pressure = np.r_[np.repeat(weight, 12), 0., .71]
    return Piece(name, p, f, paint.tolist(), pen, 'hair_ink', pressure, 'Head')


def _fringe():
    # The central tip passes through the gap between the eyes. The two
    # open wedges either side preserve the front-most lashes at eye height.
    yield _blade('Fringe.Bridge', [
        (62, 280,655, 285,655, 2),
        (70, 270,640, 290,639, 5),
        (86, 265,626, 295,628, 8),
        (104, 264,616, 294,619, 10),
        (115, 264,615, 292,617, 10),
        (122, 265,619, 291,620, 8),
        (128, 269,625, 289,625, 5),
        (132, 273,627.6, 286,627.6, 3),
        (135, 276.7,629, 282,629, 2),
        (136.3, 277.3,629.6, 280,629.6, 1),
        (137.8, 277.0,630.2, 277.0,630.2, 0)])
    yield _blade('Fringe.Part.R', [
        (67, 271,644, 278,641, 3),
        (76, 255,634, 273,630, 7),
        (89, 246,629, 266,622, 8),
        (102, 242,630, 258,618, 9),
        (113, 243,632, 256,619, 8),
        (122, 245,631, 252,625, 5),
        (128, 248,633, 248,633, 0)])
    yield _blade('Fringe.Seam.R', [
        (71, 270,637, 277,637, 3),
        (85, 258,628, 272,623, 7),
        (99, 256,621, 267,615, 8),
        (113, 257,622, 267,616, 7),
        (122, 258,623, 264,619, 4),
        (127, 261,624, 261,624, 0)], pen=.42)
    yield _blade('Fringe.Part.L', [
        (68, 289,640, 295,643, 2),
        (80, 291,626, 306,636, 6),
        (95, 296,619, 314,633, 9),
        (110, 300,621, 314,636, 9),
        (119, 302,625, 311,638, 7),
        (125, 304,631, 308,638, 4),
        (128, 305,637, 305,637, 0)])
    yield _blade('Fringe.Seam.L', [
        (67, 282,650, 289,650, 2),
        (82, 285,627, 297,632, 6),
        (99, 289,616, 302,622, 8),
        (111, 288,617, 301,624, 7),
        (122, 290,621, 298,625, 5),
        (127, 290,624, 294,627, 3),
        (129.3, 289.2,628, 289.2,628, 0)], pen=.42)
    yield _blade('Fringe.Slip', [
        (68, 277,646, 281,646, 2),
        (78, 271,633, 287,630, 5),
        (92, 269,621, 290,620, 7),
        (103, 269,616, 288,615, 8),
        (112, 270,616, 282,614, 6),
        (117, 271,616, 277,615, 4),
        (121, 270,616, 270,616, 0)], turn='frost', pen=.16)


def _cheek():
    for side, key in ((-1, 'R'), (1, 'L')):
        def sheet(name, stations, **style):
            a = np.array(stations, float)
            a[:, [1, 3]] = 277.225 + side*a[:, [1, 3]]
            return _blade('Wisp.'+name+'.'+key, a, **style)

        # The anterior rail moves out around the eye opening before
        # turning back to meet the jaw. The longer return sits behind it.
        yield sheet('Fore', [
            (68, 10,643, 15,650, 2), (78, 20,631, 32,646, 6),
            (92, 29,625, 42,645, 10), (106, 32,626, 46,652, 12),
            (116, 34,637, 46,662, 11), (124, 36,646, 44,665, 10),
            (130, 37.8,654, 43,665, 9), (137, 36.6,654.6, 41,662, 8),
            (142, 33.8,651, 38,657, 5), (145, 31,647.8, 35,652.5, 3),
            (146.8, 29.2,645.8, 29.2,645.8, 0)])
        yield sheet('Cheek', [
            (70, 17,648, 24,659, 2), (80, 26,643, 36,658, 6),
            (95, 39,648, 47,666, 10), (113, 43,655, 49,677, 13),
            (131, 43,660, 50,681, 15), (143, 39,658, 47,677, 11),
            (150, 33,651, 42,670, 7), (154, 28,646, 37,663, 5),
            (155.5, 26.2,644.6, 33,657, 3),
            (156.7 if side>0 else 156.2, 25.5,644, 25.5,644, 0)])
        yield sheet('Ear', [
            (82, 31,651, 40,676, 4), (101, 41,664, 49,690, 10),
            (123, 44,673, 50,692, 13), (141, 44,675, 49,693, 14),
            (153, 40,668, 44,684, 9), (158, 38,666, 41,675, 5),
            (161, 36,661, 36,661, 0)], pen=.41)


def _ribbon(name, stations, axis, *, count=24, pen=.40, shade='cloud'):
    a = np.asarray(stations, float)
    lock = sweep_lock(a[:, :3], a[:, 3], a[:, 4], axis,
                      sides=12, samples=count)
    if not lock['diagnostics']['ok']:
        raise ValueError(name + ': check curvature before painting')
    f = lock['faces']
    col = (np.arange(len(f))//2) % 12
    tint = np.where((col==0) | (col==11), shade, 'frost').tolist()
    tint[-24:] = ['frost']*24
    weight = np.interp(lock['s'][:-1], [0., .24, .72, 1.], [.05, .8, 1., .72])
    return Piece(name, lock['vertices'], f.tolist(), tint, pen, 'hair_ink',
                 np.r_[np.repeat(weight, 12), 0., .67], 'Head')


def _loops():
    # The rear corners of the two loose arcs tuck back towards the knots.
    # Their crowns have distinct heights even though they overlap in profile.
    yield _ribbon('Coif.Loop.L', [
        (303,77,686, 6,4), (306,62,695, 8,5), (309,48,698, 11,6),
        (319,39,706, 12,7), (332,35,720, 13,7), (347,37,736, 12,7),
        (361,45,749, 11,6), (371,58,757, 11,6), (373,71,760, 11,6),
        (369,81,755, 9,5), (360,87,746, 6,4), (349,87,736, 0,0)],
        (.75, .1, .67), count=34, pen=.44)
    yield _ribbon('Coif.Loop.R', [
        (264,71,684, 6,4), (266,53,693, 8,5), (262,40,701, 10,6),
        (252,32,714, 12,6), (239,33,729, 13,7), (224,42,744, 12,6),
        (209,54,754, 11,6), (200,69,757, 10,6), (198,79,753, 8,5),
        (205,86,745, 6,4), (216,88,735, 0,0)],
        (-.73, .05, .68), count=34, pen=.43)


def _back():
    for side, key in ((-1, 'R'), (1, 'L')):
        def sheet(name, stations, **style):
            a = np.array(stations, float)
            a[:, [1, 3]] = 277.225 + side*a[:, [1, 3]]
            return _blade('Coif.'+name+'.'+key, a, **style)

        # Short rear planes join the two tied roots below the part.
        yield sheet('Knot', [
            (64, 12,677, 16,678, 2), (71, 14,689, 31,681, 8),
            (79, 20,702, 43,691, 14), (89, 27,710, 48,692, 15),
            (109, 30,710, 49,688, 14), (127, 32,707, 46,686, 12),
            (145, 34,699, 41,684, 8), (155, 35,686, 35,686, 0)],
            turn='frost', pen=.37)
        yield sheet('Nape', [
            (121, 36,662, 42,677, 5), (137, 33,661, 45,680, 10),
            (151, 29,663, 41,679, 11), (161, 24,663, 35,677, 10),
            (169, 18,661, 27,671, 7), (175, 15,659, 15,659, 0)],
            fill='cloud', turn='shade', pen=.37)
        yield sheet('Sweep', [
            (113, 29,683, 42,691, 4), (135, 29,680, 45,696, 12),
            (149, 31,673, 44,701, 12), (162, 33,672, 43,691, 11),
            (171, 31,673, 40,686, 9), (178, 28,678, 35,689, 6),
            (182, 25,687, 30,694, 3),
            (185 if side>0 else 184, 23,699, 23,699, 0)], pen=.43)
        yield sheet('Petal', [
            (128, 18,707, 35,692, 5), (145, 13,710, 40,697, 10),
            (156, 12,705, 37,690, 10), (164, 15,699, 34,683, 10),
            (169, 22,694, 32,686, 7), (173, 31,685, 31,685, 0)],
            turn='cloud', pen=.35)
    yield _ribbon('Wisp.Flip.R', [
        (236,132,681, 6,4), (232,143,680, 11,6), (230,151,680, 12,7),
        (226,157,679, 9,5), (219,160,677, 0,0)],
        (.47, 0., .88), count=16, pen=.36)


def _front():
    yield _cap()
    yield from _fringe()
    yield from _cheek()
    yield from _back()


@lru_cache(maxsize=1)
def _screen():
    points, triangles = [], []
    offset = 0
    for part in _front():
        points.append(part.points)
        for face in part.faces:
            for j in range(1, len(face)-1):
                triangles.append((face[0]+offset, face[j]+offset, face[j+1]+offset))
        offset += len(part.points)
    return np.concatenate(points), np.asarray(triangles)


def front_u(x, v):
    """Nearest forelock/crown depth on the front chart; NaN outside hair."""
    x, v = np.broadcast_arrays(x, v)
    orig = np.column_stack((x.ravel(), v.ravel(), np.zeros(x.size)))
    d, ids, _ = first_hit(orig, np.broadcast_to([0., 0., 1.], orig.shape), *_screen())
    return np.where(ids>=0, d, np.nan).reshape(x.shape)


_COMBS = (
    # Left and right parts, broken at the cowlick.
    ((262,70), (269,67), (275,67), (281,69)),
    ((290,70), (295,68), (301,69), (309,73)),
    ((272,73), (266,78), (258,88), (254,100), (253,111), (251,120)),
    ((289,79), (290,88), (289,98), (285,106), (279,113), (270,120)),
    ((297,91), (300,100), (300,109), (297,119), (293,125)),
    ((291,73), (300,77), (308,85), (313,96), (315,109), (315,118)),
    ((264,109), (265,118), (268,126), (272,131)),
    ((238,106), (235,117), (237,130), (240,137)),
    ((321,103), (323,113), (322,125), (318,135), (310,144)),
    ((231,126), (233,135), (238,144), (246,152)),
    ((329,123), (327,136), (322,145), (313,152)),
)

_GATHER = (
    ((276,63), (271,69), (263,74), (253,77)),
    ((256,101), (264,99), (275,91), (281,88), (290,88), (299,84)),
    ((280,67), (287,74), (296,77), (303,77)),
    ((278,102), (269,112), (256,120), (248,122)),
    ((282,112), (293,116), (304,115)),
    ((277,122), (269,134), (258,141)),
)


def _press(name, strokes, width, color, *, back=False):
    # Ink is laid on the actual hair surface, not a flat drawing in front
    # of it. Keep each stroke on one continuous patch of visible material.
    traces = [sample(rows, 5) for rows in strokes]
    x, v = np.concatenate(traces).T
    if back:
        ray = np.column_stack((x, v, np.full_like(x, 810.)))
        hit, _, _ = first_hit(ray, np.broadcast_to([0., 0., -1.], ray.shape), *_screen())
        d = 810.-hit
    else:
        d = front_u(x, v)
    points, faces = [], []
    base = start = 0
    for trace in traces:
        end = start + len(trace)
        line = np.column_stack((trace, d[start:end]))
        t = np.linspace(0., 1., len(line))
        size = .023 + width*np.sin(np.pi*t)**.85
        p, f = tube(line, size, steps=1, sides=6)
        points.append(p)
        faces.extend([[index+base for index in face] for face in f])
        base += len(p)
        start = end
    return Piece(name, np.concatenate(points), faces, color, joint='Head')


def pieces(plan, data):
    """Yield the short hair layers attached to the head."""
    yield from _front()
    yield from _loops()
    yield _press('Fringe.Pen', _COMBS, .208, '#53596E')
    yield _press('Coif.Gather', _GATHER, .145, '#778BAA', back=True)
