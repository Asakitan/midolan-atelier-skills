"""Gentian's balloon sleeves, fitted forearms and fitted dark gloves.

All controls are in the shared orthographic chart (front u, v, profile u).
The flower sits on R. Its unseen shoulder is a design continuation, not
another observed armhole. The hands use the front drawing's vertical reach.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin, tube

# Common rows: height, R silhouette, L silhouette, anterior and posterior.
# The shoulder root rolls underneath the jacket. The lower rows turn back
# around the fitted shaft; neither an open top nor a flat floating patch.
_CAP = np.array([
    [201.0, 235.5, 240.0, 312.6, 316.6, 675.0, 680.2],
    [203.0, 230.0, 244.0, 309.1, 319.5, 669.8, 687.1],
    [207.5, 224.4, 247.0, 306.8, 323.8, 664.7, 690.6],
    [214.0, 219.5, 246.3, 307.8, 328.7, 660.9, 693.4],
    [221.0, 215.2, 243.5, 310.3, 332.3, 658.0, 696.0],
    [231.0, 209.3, 240.9, 313.8, 338.0, 654.6, 698.8],
    [240.0, 205.1, 239.9, 315.0, 342.0, 652.6, 700.8],
    [246.0, 202.1, 239.7, 315.3, 345.0, 650.3, 702.0],
    [254.0, 199.4, 240.4, 315.6, 349.2, 646.7, 703.4],
    [262.0, 195.9, 241.9, 314.4, 353.8, 643.5, 704.6],
    [270.0, 193.5, 243.5, 312.1, 357.2, 640.0, 705.3],
    [273.0, 193.6, 244.4, 311.1, 357.3, 638.8, 705.4],
    [277.0, 195.1, 245.6, 309.7, 356.0, 638.5, 705.0],
    [282.0, 198.0, 247.3, 308.1, 353.0, 639.7, 702.6],
    [287.0, 201.8, 249.0, 306.8, 349.5, 641.8, 699.4],
    [291.0, 205.4, 249.5, 306.5, 345.0, 644.8, 695.9],
    [295.0, 210.4, 248.4, 307.9, 340.8, 649.3, 692.2],
    [298.0, 216.1, 245.8, 311.3, 334.8, 654.6, 688.0],
    [300.0, 224.9, 242.7, 314.1, 327.0, 662.5, 683.4],
    [300.7, 231.8, 239.0, 316.9, 322.6, 669.4, 680.5],
])
_POWER = 2.18
_SLEEVE_POWER = 2.08


def puff_sections():
    """Sampled profile rails per side, columns v, left, right, front, back."""
    a = sample(_CAP, 3, along=_CAP[:, 0])
    return {s: a[:, [0, i, i+1, 5, 6]] for s,i in [('R', 1), ('L', 3)]}


def _cuts(rows, v):
    return [np.interp(v, rows[:, 0], a) for a in rows.T[1:]]


def _extent(q, power=_POWER):
    return np.maximum(0., 1.-np.abs(q)**power)**(1./power)


def front_u(x, v):
    """Front depth of the puffs only. Outside their visible support use NaN."""
    x, v = np.broadcast_arrays(np.asarray(x, float), np.asarray(v, float))
    surface = np.full_like(x, np.nan)
    for rows in puff_sections().values():
        l, r, a, b = _cuts(rows, v)
        valid = (x >= l) & (x <= r) & (v >= rows[0, 0]) & (v <= rows[-1, 0])
        depth = .5*(a+b - (b-a)*_extent((2*x-l-r)/(r-l)))
        surface = np.where(valid, depth, surface)
    return surface


def _swatches(nrow, angle, side, cap):
    """Paint broad, near-black facets, not a radial specular ramp."""
    t = side*angle
    if cap:
        # Keep light and shadow on a continuous bias-cut panel. A row-wise
        # brightness test would make a staircase on the inflated side view.
        panel = np.where(np.sin(t) > .3, 'sable', 'dim')
        shadow = np.cos(t+.45) < -.86
    else:
        panel = np.where(np.cos(t+.27) > .80, 'sable', 'dim')
        shadow = np.cos(t+.52) < -.76
    return np.where(shadow, 'velvet', panel).tolist()*nrow + ['dim']*(2*len(angle))


def _loft(name, rows, sign, *, cap=False):
    """The pale return is angular: it reads in profile, not as white gloves."""
    n = 40 if cap else 28
    t = np.arange(n)*2*np.pi/n
    v, l, r, a, b = rows.T
    power = _POWER if cap else _SLEEVE_POWER

    def axis(lo, hi, u):
        f = np.sign(u)*abs(u)**(2./power)
        return .5*((lo+hi)[:,None]+(hi-lo)[:,None]*f)

    bias = (np.interp(v, [200,243,273,301], [-.04,.09,.06,-.09]) if cap else
            np.interp(v, [290,330,425], [0.,.075,-.04]))
    theta = t+bias[:,None]*np.sin(2*t)
    x = axis(l, r, np.sin(theta))
    d = axis(a, b, -np.cos(theta))
    verts, faces = skin(np.stack((x, np.broadcast_to(v[:,None], x.shape), d), -1))
    facing = np.cos(t)
    if cap:
        # The body's seam already reads from the front. Give the puff's
        # own silver rim only to the forward part of the superellipse,
        # using its section normal rather than a constant angular band.
        grad = 2.-2./power
        nx = abs(np.sin(theta))**grad / (r-l)[:,None]
        nz = np.maximum(0., np.cos(theta))**grad / (b-a)[:,None]
        front = nz / np.maximum(1.e-8, np.hypot(nx, nz))
        strength = np.clip((front-.83)/.11, 0., 1.)
        taper = np.interp(v, [201, 209, 275, 295, 301], [.2,.85,1.,.91,.24])
        pressure = taper[:,None]*strength
    else:
        # The rear edge only needs contrast in front of the skirt.
        rise = np.interp(v, [295, 327, 337], [.65,.65,.96])
        pressure = abs(facing)**3 * np.where(facing < 0., rise[:,None], .96)
    paint = _swatches(len(v)-1, t+np.pi/n, sign, cap)
    return Piece(name, verts, faces, paint, pen=.76, tone='silver',
                 pressure=np.r_[pressure.ravel(), 0., 0.])


def _welt(name, uv, radius, color, depth):
    """Map tapered piping to the garment *after* interpolating the stroke."""
    x, v, r = sample(np.c_[uv, radius], 3).T
    xyz = depth(x, v)
    return Piece(name, *tube(xyz, r, sides=7, steps=1), color)


def _surfaces(rows, side, power, inset=0.):
    """Two chart directions for piping on the same superellipse rails."""
    sign = 1 if side == 'L' else -1

    def front(x, v):
        l, r, a, b = _cuts(rows, v)
        x = np.clip(x, l+.36, r-.36)
        d = .5*(a+b-(b-a)*_extent((2*x-l-r)/(r-l), power))
        return np.column_stack((x, v, d))

    def outer(d, v):
        l, r, a, b = _cuts(rows, v)
        d = np.clip(d, a+.36, b-.36)
        x = .5*(l+r+sign*(r-l)*_extent((2*d-a-b)/(b-a), power))
        return np.column_stack((x-sign*inset, v, d))

    return front, outer


def _puff_marks(rows, side):
    from bodice import body_bounds, front_u as jacket

    left = side == 'L'
    on_front, on_outer = _surfaces(rows, side, _POWER)

    def on_yoke(x, v):
        l, r = body_bounds(v)
        margin = np.interp(v, [292,296.3],[.52,.002])
        x = np.clip(x, l+margin, r-margin)
        d = np.fmin(jacket(x, v), front_u(x, v))
        return np.column_stack((x, v, d))

    # The inside piping turns with the front panel. Its upper section on
    # the right shoulder is deliberately covered by the floral spray.
    seam = [(312.5,205), (314,210), (315,220), (316,231), (317.2,245),
            (316.2,255), (313.3,266), (309.8,276), (307,285), (306.4,291),
            (308.4,295), (308.8,296.5)]
    if not left:
        seam = [(555.35-x, v) for x, v in seam]
    yield _welt('Puff.Seam.'+side, seam,
                [.15,.41,.49,.59,.67,.65,.62,.58,.62,.60,.41,.03],
                'metal', on_yoke)
    edge = ([(308.2,294.6), (310.1,296.6), (312.,298.4), (314.5,299.2),
             (318,297), (323,293.3), (329.3,290.1),
             (333,290.5), (336,292), (337.5,294.6)] if left else
            [(211.5,292.8), (214.8,291.3), (218.6,289.4), (222.7,288.9),
             (227,290.3), (234,295.2), (239.6,299.1), (242.,298.5),
             (245.,297.), (247.,294.65)])
    radius = [.19,.36,.44,.47,.62,.69,.68,.62,.57,.36]
    yield _welt('Puff.Welt.'+side, edge, radius if left else radius[::-1],
                'lace', on_front)
    fold = ([(329.6,289.2), (333.2,287.4), (337,286.4), (340.6,287), (342.4,288.4)]
            if left else [(211.6,286.6), (214.2,285.1), (217.7,285.1),
                          (221.5,286.5), (225.4,288.2)])
    yield _welt('Puff.Curl.'+side, fold, [.06,.41,.49,.39,.05], 'metal', on_front)
    ex, ey = edge[-1 if left else 0]
    yield _welt('Puff.SideTurn.'+side,
                [(front_u(ex,ey),ey), (658.7,293.2), (662,290.5), (667,288.5), (672,289),
                 (678,292), (682,295)], [.17,.32,.48,.58,.52,.41,.06],
                'silver', on_outer)
    crease = [(332.7,234), (335.5,241), (338.3,249), (341.7,257), (345.8,267)]
    if not left:
        crease = [(551.-x,v) for x,v in crease]
    yield _welt('Puff.Dart.'+side, crease, [.05,.34,.54,.43,.06],
                '#514F61', on_front)
    yield _welt('Puff.Fold.'+side,
                [(681.5,224.1),(682.5,235),(685,247),(690,259),(694.4,272)],
                [.05,.38,.53,.46,.06], '#514F61', on_outer)


def _arm_rows(widths, side):
    """Keep the elbow break and use a single v scale up to the wrist."""
    front = np.asarray(widths['front']['arm.'+side], float)[:,:3]
    profile = np.asarray(widths['profile']['narrow_sleeve'], float)
    x = np.vstack(([[290,315.6,335.6],[296,314.1,337.5]] if side == 'L' else
                   [[290,217.5,237.8],[296,215.1,239.2]], front))
    d = np.column_stack([np.interp(x[:,0]-1.5225, profile[:,0], rail)
                         for rail in profile.T[1:]])
    d[:2] = [[656,676.3],[654.3,678.5]]
    rows = np.c_[x, d]
    end = rows[-1]+([1.,1.17,-.31,.74,-.72] if side=='L' else [1.,.18,-1.19,.74,-.72])
    return sample(np.vstack((rows, end)), 2, along=np.r_[x[:,0], end[0]])


# Glove cutting table, in the positive-x drawing. The thumb splits above
# the four scalloped webs. Each rail measures x, v, side depth, breadth
# radius and pad radius. Stops are independent; a projected overlap is not
# an instruction to weld two fingertips together.
_FINGERS = (
    ((367.4,454.5,649.55,2.88,3.03), (368.8,458.8,649.43,2.72,2.90),
     (369.65,463.0,649.40,2.52,2.64), (370.36,467.75,649.09,2.06,2.18),
     (370.95,470.8,649.24,0,0)),
    ((376.58,458.7,656.2,2.32,2.44), (376.95,465.,656.35,2.20,2.36),
     (376.60,471.,656.6,2.12,2.22), (376.25,478.65,656.48,1.78,1.83),
     (376.06,481.4,656.46,0,0)),
    ((379.15,460.,661.3,2.47,2.51), (379.75,467.,661.4,2.30,2.39),
     (379.63,475.5,660.85,2.18,2.30), (379.38,484.2,659.6,1.89,1.84),
     (379.35,487.,659.12,0,0)),
    ((382.13,461.0,666.38,2.34,2.43), (382.64,468.,666.31,2.16,2.30),
     (382.57,476.,665.22,2.06,2.25), (382.75,483.9,663.82,1.76,1.84),
     (382.78,486.45,663.12,0,0)),
    ((383.94,461.0,670.87,2.03,2.11), (384.12,465.2,670.9,1.97,2.10),
     (383.65,471.,670.39,1.85,2.04), (383.18,476.,669.34,1.65,1.78),
     (382.76,478.85,668.6,0,0)),
)


def _palm(widths):
    """One thin oblique palm. Turn the ellipse into paired pad rails."""
    a = np.asarray(widths['front']['hand.L'], float)
    y = np.array([421.4,423,426,430,434,438,442,445,447])
    left, right = (np.interp(y,a[:,0],col) for col in a.T[1:3])
    left[0], right[0] = 356.1, 366.6
    d = np.array([[655.,668.],[654,669],[653.5,669],[652,669.3],
                  [650.0,670.2],[648.8,671.1],[647.4,672.2],
                  [646.65,672.65],[646.5,672.95]])
    tilt = np.deg2rad([0.,0.,9.,21.,31.,37.,41.,44.,46.])
    angle = np.arange(44)*np.pi/22
    for v,l,r,(front,back),phi in zip(y,left,right,d,tilt):
        x = (l+r)*.5+(r-l)*.5*np.sin(angle-phi)
        z = (front+back)*.5-(back-front)*.5*np.cos(angle)
        yield np.column_stack((x, np.full_like(x,v), z))

    # The high, slanted first web is the saddle of the thumb. The centre
    # of every other passage is common to two adjacent finger roots.
    rails = np.array([[364.3,450.45,647.48], [371.55,451.75,653.12],
                      [377.73,456.05,658.66], [380.73,457.55,663.93],
                      [382.82,458.82,668.8], [382.95,457.60,672.47]])
    base = sample(rails, 4)
    t = np.arange(21)
    w = np.deg2rad(np.interp(t, [0,4,8,12,20], [41,39,26,18,8]))
    h = 1.40+1.48*np.abs(np.sin(t*np.pi/4))
    across = np.column_stack((np.cos(w)*h, np.zeros_like(h), -np.sin(w)*h))
    yield np.vstack((base[0]-[.40,0,1.12], base+across, base[-1]+[.20,0,.63],
                     (base-across)[::-1]))


def _finger(track, order):
    turn = [40,28,21,15,9][order]
    curve = np.asarray(track)
    # One local axis per station: the tips converge, but the palm never
    # fans into five straight parallel tubes.
    bend = sample(curve[:-1], 2, along=curve[:-1,1])
    # Ease the narrow U-shaped inset at the root of each finger.
    bend[0,3] *= .85
    bend[1,3] *= .97
    end, pole = curve[-2:]
    for t in (.53,1.08,1.36):
        p = end + np.sin(t)*(pole-end)
        p[3:] = end[3:]*np.cos(t)
        bend = np.vstack((bend,p))
    phi = np.arange(12)*np.pi/6
    for x,v,d,w,h in bend:
        angle = np.deg2rad(turn*(1.-.37*(v-450.)/37.))
        u = np.array([np.sin(angle),0.,np.cos(angle)])
        n = np.array([np.cos(angle),0.,-np.sin(angle)])
        yield [x,v,d] - w*np.cos(phi[:,None])*u + h*np.sin(phi[:,None])*n


def _glove_cage(widths):
    pts, faces, colour = [], [], []

    def add(points):
        start = len(pts)
        pts.extend(points)
        return list(range(start,len(pts)))

    def band(a,b,paint):
        for i in range(len(a)):
            j = (i+1)%len(a)
            faces.append([a[i], a[j], b[j], b[i]])
        colour.extend(paint)

    def close(ids,centre):
        top = add([centre])[0]
        for i in range(len(ids)):
            faces.append([ids[i-1],ids[i],top])
        colour.extend(['dim']*len(ids))

    rows = []
    transitions = []
    for j,row in enumerate(_palm(widths)):
        new = add(row)
        if j == 0:
            close(new[::-1], row.mean(axis=0))
        else:
            panels = ['sable']*5+['dim']*18+['velvet']*15+['dim']*6
            band(rim,new,panels)
        rim = new
        rows.append(rim)
    # rim = radial edge, 21 dorsal, ulnar edge, 21 volar. The shared
    # centre edges of the webs are never capped inside the glove.
    links = [rim[0]]
    for k in (4,8,12,16):
        a,b = pts[rim[k+1]], pts[rim[43-k]]
        links += add([.5*(a+b)+[0,.55,0]])
    links.append(rim[22])

    for i,rail in enumerate(_FINGERS):
        j = 4*i
        ring = [links[i]]+rim[j+1:j+6]+[links[i+1]]+rim[39-j:44-j]
        for k,row in enumerate(_finger(rail, i)):
            new = add(row)
            if not k:
                transitions.extend(new)
            band(ring,new,['sable']*2+['dim']*5+['velvet']*4+['dim'])
            ring = new
        close(ring,rail[-1][:3])

    p = np.asarray(pts)
    # Ease the shared saddles only; leave observed tips and wrist fixed.
    adjacent = [set() for _ in pts]
    for face in faces:
        for a,b in zip(face,face[1:]+face[:1]):
            adjacent[a].add(b)
            adjacent[b].add(a)
    local = sorted(set(rows[-3]+rows[-2]+rim+links+transitions))
    strength = np.interp(local, [rows[-2][0], rows[-2][-1], rim[0], rim[-1], links[-2], transitions[0]],
                         [.58,.58,.54,.54,.09,.20])[:,None]
    for _ in range(3):
        mean = np.asarray([p[sorted(adjacent[j])].mean(axis=0) for j in local])
        p[local] += strength*(mean-p[local])
    # Radial-to-dorsal rings are clockwise in this chart.
    faces = [[face[0],*face[:0:-1]] for face in faces]
    return p,faces,colour


def _pressure(verts, faces):
    # The silver silhouette separates a dark glove from the dark skirt
    # on a turn, while the frontal print stays nearly solid black.
    n = np.zeros_like(verts)
    for arity in (3,4):
        idx = np.array([f for f in faces if len(f)==arity])
        p = verts[idx]
        a,b = np.roll(p,-1,axis=1)-p, np.roll(p,1,axis=1)-p
        normal = np.cross(a,b)
        norm = np.linalg.norm(normal,axis=2)
        np.add.at(n,idx,normal/np.maximum(norm[:,:,None],1.e-10))
    unit = np.linalg.norm(n,axis=1)
    floor = np.interp(verts[:,1], [425.,450.,466.,487.], [.025,.035,.45,.63])
    return floor+(1.-floor)*(np.abs(n[:,2])/np.maximum(unit,1.e-10))**2.35


def _glove(widths, side):
    p,f,c = _glove_cage(widths)
    if side == 'R':
        # Asymmetric hand exits and finger stops recorded on the page.
        p[:,0] = np.interp(p[:,1],[421,426,436,446,455,470,487],
                           [555.4,555.5,555.45,555.32,555.25,555.55,555.42])-p[:,0]
        p[:,1] += np.interp(p[:,1], [423,450,471,487], [0,.22,.38,.25])
        f = [[row[0], *row[:0:-1]] for row in f]
    return Piece('Glove.'+side,p,f,c,pen=.68,tone='metal',pressure=_pressure(p,f))


def _relief(shaft, side):
    on_sleeve, side_fold = _surfaces(shaft, side, _SLEEVE_POWER, inset=.18)
    if side == 'L':
        wrist = [(359.8,422.1),(361.1,421.1),(363,420.4),(365.2,418.9)]
        tuck = [(339.2,324.7),(339.1,326.6),(338.1,327.6),(339.9,329.5)]
    else:
        wrist = [(189.7,421.8),(191.2,422.4),(193.4,423),(195.3,423.2)]
        tuck = [(214,324.7),(214.7,327.1),(214,328.2),(213.2,330.5)]
    yield _welt('Sleeve.Dart.'+side, [(658.,421.7), (660.4,420.6),
                (662.8,420.2), (664.9,420.7)], [.05,.31,.36,.06], 'glint', side_fold)
    yield _welt('Sleeve.Tuck.'+side, tuck, [.04,.34,.42,.06], 'glint', on_sleeve)
    yield _welt('Sleeve.Wrist.'+side, wrist, [.04,.32,.43,.08], '#514F61', on_sleeve)


def pieces(plan, data):
    """Yield the two graded sleeve patterns and their uninterrupted gloves."""
    for side, rows in puff_sections().items():
        s = 1 if side == 'L' else -1
        yield _loft('Puff.'+side, rows, s, cap=True)
        yield from _puff_marks(rows, side)
        shaft = _arm_rows(data['widths'], side)
        yield _loft('Sleeve.'+side, shaft, s)
        yield from _relief(shaft, side)
        yield _glove(data['widths'], side)
