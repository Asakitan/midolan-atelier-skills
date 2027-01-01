"""Gentian's head ornaments, drawn in the shared front/profile chart.

The right-hand feather and chains have one observed elevation only.
Depth is a construction choice; no view-dependent transforms are used.
"""
import numpy as np

from charbuild.patterns import Piece, lathe, sample, skin, tube
from coif import front_u


def _cubic(control, steps=20):
    """Consecutive cubic spans sharing their end points."""
    p = np.asarray(control, float)
    a = np.arange(steps)[:, None]/steps
    b = 1.-a
    curves = []
    for j in range(0, len(p)-1, 3):
        x, y, z, w = p[j:j+4]
        curves.append(b**3*x + 3*a*b*b*y + 3*b*a*a*z + a**3*w)
    return np.vstack([*curves, p[-1]])


def _rails(contour):
    """The four lifted barbs and a short spur share one skin at each cleft.

    Each branch runs on the same abscissae. At the end of a notch its
    edge becomes a crease shared by the two lobes, not two floating cards.
    """
    key = np.array(contour)
    start = [197.30, 173.12, 156.10, 174.72, 220.47]
    join = [227., 197., 200., 223.]
    x = np.array(sorted({*start, *join, 166., 178., 199., 206., 217., 224., 267.,
                         270., 273., 274.5, 275.3, 275.75,
                         *np.arange(158., 266., 2.)}))

    def read(p):
        return np.interp(x, p[:, 0], p[:, 1])

    def edge(a, b, reverse=False):
        p = _cubic(key[3*a:3*b+1])
        return read(p[::-1] if reverse else p)

    def crease(nodes):
        p = np.asarray(nodes)
        return read(sample(p, 8, along=p[:, 0]))

    top = edge(11, 14, True)
    low = edge(8, 11)
    folds = [
        crease([(227,63), (235,61.5), (245,57.3), (259,53.), (267,50.5)]),
        crease([(197,77), (205,76.6), (223,72.), (242,64.), (256,59.), (267,54.)]),
        crease([(200,97), (215,92.), (230,84.7), (243,74.7), (252,65.), (267,58.8)]),
        crease([(223,101), (236,94.3), (246,86.), (257,74.2), (267,63.1)])]
    # The underside flick on span 7 turns back on itself. Keep its
    # tip and cleft as separate stations, rather than sorting that arc.
    before = [edge(14, 16), edge(0, 1), edge(2, 4), edge(5, 7)]
    under = [edge(16, 18, True), edge(1, 2, True), edge(4, 5, True),
             crease([(220,105), (221.9,103.25), (223,101)])]
    bands = []
    for seam, end, above, below in zip(folds, join, before, under):
        k = np.searchsorted(x, 267.)
        r = (seam[k]-top[k])/(low[k]-top[k])
        seam[x>267.] = (top+r*(low-top))[x>267.]
        bands.append((top, np.where(x<end, above, seam)))
        top = np.where(x<end, below, seam)
    bands.append((top, low))
    for x0, (a,b) in zip(start, bands):
        keep = x>=x0
        yield x[keep], a[keep], b[keep]


def _grid(ids):
    """Quads on a rectangular cut, decreasing depth toward the viewer."""
    return np.stack((ids[:-1,:-1], ids[:-1,1:], ids[1:,1:], ids[1:,:-1]), -1).reshape(-1, 4)


def _shell(front, back, patches, tint, reverse, edge):
    """Pair the two triangulations exactly. Close only exposed boundaries."""
    n = len(front)
    triangles, paint, boundary = [], [], {}
    for face, colour in zip(patches, tint):
        a, b, c, d = face
        triangles += [[a,b,c], [a,c,d], [c+n,b+n,a+n], [d+n,c+n,a+n]]
        paint += [colour, colour, reverse, reverse]
        for i,j in ((a,b), (b,c), (c,d), (d,a)):
            if (j,i) in boundary:
                del boundary[j,i]
            else:
                boundary[i,j] = None
    for i,j in boundary:
        triangles.append([j, i, i+n, j+n])
        paint.append(edge)
    return np.vstack((front,back)), triangles, paint


def _bend(x, v):
    # Arch over the crown, then sweep outward and aft. All split edges
    # share the same function of absolute chart position.
    supports = np.array([(42.,690.), (47.,685.), (51.,678.), (55.,664.),
                         (59.,648.), (63.,641.6), (67.,637.), (73.,630.),
                         (80.,624.), (86.,621.), (96.,619.), (107.,618.)])
    spread = np.array([(155.,.97),(174.,.79),(198.,.55),(223.,.29),
                       (246.,.064),(257.,.016),(267.,0.)])
    fore = np.interp(v,*sample(supports, 6, along=supports[:,0]).T)
    roll = np.interp(x,*sample(spread, 6, along=spread[:,0]).T)
    return fore + (696.5-fore)*roll


def _fan(contour):
    # Folded surface, not a stack of duplicated black planes. Internal
    # reflected-light strokes stop before reaching the rounded attachment.
    t = np.array([0., .065, .32, .66, .93, 1.])
    facets, colours, keys = [], [], {}
    for k, (x, a, b) in enumerate(_rails(contour)):
        # The line tapers past the end of the broad dark run.
        # The tip readings are stronger than the tiny groove between them.
        dx, dv = [(1.,.65), (.67,1.), (.77,.8), (.75,.35), (.14,0.)][k]
        fade = np.maximum(0.,1.-(x-x[0])/(2.4 if k==4 else 6.))**2
        x, a, b = x-dx*fade, a-dv*fade, b-dv*fade
        width = b-a
        s = np.tile(t, (len(x),1))
        if k < 3:
            lo,hi = [(217.,241.), (181.,208.), (194.,251.)][k]
            shape = np.clip((x-lo)/(hi-lo),0.,1.)
            s[:,-2] = 1.-np.where(width<2., .057, .008+.058*np.sin(np.pi*shape))
        y = a[:,None]+width[:,None]*s
        bow = .14*np.minimum(width,16.)[:,None]*np.sin(s*np.pi)
        indices = np.empty(y.shape, int)
        for j,i in np.ndindex(y.shape):
            uv = (x[j],round(y[j,i],6))
            if uv not in keys:
                keys[uv] = (len(keys),bow[j,i],fade[j])
            indices[j,i] = keys[uv][0]
        facets.extend(_grid(indices).tolist())
        shade = np.full((len(x)-1,len(t)-1), 'velvet', dtype='<U10')
        shade[:,1] = 'dim'
        shade[:,3:] = 'dim'
        if k in (0,1,2):
            shine = (shape[:-1]+shape[1:])*.5
            shade[(shine>0.) & (shine<1.),-1] = 'fold'
            shade[(shine>.21) & (shine<.70),-1] = 'glint'
        colours.extend(shade.ravel().tolist())
    u,v = np.array(list(keys)).T
    crown, tip = np.array(list(keys.values())).T[1:]
    z = _bend(u,v)
    depth = (.69 + .52*np.exp(-((u-234.)/38.)**2))*(1.-.78*tip)
    outer = np.column_stack((u,v,z-depth-crown))
    lining = np.column_stack((u,v,z+depth+.4*crown))
    return Piece('Plume.Fan.R', *_shell(outer, lining, facets, colours, 'dim', 'velvet'),
                 pen=.36, tone='velvet', joint='Head')


def _tiles(corners):
    # Fit each thin badge directly to the visible, overlapping forelocks.
    # The centre rises above the bevel. The backs seat inside the locks.
    t = np.array([0., .10, .36, .64, .90, 1.])
    a, b = np.meshgrid(t, t, indexing='ij')
    a, b = a[...,None], b[...,None]
    grid = _grid(np.arange(t.size**2).reshape(t.size,t.size))
    row, col = np.indices((len(t)-1,len(t)-1))
    paint = np.where((row==0) | (col==0), 'fold', 'sable')
    paint[(row==4) | (col==4)] = 'dim'
    for j, (north, east, south, west) in enumerate(np.asarray(corners, float)):
        xy = ((1.-a)*((1.-b)*north+b*west) + a*((1.-b)*east+b*south)).reshape(-1,2)
        d = front_u(*xy.T)
        if not np.isfinite(d).all():
            raise ValueError('Tile leaves the crown surface')
        bevel = np.minimum.outer(np.minimum(1.-t,t), np.minimum(1.-t,t))
        rise = (.75+np.minimum(2.7*bevel.ravel(),.35))*np.clip((288.-xy[:,0])/24.,.34,1.)
        front = np.column_stack((xy,d-rise))
        back = np.column_stack((xy,d+.5))
        # Allow for the seam passing *between* stations as well. A
        # flat bridge over two raised locks can otherwise cut through.
        centre = front[grid].mean(1)
        correction = np.maximum(0., centre[:,2]+.46-front_u(*centre[:,:2].T))
        raise_by = np.zeros(len(front))
        np.maximum.at(raise_by, grid, correction[:,None])
        front[:,2] -= raise_by
        part = _shell(front, back, grid.tolist(), paint.ravel().tolist(), 'sable', 'dim')
        yield Piece('Tile.'+str(j+1), *part, pen=.22, tone='velvet', joint='Head')


def _strand(name, controls, pitch, normal, swell):
    """A continuous scalloped pearl wire with a silver break at each link.

    Sample by spatial arc length. A localised bead can widen the line
    without opening a gap between two nearly tangent ellipsoids.
    """
    rail = _cubic(controls)
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(rail,axis=0),axis=1))]
    count = round(along[-1]/pitch)
    phase = np.array([0., .12, .45, .75])
    s = np.r_[(np.arange(count)[:,None]+phase).ravel(),count]/count
    p = np.column_stack([np.interp(s*along[-1],along,column) for column in rail.T])
    taper = np.interp(s,[0.,.15,.34,.63,.9,1.],[.54,.64,1.,1.,.82,.48])
    extra = np.exp(-np.sum((p[:,:2]-swell[:2])**2, axis=1)/8.)
    r = taper*(normal+swell[2]*extra)*(.90-.153*np.cos(2*np.pi*count*s))
    sides = 8
    points, faces = tube(p, r, sides=sides, steps=1)
    # A broad light facet and a quiet grey return. The short silver
    # divider follows the actual surface, not a stack of outline rings.
    main = np.array(faces[:-2*sides])
    facing = points[main].mean(1)[:,2] - np.repeat((p[1:,2]+p[:-1,2])*.5,sides)
    tint = np.where(facing>0., 'silver', 'pearl')
    tint[(np.arange(len(tint))//sides)%4==0] = 'silver'
    paint = tint.tolist()+['silver']*(2*sides)
    return Piece('Chain.'+name+'.R', points, faces, paint, pen=.61, tone='metal', joint='Head')


def _chains():
    # The lower stops are buried in the turned ear lock. Bring the smaller
    # loop forward before it meets the common attachment so it remains legible.
    yield _strand('Outer', [
        (206.,103.,_bend(206.,103.)+.90),
        (194.,116.,668.), (183.5,133.6,662.), (181.9,151.,664.),
        (183.1,164.3,666.), (190.4,181.,667.), (205.,183.7,670.),
        (217.6,185.1,670.), (224.2,172.7,677.), (231.,164.5,679.),
        (232.4,162.5,680.), (231.5,157.4,679.), (230.,154.,678.)],
        6.4, 2.18, (182.1,150.5,.4))
    yield _strand('Inner', [
        (219.,99.,_bend(219.,99.)+.68),
        (216.1,109.,652.), (205.,126.,648.), (202.8,136.,651.),
        (201.1,142.,649.), (200.6,146.,651.), (200.8,149.,652.),
        (201.7,158.6,655.), (207.6,171.1,660.), (219.,170.,663.),
        (223.,168.,665.), (227.,168.,669.), (228.,163.4,672.),
        (228.3,161.1,673.), (227.8,155.8,675.), (227.4,153.5,677.)],
        5.5, 1.51, (200.8,149.,1.02))


def _socket():
    # A short pin under the rounded butt. One end lies inside the fan,
    # the other passes through the outer crown surface.
    base = float(front_u(264.5,63.))
    pts = [(264.5,63.,_bend(264.5,63.)), (264.5,63.,base+1.2)]
    return Piece('Plume.Pin.R', *tube(pts,1.58,sides=12,steps=1),
                 'dim', pen=.18, tone='velvet', joint='Head')


def _ribbon(name, rows, lip):
    """Two edge stations can turn or finish at different heights.

    Rows are left u, v, profile u, then the opposite edge, front bow,
    camber of the free hem, and thickness. The reverse folds home.
    """
    a = sample(rows, 3)
    left, right = a[:,:3], a[:,3:6]
    cross = right-left
    # Matching sides of the hem are connected pointwise. A single
    # centre fan would fold back across the concave return at the end.
    u = np.array([0., .08, .25, .45, .63, .81, .94, 1.])
    s = 4.*u*(1.-u)
    mid = left[:,None,:]+u[None,:,None]*cross[:,None,:]
    mid[:,:,1] += np.outer(a[:,7],s)
    mid[:,:,2] -= np.outer(a[:,6],s)
    if name == 'Long.L':
        # Put the fullness high on the back of the asymmetric hem.
        load = np.clip((left[:,1]-126.)/17.,0.,1.)
        mid[:,:,2] += np.outer(load*cross[:,2], (1.-u)-(1.-u)**3)
    thickness = np.outer(.5*a[:,8], .5+.5*np.sqrt(s))
    outside = mid.copy()
    outside[:,:,2] -= thickness
    mid[:,:,2] += thickness
    facets = _grid(np.arange(len(u)*len(a)).reshape(-1,len(u)))
    if cross[0,0] > 0:
        facets = facets[:,::-1]
    band = ['dim','sable','sable','sable','sable','dim',lip]
    part = _shell(outside.reshape(-1,3), mid.reshape(-1,3), facets.tolist(),
                  band*(len(a)-1), 'dim', 'dim')
    return Piece('Ribbon.'+name, *part, pen=.42, tone='velvet', joint='Head')


def _ties():
    for name, x in [('L',315.5),('R',238.5)]:
        rows = [(69.1,x-1.,x+2.,697.,701.), (72.,x-5.,x+6.,694.,702.),
                (77.,x-7.,x+7.,693.,704.), (80.5,x-6.,x+6.,693.,704.),
                (82.,x-4.,x+4.,696.,702.)]
        yield Piece('Ribbon.Binding.'+name, *lathe(rows,sides=12,steps=2),
                    'dim',pen=.28,tone='velvet',joint='Head')
    # The longer leaf falls over the bundle. The shorter one peels
    # anteriorly, so the two overlap in front and separate in profile.
    yield _ribbon('Long.L', [
        (315.8,71.,700., 323.5,70.8,701., .20, -.35, 1.55),
        (317.,76.,696., 328.,76.,697.5, .47, -.30, 1.8),
        (322.,84.,698., 333.,84.,705., .86, -.15, 1.9),
        (329.,100.,698., 342.,100.,708.3, 1.50, .1, 2.1),
        (333.,116.,697., 350.,116.,711.8, 2.4, .3, 2.25),
        (334.9,127.,698., 355.7,127.,713.7, 2.35, .65, 2.4),
        (335.5,133.,698., 357.,131.8,714., 2.1, .20, 2.4),
        (337.2,139.,698.7, 356.9,133.,714.2, 1.1, .38, 2.0),
        (340.,143.6,700., 356.6,133.7,714.6, .9, .12, 1.55)], 'fold')
    yield _ribbon('Short.L', [
        (315.8,71.5,697., 322.,69.8,699., .15,-.48, 1.65),
        (316.9,76.,692., 327.,75.,696., .3,-.36, 1.95),
        (321.9,84.,688., 331.,85.,701.8, .82,.0, 2.3),
        (326.,92.,686., 335.,92.4,702., 1.21,.0, 2.35),
        (329.,100.,684., 339.1,100.,702.4, 1.43,.0, 2.5),
        (332.,108.,682.5, 343.4,108.,702.6, 1.68,.1, 2.5),
        (333.,116.,682., 347.1,116.,702.7, 1.85,.4, 2.55),
        (333.8,121.,682.5, 347.5,119.,702.6, 1.64,3.2, 1.95)], 'glint')
    # The other fastening returns behind the four-barbed feather. Its
    # worked end tucks into the tail rather than inventing a second drop.
    yield _ribbon('Return.R', [
        (235.,73.,700., 240.,73.8,696., .1, .1, 1.35),
        (222.,78.,706., 236.5,79.,693., .46, .32, 2.1),
        (215.,83.,711., 230.3,85.,698., .62, .45, 2.3),
        (208.,90.,721., 223.,93.5,702., .8, .7, 1.95),
        (204.,94.,722., 219.,97.,705., .41, 1.2, 1.45)], 'fold')


def pieces(plan, data):
    """Yield solid head ornaments without reusing pixels or changing cameras."""
    motif = data['paper']['motif']
    yield _fan(motif['plume'])
    yield _socket()
    yield from _tiles(motif['gems'])
    yield from _chains()
    yield from _ties()
