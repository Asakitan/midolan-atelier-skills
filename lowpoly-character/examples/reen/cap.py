"""Reen: notched crown, dark bell and the split silver sidelocks.

All dimensions are on the shared (front u, front v, profile u) chart.
The back half of the bell is a continuation of the two measured supports;
a hidden seam or another knot cannot be inferred from these views.
"""
from functools import lru_cache

import numpy as np

from charbuild.patterns import Piece, sample, skin
from charbuild.surfaces import first_hit


_AXIS = 237.5388


def _rise(x, a, b):
    f = np.clip((x-a)/(b-a), 0., 1.)
    return f*f*(3.-2.*f)


def _crown():
    # Horizontal supports above the forehead. The central notch accepts
    # the base of the bent plume, not a second bun.
    rows = np.array([
        (90.0, 0., 944., 944.), (91.1, 13., 936., 962.),
        (93., 21., 930., 980.), (98., 32., 922., 996.),
        (104., 41., 913., 1006.), (110., 48., 906., 1013.),
        (120., 56.3, 895.5, 1020.), (132., 63., 889., 1028.),
        (145., 68., 883.5, 1034.), (154., 71., 882., 1037.)])
    c = sample(rows, 6, along=rows[:, 0])
    a = 2.*np.pi*np.arange(80)/80.
    front, side = np.cos(a), np.sin(a)
    hem = 116. + 16.*_rise(front, .46, .95)
    h = 90. + (hem-90.)*np.linspace(.04, 1., 22)[:, None]**1.55
    r, fore, aft = (np.interp(h, c[:, 0], t) for t in c.T[1:])
    # The temple underneath takes over at the rim. Let the crown enter
    # that volume instead of leaving a protruding horizontal shelf.
    r -= 2.3*_rise(h, 103.,116.)*(1.-_rise(front,.2,.65))
    x = _AXIS + r*side
    d = .5*((1.+front)*fore+(1.-front)*aft)
    notch = np.maximum(0., 1.-np.abs(x-_AXIS)/12.)
    v = h + 7.65*notch*(1.-_rise(h, 91., 102.))
    v += (91.1-v.min())*(1.-_rise(h, 91., 98.))
    outer = np.stack((x, v, d), axis=-1)
    inner = np.stack((_AXIS+.94*(x-_AXIS), v+3.-3.8*_rise(v, 101., 148.),
                      944.+.94*(d-944.)), axis=-1)
    p, f = skin(np.concatenate((inner, outer[::-1])))
    p[-1] = [_AXIS, 97.8, 944.]
    p[-2] = [_AXIS, 100.8, 944.]
    return Piece('Cap.Crown', p, f, 'hair', .55, 'hair', joint='Head')


@lru_cache(maxsize=1)
def _chart():
    q = _crown()
    tri = [(f[0], f[j], f[j+1]) for f in q.faces for j in range(1,len(f)-1)]
    return q.points, np.asarray(tri)


def front_u(x, v):
    """First crown support in profile units. Excludes fringe and sidelocks."""
    x, v = np.broadcast_arrays(x, v)
    start = np.column_stack((x.ravel(), v.ravel(), np.zeros(x.size)))
    d, i, _ = first_hit(start, np.broadcast_to([0., 0., 1.], start.shape), *_chart())
    return np.where(i>=0, d, np.nan).reshape(x.shape)


# Height; inner cheek, nearer and farther silver edges, outside of the
# bell (each a half-width and profile-u pair); last, rear support.
_BELL = (
    (107, 23,921, 34,944, 35,946, 39,959,1003),
    (114, 26,908, 42,947, 43,949, 49,965,1014),
    (119, 29,901, 47.5,948, 47.9,949, 55,966,1020),
    (126, 36,898, 52.3,950, 53.6,956, 59,969,1025),
    (138, 42,898, 58.1,952, 60.6,963, 65,976,1031),
    (150, 45,903, 61.8,951, 65.5,968, 71,981,1036),
    (165, 46,909, 64,949, 69,971, 77,986,1041),
    (180, 46,916, 64.5,945, 73,974, 84,991,1046),
    (192, 45,921, 63,944, 76,979, 92,996,1050),
    (202, 41,923, 59.5,943, 79,986, 99,1001,1052),
    (206, 39,924, 58,941, 80,988, 102,1003,1052),
    (214, 36,925, 54,936, 82,992, 102.9,1006,1051),
    (219, 34,927, 50,932, 84.5,995, 100.5,1007,1048),
    (224, 31,930, 46.5,929, 87,998, 97,1007,1044),
    (230, 26,934, 42,925, 87,999, 93,1004,1037),
    (238, 21,940, 35,921, 81,994, 87,998,1025),
    (244, 16,946, 29,917, 78,988.5, 83.7,994.5,1013),
    (248, 14,951, 25,914, 68,982.5, 73,987.5,1005),
    (250, 13,956, 21,913, 54,977, 60,981,999))


def _margins(v):
    # Two sides of the dark notch. A very narrow bridge at its start
    # gives one continuous fork, without coplanar silver overlays.
    keys = np.array([
        (202, 73.1,972.0, 73.4,972.5),
        (206, 72.8,968., 75.,977.),
        (214, 69.,964., 79.,984.),
        (219, 66.5,960., 82.,990.),
        (224, 63.,956., 86.7,997.6),
        (230, 58.,950., 72.,974.),
        (238, 49.,939., 56.,948.),
        (244, 40.,930., 54.,955.),
        (248, 32.,923., 51.,963.),
        (250, 21.45,913.6, 43.,969.)])
    chart = sample(keys, 6, along=keys[:, 0])
    return [np.interp(v, chart[:, 0], q) for q in chart.T[1:]]


def _panel(sign):
    rows = np.asarray(_BELL, float)
    levels = sample(rows, 3, along=rows[:, 0])
    v, a, da, b, db, c, dc, e, de, rear = levels.T
    m, dm, n, dn = _margins(v)
    blend = _rise(v, 182., 202.)
    def enter(left, right, end, fraction):
        return (left+fraction*(right-left))*(1.-blend) + blend*end
    m, n = enter(b,c,m,.59), enter(b,c,n,.78)
    dm, dn = enter(db,dc,dm,.59), enter(db,dc,dn,.78)
    if sign < 0:
        # The part on the patch side flares a little earlier, then
        # turns farther inward at the collar.
        asym = np.interp(v, [107,123,165,204,225,247,250],
                        [0.,1.3,1.5,.4,2.1,1.,-2.])
        b, c, m, n = (t+asym for t in (b,c,m,n))
        e = e + 1.8*_rise(v, 125., 165.)

    # A dark arc connects the inner cheek and the nearer silver edge.
    # The inner and outer prongs are adjacent faces in the same mesh.
    arc = 1.-_rise(v, 150., 175.)
    dx = .54+.23*arc
    dz = .36-.066*arc
    # Bow the silver plane outwards. Its thin lip remains visible even
    # where a straight chord would turn edge-on in the oblique view.
    bow = .25*_rise(v,145.,190.)*(1.-_rise(v,212.,245.))
    bx = np.stack((a, a+dx*(b-a), b, b+(.5+bow)*(m-b), m, n, c, e), -1)
    bz = np.stack((da, da+dz*(db-da), db, db+(.5-bow)*(dm-db), dm, dn, dc, de), -1)
    # Sweep past the widest point and settle into the upper nape.
    ang = np.linspace(0., .5*np.pi, 13)[1:]
    # The silver rim belongs to the same surface as the dark shell.
    # Stretch the eighth sector only where the rear turn catches light.
    arc = np.broadcast_to(np.sin(ang), (len(v),len(ang))).copy()
    crest = np.interp(v, [171.,185.,203.,215.,226.],[.902,.87,.853,.869,.91])
    width = .003+.019*_rise(v,171.,191.)*(1.-_rise(v,215.,226.))
    arc[:,7], arc[:,8] = crest-width, crest+width
    back_x = e[:,None]*np.sqrt(1.-arc*arc)
    back_z = de[:,None] + (rear-de)[:,None]*arc
    x = np.concatenate((bx, back_x), axis=1)
    z = np.concatenate((bz, back_z), axis=1)
    height = np.broadcast_to(v[:,None], x.shape).copy()
    height += (5. if sign<0 else 4.)*_rise(v, 235., 250.)[:,None]*np.exp(-((x-20.)/18.)**2-((z-914.)/19.)**2)
    # Lift only the centre of the rear return to reveal the nape.
    height -= 9.*(1.-_rise(x,6.,31.))*_rise(z,948.,981.)*_rise(height,215.,250.)
    outer = np.stack((_AXIS+sign*x, height, z), axis=-1)
    shift = np.interp(np.arange(x.shape[1]), [0, 2, 6, 7, x.shape[1]-1],
                      [.985, .99, .958, .93, .93])
    shift = .93 + (shift-.93)*_rise(v, 166., 217.)[:,None]
    inset = np.column_stack((np.full((len(v),8), 5.4), 5.4-11.*arc))
    # The loose point becomes a thin blade beneath the jaw.
    thin = 1.-.80*_rise(v, 226.,238.)[:,None]
    shift[:,2:5] = 1.-(1.-shift[:,2:5])*thin
    inset[:,2:5] *= thin
    # The lower side turns onto the back over very little depth.
    # Thin the lining locally before the turn so either diagonal of
    # the closing quads clears the opposite wall.
    inset[:,5:] *= 1.-.52*_rise(v,236.,250.)[:,None]*_rise(x[:,5:],36.,52.)
    inner = np.stack((_AXIS+sign*x*shift, height, z+inset), axis=-1)
    return outer, inner, v


def _bell():
    left, lining_l, v = _panel(-1)
    right, lining_r, _ = _panel(1)
    outer = np.concatenate((left[:,:-1], right[:,::-1]), axis=1)
    inner = np.concatenate((lining_l[:,:-1], lining_r[:,::-1]), axis=1)
    rings = np.concatenate((outer, inner[:,::-1]), axis=1)
    p, f = skin(rings, ends=False)
    cols = outer.shape[1]
    # Bridge the ends locally. A radial fan would put triangles across
    # the entire underside of this open, horseshoe-shaped haircut.
    start = f[0][0]==0
    tint = []
    for top in v[:-1]:
        back = ['hair']*7 + (['#05040E'] if top>=121. else ['hair'])*12
        if top>=119.:
            back[2] = back[3] = 'streak'
            if top<202.:
                back[4] = 'streak'
            if top<224.:
                back[5] = 'streak'
        if 172.<=top<226.:
            back[15] = 'streak'
        tint += back + back[::-1] + ['hair']*(cols+1)
    # At the jaw, separate the two hanging tips from the rear hem. End
    # only the bridges early so the negative spaces are real on the side.
    span = 2*cols
    split = int(np.searchsorted(v,238.))
    low = len(v)-1
    stop = {k for j in (0,1,4) for k in (j,cols-2-j)}
    trim = stop | {span-2-j for j in stop} | {cols-1,span-1}
    kept = [i for i in range(len(f)) if i < split*span or i%span not in trim]
    f = [f[i] for i in kept]
    tint = [tint[i] for i in kept]

    def bridge(indices, forward):
        f.append(indices if forward==start else indices[::-1])
        tint.append('hair')

    for j in range(cols-1):
        patch = [j, span-1-j, span-2-j, j+1]
        bridge(patch, True)
        edge = (split if j in stop else low)*span
        bridge([i+edge for i in patch], False)
    for row in range(split, low):
        for j in (2,4,5):
            for k in (j,cols-1-j):
                a = row*span+k
                b = row*span+span-1-k
                bridge([a,a+span,b+span,b], (j!=4)==(j==k))
    pressure = np.repeat(_rise(v,110.,145.),span)
    used, indices = np.unique(np.asarray(f),return_inverse=True)
    return Piece('Cap.Bell', p[used], indices.reshape(-1,4).tolist(), tint,
                 .55, 'hair', pressure[used], 'Head')


def _cheek(sign, key):
    # The pointed sideburn runs around the eye corner and hooks forward
    # at the cheek. The backdrop is the dark bell, not the face.
    rows = np.array([
        (130, 41,904, 51,928, 5),
        (146, 46,905, 60,943, 9),
        (163, 48,910, 63,948, 11),
        (177, 47,916, 62,948, 11),
        (190, 44.4,921, 58,943, 10),
        (198, 42,922, 54,939, 9),
        (206, 37,918, 47,932, 6),
        (210, 34,915, 42,924, 4),
        (212, 31.5,913.8, 31.5,913.8, 0)])
    y, a, da, b, db, thick = sample(rows, 3, along=rows[:,0])[:-1].T
    t = np.arange(10)
    u = np.abs(t-5)/5.
    k = 2.*u*(1.-u)*np.where(t<5,1.,-1.)
    w = np.hypot(b-a,db-da)
    x = a[:,None] + np.outer(b-a,u) + np.outer((db-da)*thick/w,k)
    d = da[:,None] + np.outer(db-da,u) - np.outer((b-a)*thick/w,k)
    p, f = skin(np.stack((_AXIS+sign*x,np.broadcast_to(y[:,None],x.shape),d),-1))
    p[-1] = (_AXIS+sign*31.5,212.,913.8)
    pressure = np.r_[np.repeat(_rise(y,144.,183.),10),0.,.69]
    return Piece('SideLock.Cheek.'+key,p,f,'hair',.44,'hair_ink',pressure,'Head')


def pieces(plan, data):
    yield _crown()
    yield _bell()
    yield _cheek(-1, 'R')
    yield _cheek(1, 'L')
