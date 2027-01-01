"""Reen: neckline, continuous underdress and striped sailor yoke.

The three columns used here are front x, height v (down), lateral s (back).
The lampblack silhouette of the white wrap is not the width of the torso.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin


_AXIS = 237.54
# v, centre, half width, anterior s, s at the sides, rear s, dart power.
# Forward stations follow the profile. Infer the hidden back and underarm
# with enough room to set the sleeves into the shoulder instead of touching
# them at a point. Below 300 the front plane is progressively flattened,
# so its intersection with the coat matches the two visible opening edges.
_DRAFT = np.array([
    [255, 237.54, 14.0, 940.5, 945., 956., .98],
    [259, 237.54, 24.0, 934.6, 945., 957., .98],
    [263, 237.54, 34.0, 929.7, 945., 958., .97],
    [266, 237.54, 40.5, 926.4, 945., 960., .96],
    [270, 237.54, 44.0, 922.3, 945., 962., .97],
    [276, 237.54, 45.0, 917.9, 945., 963., 1.00],
    [285, 237.54, 44.5, 912.3, 944., 965., 1.13],
    [295, 237.54, 43.5, 906.8, 942., 966., 1.24],
    [305, 237.54, 43.0, 902.5, 940., 967., 1.22],
    [315, 237.54, 43.0, 899.0, 939., 967.5, 1.24],
    [325, 237.54, 43.0, 896.0, 938., 968., 1.58],
    [340, 237.55, 43.0, 892.5, 937., 970., 1.89],
    [356, 237.60, 44.0, 889.6, 936., 971., 2.14],
    [368, 237.80, 46.0, 887.3, 935., 972., 2.12],
    [376, 237.87, 46.8, 885.9, 934., 972.8, 2.17],
    [378, 237.87, 47.0, 885.6, 934., 973., 2.17],
    [382, 237.87, 43.0, 889.4, 934., 970., 2.17],
])
_SECTIONS = sample(_DRAFT, 2, along=_DRAFT[:, 0])


def _row(v, *columns):
    return tuple(np.interp(v, _SECTIONS[:, 0], _SECTIONS[:, k]) for k in columns)


def body_bounds(v):
    """Left and right extent of the inner dress only, in front chart units."""
    centre, radius = _row(v, 1, 2)
    return centre - radius, centre + radius


def _arc(x, v):
    centre, radius = _row(v, 1, 2)
    return np.sqrt(np.maximum(0., 1.-((x-centre)/radius)**2))


def front_u(x, v):
    """Anterior s of the dark bodice (clamp at the sides)."""
    a, side, power = _row(v, 3, 4, 6)
    return a + (side-a)*(1.-_arc(x, v))**power


def back_u(x, v):
    """Posterior s of the dark bodice, without the pale wrap."""
    side, back = _row(v, 4, 5)
    return side + (back-side)*_arc(x, v)


def _dress():
    n = 56
    t = np.arange(n)*(2.*np.pi/n)
    v, cx, w = _SECTIONS[:, :3].T[:, :, None]
    x = cx + w*np.sin(t)
    s = np.where(np.cos(t) >= 0., front_u(x, v), back_u(x, v))
    p, f = skin(np.stack(np.broadcast_arrays(x, v, s), -1))
    # The waist is one length of cloth. Ease the pen into the skirt join;
    # a strong outline there would draw an unrelated belt across the dress.
    strength = np.clip((375.-p[:, 1])/9., 0., 1.)
    return Piece('Jacket.Underdress', p, f, 'dress', pen=.54, pressure=strength)


def _neck():
    # Preserve the light throat below the small arcing shadow of the chin.
    # The widened clavicle disappears under the lapels, past the V's point.
    shape = np.array([
        [220., 11.1, 926.7, 953.2], [234., 11.1, 928.3, 953.6],
        [245., 11.3, 929.3, 953.5], [250., 11.9, 929.8, 953.6],
        [256., 12.6, 930.2, 954.], [260., 13.6, 929.55, 954.1],
        [263., 14.1, 927.25, 954.1], [268., 15.6, 923.15, 953.9],
        [273., 16.2, 919.4, 953.4], [277., 17.2, 923., 952.6],
    ])
    n = 32
    t = np.arange(n)*(2.*np.pi/n)
    c = np.cos(t)
    arc = 237.8+3.3*c+.9*c*c
    v = np.stack(np.broadcast_arrays(220., 234., arc, arc+3.5, arc+6.3,
                                     250., 256., 260., 263., 268., 273., 277.))
    w, a, b = (np.interp(v, shape[:, 0], col) for col in shape[:, 1:].T)
    x = _AXIS + w*np.sin(t)
    s = .5*(a+b-(b-a)*c)
    p, f = skin(np.stack([x, v, s], -1))
    shade = ['#daccdf', 'neck_shadow', '#e3d7e7', '#e7dfeb'] + ['skin']*7
    colour = np.repeat(shade, n).tolist() + ['skin']*(2*n)
    return Piece('Neck.Bridge', p, f, colour, pen=.47, tone='skin_ink')


# The inside and outside corners of each lapel use real mitres. All three
# light ridges and the two fine dark divisions are strips of this very mesh;
# no raised wires, projected decals or second copy of the embroidery.
_THROAT, _POINT, _SHOULDER, _ROOT = np.array([
    [.04, 272.9], [26.3, 331.8], [50.15, 270.1], [17.9, 249.55],
])
_BANDS = [0., 1.05, 2.48, 3.73, 4.39, 5.61, 6.30, 7.45, 8.]
_THREAD = ['jet', 'shale', '#f7f1ed', 'night', '#fbf7fb',
           'night', '#f4ede6', 'night']
# Front and far edge s of the lapel at a constant height. Source drawings
# disagree in the height of the tip (331.7 vs 343.4); keep the frontal and
# three-quarter station. Rest the tip itself a little clear of the dress.
_PROFILE = np.array([
    [249.55, 954.2, 954.2], [252., 948.0, 951.7],
    [256., 938.8, 946.5], [260., 931.7, 941.4],
    [263., 928.2, 939.2], [266.9, 924., 935.6],
    [270., 921.15, 932.1], [273., 918.8, 929.5],
    [280., 914.1, 923.9], [285., 910.8, 920.6],
    [295., 905.4, 915.6], [305., 900.1, 911.8],
    [315., 895.8, 905.8], [325., 891.6, 897.4],
    [331.8, 888.5, 888.5],
])
_ROLL = sample(_PROFILE, 6, along=_PROFILE[:, 0])


def _lapel(xy):
    x, v = xy.T
    inner = np.interp(v, [_ROOT[1], _THROAT[1], _POINT[1]],
                      [_ROOT[0], _THROAT[0], _POINT[0]])
    outer = np.interp(v, [_ROOT[1], _SHOULDER[1], _POINT[1]],
                      [_ROOT[0], _SHOULDER[0], _POINT[0]])
    t = np.clip((x-inner)/np.maximum(outer-inner, .001), 0., 1.)
    a, b = (np.interp(v, _ROLL[:, 0], k) for k in _ROLL[:, 1:].T)
    # The plies face forwards on the chest and turn more sharply at the
    # outer edge. The inboard stripe is then naturally narrow from the side.
    s = a + (b-a)*t**(1.85+.63*np.clip((v-280.)/17., 0., 1.))
    return np.c_[x, v, s]


def _course(k, r):
    """One continuous course from the centre V over a shoulder to mid-back.

    k is projected offset in chart units. After the narrow woven borders,
    r contracts the rest of the pattern inwards towards the neck opening.
    """
    def inward(ab):
        return ab[::-1]*[1., -1.]/np.linalg.norm(ab)

    left, right = inward(_POINT-_THROAT), inward(_SHOULDER-_POINT)
    a, b = _ROOT-_THROAT, _ROOT-_SHOULDER
    inner = _THROAT + a*(k/(a@left))
    tip = _POINT + np.linalg.solve([left, right], [k, k])
    outer = _SHOULDER + b*(k/(b@right))
    inside = np.vstack([inner, .986*inner+.014*tip, np.linspace(inner, tip, 13)[1:]])
    xy = np.vstack([inside, np.linspace(tip, outer, 15)[1:]])
    # The long ray to the point is nearly four times the shoulder run.
    # Sample it more densely at the apex to keep the darts well shaped.
    reach = np.clip(((xy[:, 1]-_ROOT[1])/(tip[1]-_ROOT[1])-.26)/.74, 0., 1.)
    factor = (1.-r)**(1.+.52*reach[:, None])
    front = _lapel(_ROOT+(xy-_ROOT)*factor)
    if k == 0.:
        # Turn the woven lip a fraction towards the front. Its black edge
        # remains legible even when the rest of this stripe is edge-on.
        lip = front[:len(inside)]
        lip[:, 2] -= .50*np.clip((lip[:, 1]-_THROAT[1])/5., 0., 1.)

    # Upper crest sweeps backwards; the return falls over, not into, the
    # paler coat. Below the shoulder the hidden width is a pattern choice.
    turn = np.array([
        [50.1-.93*k, 270.9-.58*k, 953.-.12*k],
        [49.4-.97*k, 274.8-.51*k, 959.4-.24*k],
        [47.4-.99*k, 281.2-.44*k, 964.9-.42*k],
        [45.4-k, 291.-.55*k, 970.3-.32*k],
        [44.1-k, 302.3-.8*k, 974.-.27*k],
        [43.4-k, 312.8-k, 977.2-.31*k],
    ])
    # At the centre of the back this is a hanging flap; use an inferred
    # shallow fall off the crest, rather than the inner garment's contour.
    high = [251.5, 256., 260., 265., 270., 282., 291., 300., 313.]
    depth = [956.3, 960.8, 962.65, 964.6, 966.3, 970.9, 972.9, 975., 977.25]
    nape = np.array([12.2, 259.45, np.interp(259.45, high, depth)])
    turn = sample(turn*(1.-r)+nape*r, 2)
    lift = np.linspace(0., 1., len(turn))
    seat = np.interp(turn[:, 1], high, depth)
    turn[:, 2] += lift*(seat-turn[:, 2])
    # The shoulder follows a small arch in profile. Match the height of
    # the crest to the projected front slope before sweeping to the back.
    f = np.array([.25, .5, .75])[:, None]
    crest = front[-1]*(1.-f)+turn[0]*f
    crest[:, 1] -= (2.72-.055*k)*4.*f[:, 0]*(1.-f[:, 0])*(1.-r)
    side = np.vstack([crest, turn])
    rear = np.linspace(side[-1], [0., *side[-1, 1:]], 11)[1:]
    # Curve the nape seam down to its attachment on the underdress.
    fold = (1.-(rear[:, 0]/side[-1, 0])**2)*r**3
    rear[:, 1] -= 4.45*fold
    rear[:, 2] -= (nape[2]-956.7)*fold
    return np.vstack([front, side, rear])


def _collar():
    # The return is one continuous panel around the nape. At either side
    # of the throat the last few cells narrow to triangular shoulder darts.
    tracks = [(k, 0.) for k in _BANDS]+[(8., r) for r in np.linspace(.1, 1., 10)]
    rings = []
    for k, r in tracks:
        c = _course(k, r)
        rings.append(np.vstack([c, c[-2::-1]*[-1., 1., 1.]]))
    curves = np.asarray(rings)
    # Weld the terminal darts on each leaf, not the two tips of the V.
    ids = np.arange(curves.shape[0]*curves.shape[1]).reshape(curves.shape[:2])
    _, last = np.unique(curves[-1].round(6), axis=0, return_inverse=True)
    ids[-1] = ids[-1, 0] + last.reshape(-1)
    remap, indices = np.unique(ids.ravel(), return_index=True)
    p = curves.reshape(-1, 3)[indices]
    ids = np.searchsorted(remap, ids)
    n = len(p)
    taper = np.clip((333.3-p[:, 1])/8., .16, 1.)
    lining = p + ((p-[0., 0., 944.])*[-.015, 0., -.015]
                  + [0., .48, 0.])*taper[:, None]
    bind = (np.clip((265.-p[:, 1])/7., 0., 1.)*np.clip((p[:, 2]-952.)/4., 0., 1.)
            *np.clip((15.-abs(p[:, 0]))/5., 0., 1.))
    lining[:, 2] -= 1.3*bind
    p = np.vstack([p, lining])
    p[:, 0] += _AXIS
    faces, colours, edges = [], [], {}
    thread = _THREAD+['dress']*(len(tracks)-len(_BANDS))
    for top, lower, paint in zip(ids, ids[1:], thread):
        for i in range(len(top)-1):
            panel = list(dict.fromkeys([top[i], top[i+1], lower[i+1], lower[i]]))
            faces.extend([panel, [q+n for q in panel[::-1]]])
            colours.extend(['jet' if i in (0, len(top)-2) else paint, 'shale'])
            for a, b in zip(panel, panel[1:]+panel[:1]):
                if (b, a) in edges:
                    del edges[b, a]
                else:
                    edges[a, b] = None
    rim = np.zeros(len(p))
    for a, b in edges:
        faces.append([a, a+n, b+n, b])
        colours.append('jet')
        rim[[a, a+n, b+n, b]] = 1.
    # Let the woven jet edge draw the V. A second full-width outline here
    # would project dashes through the near-tangent cloth at a side view.
    crest = np.clip((280.-p[:, 1])/8., 0., 1.)
    pressure = np.maximum(rim, crest)*np.clip((p[:, 2]-928.)/6., 0., 1.)
    return Piece('Sailor.MitredYoke', p, faces, colours, pen=.48, tone='jet',
                 pressure=pressure)


def pieces(plan, data):
    yield _neck()
    yield _dress()
    yield _collar()
