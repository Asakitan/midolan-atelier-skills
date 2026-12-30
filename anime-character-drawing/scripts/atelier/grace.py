"""A continuous wrist, thumb saddle and resting finger arc, in standing units."""
import numpy as np

from hand_fit14 import _TIPS, _WINDOW, _STATIONS


# Offsets along dorsal, ulnar and distal axes; row zero is the thumb.
_FLOW = np.array([
    [[ .56,  .34,  .24], [ .65,   .48, .50], [1.15, -3.53, -.20], [2.28, -5.87, -.74]],
    [[ .25,  .42, -.24], [ .64,  -.32, .00], [ .48, -1.17, -.04], [ .13, -1.54, -.22]],
    [[ .37,  .17,  .42], [ .51,   .08, .26], [ .07,   .02,  .11], [-.12,   .08,  .00]],
    [[ .14,  .03,  .18], [-.08,   .10, .10], [-.48,   .33, -.16], [-.96,   .51, -.38]],
    [[-.39, -.33, -.32], [-.76,   .11,-.39], [-1.72,  .03, -.78], [-2.66, -.28,-1.65]],
])


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _frame(a):
    down = np.array([0., 0., -1.])
    n = _unit(np.cross(down, a[4, 0]-a[1, 0]))
    return np.array([n, np.cross(n, down), down])


def refine_axes(axes):
    a = np.asarray(axes, dtype=float)
    return a + _FLOW@_frame(a)


def _palm(points, a):
    n, u, _ = _frame(a)
    p = points - a[2, 0]
    z = points[..., 2]
    x = p@n + 1.24
    y = p@u - 1.98
    xc = np.interp(z, [390., 400., 410., 420., 430., 440., 460.], [0., 0., -1., -2.5, -4.8, -8., -14.])
    yc = np.interp(z, [397., 415., 440.], [0., -1.4, -1.2])
    radial = (y-yc)/np.interp(z, [398., 407., 420., 427., 441.], [15.5, 15.4, 12.7, 10.4, 9.2])
    normal = (x-xc)/6.7
    volar = np.clip(-normal, 0., 1.)
    # Remove the styloid spike without flattening the whole forearm.
    radial_edge = np.maximum(-radial, 0.)
    ulnar_edge = np.maximum(radial, 0.)
    near = np.interp(z, [423., 429.8, 434.3, 440.3, 446.], [0., .49, 1.42, .09, 0.])
    far = np.interp(z, [423., 428.5, 431.8, 436.1, 442.8], [0., .02, .39, .94, .02], right=0.)
    across = near*radial_edge - far*ulnar_edge
    depth = -normal*np.interp(z, [428., 435.2, 441.5], [0., .53, 0.])
    # Thumb pad, central hollow, heel pad; no geometry fitted in screen space.
    length = np.exp(-((z-410.)/12.)**2)
    pad = np.exp(-((radial+.65)/.45)**2)
    hollow = np.exp(-((radial-.04)/.38)**2)
    heel = np.exp(-((radial-.68)/.41)**2)
    depth += length*volar*(-1.81*pad+.52*hollow-.96*heel)
    across -= length*pad*(1.5*volar+.34*radial_edge)
    # Meet the fifth metacarpal at a tangent, not a hooked outside corner.
    across -= .78*np.clip((ulnar_edge-.5)*2.,0.,1.)*np.exp(-((z-397.5)/6.6)**2)
    for ray in a[1:]:
        line = (p-(ray[0]-a[2, 0]))@u
        ridge = np.exp(-((z-ray[0, 2]-5.5)/7.7)**2)
        depth += ridge*np.maximum(normal, 0.)*(.74*np.exp(-(line/2.4)**2)-.22)
    return points + depth[..., None]*n + across[..., None]*u


def _path(a, t):
    # Cubic interpolation parameterised by joint number, not mesh indices.
    j = np.minimum(t.astype(int), 2)
    s = (t-j)[:, None]
    v = a[j+1]-a[j]
    h = np.linalg.norm(v, axis=1, keepdims=True)
    b = _unit(a[j+1]-a[np.maximum(j-1, 0)])*h
    c = _unit(a[np.minimum(j+2, 3)]-a[j])*h
    centre = a[j]+v*s*s*(3.-2.*s)+(b*(1.-s)-c*s)*s*(1.-s)
    tangent = v*6.*s*(1.-s)+b*(1.-s)*(1.-3.*s)+c*s*(3.*s-2.)
    return centre, _unit(tangent)


def profile(digit, t):
    """A slight waist between the two folds, with a softly rolled terminal pad."""
    bell = lambda centre, span: np.exp(-((t-centre)/span)**2)
    fold = .015*bell(1., .23) + .016*bell(2., .21)
    shaft = .030*bell(.67, .31) + .032*bell(1.59, .34)
    taper = np.interp(t, [1.65, 2., 2.38, 2.67, 2.86, 3.], [0., .026, .080, .097, .078, .054])
    return 1. + (fold-shaft)*(.4 if digit==0 else 1.) - taper*(.54,1.15,1.,1.15,1.31)[digit]


def warp(rows, axes, digit=None, t=None):
    """Positive-X chart for a palm, or a digit section sampled at t=0..3."""
    r = np.asarray(rows, dtype=float)
    a = np.asarray(axes, dtype=float)
    if digit is None:
        return _palm(r, a)
    t = np.asarray(t, dtype=float)
    c, v = _path(a[digit], t)
    d, w = _path(refine_axes(a)[digit], t)
    dv = r.reshape(len(t), -1, 3)-c[:, None]
    k = np.cross(v, w)[:, None]
    turn = np.cross(k, dv)
    out = dv + turn + np.cross(k, turn)/(1.+(v*w).sum(1))[:, None, None]
    return (d[:, None]+out*profile(digit,t)[:,None,None]).reshape(r.shape)


def _saddle(p, q, a):
    # Three columns sweep from the index side to the thumb. Keep a little
    # of the original spacing as well as the arc to clear the folded palm.
    n,u,_ = _frame(a)
    start, end = [178,177,176], [222,223,224]
    ids = [[158,157,156],[182,183,184],[190,191,192],
           [198,199,200],[206,207,208],[214,215,216]]
    t = np.array([.11,.19,.27,.39,.57,.76])[:,None,None]
    base = p[ids]+(1.-t)*(q[start]-p[start])+t*(q[end]-p[end])
    # Smooth the long rim into the palm's thenar pad.
    edge = np.array([118,119,138,137,117])
    prev = q[[98,99,120,136,97]]
    after = q[[179,180,181,185,186]]
    q[edge] += .38*(.52*prev+.48*after-q[edge])
    q[[139,159,178,177,292,293]] += np.array([.41,.99,1.,.43,.55,.64])[:,None]*.84*u
    q[end] -= np.array([.22,.78,1.])[:,None]*.48*u
    theta = np.array([1.06,1.34,1.61,1.92,2.20,2.59])[:,None,None]
    arc = .5*(q[start]+q[end])+.5*np.cos(theta)*(q[start]-q[end])
    arc[...,2] += np.sin(theta[...,0])*np.array([4.10,4.46,4.76])
    q[ids] = .26*base+.74*arc
    q[ids] += np.array([1.,.4,-.2,-.3,-.2,0.])[:,None,None]*np.array([.28,0.,0.])
    # The inner lip tapers into the palm. Offset the six cross-sections
    # along their common transverse direction, not along the view axis.
    q[[139,159,178,158,157]] += np.array([.22,.35,.41,.52,.22])[:,None]*u
    lip = np.array([[.14,-.3,-.42],[-.12,-.71,-.97],[-.26,-.94,-1.34],
                    [-.46,-.99,-1.26],[-.31,-.84,-1.04],[-.18,-.53,-.62]])
    q[ids[1:]+[end]] += lip[...,None]*u
    q[[201,209,217,225]] -= np.array([.58,.99,.8,.33])[:,None]*u
    q[185] += .24*u+.32*n+[0.,0.,.34]


def settle(points, axes):
    """Fitted bilateral glove and positive-X axes, after centered(f=.8)."""
    p = np.asarray(points, dtype=float)
    a = np.asarray(axes, dtype=float)
    if p.shape != (1534,3) or a.shape != (5,4,3):
        raise ValueError('Expected the centred v012 glove and matching five axes')
    q = p.copy()
    b = refine_axes(a)
    q[20:179] = warp(p[20:179],a)
    roots = b[1:,0]-a[1:,0]
    web = np.arange(292,307).reshape(5,3)
    q[304:307] += .16*_frame(a)[1]
    q[web] += np.vstack([roots[0],.5*(roots[:-1]+roots[1:]),roots[-1]])[:,None]
    q[np.arange(307,767,115)[:,None]+np.arange(2)] += roots[:,None]
    for i, tip in enumerate(_TIPS):
        t = _STATIONS.copy()
        if not i:
            t[:3] = .50,.65,.81
        rows = p[tip-112:tip].reshape(14,8,3)
        moved = warp(rows,a,i,t)
        if not i:
            moved[:2] += np.array([.44,.12])[:,None,None]*(
                (q[_WINDOW]-p[_WINDOW])-(moved[:2]-rows[:2]))
        q[tip-112:tip] = moved.reshape(-1,3)
        q[tip] = b[i,-1]
    _saddle(p,q,a)
    q[767:] = q[:767]*[-1.,1.,1.]
    return q,b
