"""Refit Midolan's gloves in standing coordinates, before binding.

The paper study and rig share the same digit order (thumb first), section
parameters and five four-point chains. Lengths belong to the original glove,
not to its foreshortened outline. All dimensions are in 2 mm sheet units.
"""
import numpy as np


# Same nine cross sections as hand_form.WRIST. Keep the buried arm intact.
PALM_WIDTH = np.array([1., 1., 1., .952, .973, .982, 1.015, 1.04, 1.042])
PALM_DEPTH = np.array([1., 1., 1., .957, .968, .985, 1., 1.011, 1.02])

# Dorsal and ulnar offsets at base, first fold, second fold and pad.
# Open the thumb's saddle, lead with the index, then turn in the little pad.
_SWEEP = np.array([
    [[-.32, -.16], [-.60, -.94], [-.63, -1.57], [-.24, -1.40]],
    [[ .21, -.39], [ .74, -.51], [ .54,  -.10], [ .04,   .37]],
    [[ .38, -.17], [ .60, -.24], [ .13,  -.28], [-.40,  -.24]],
    [[ .13,  .17], [ .28,  .31], [-.15,   .32], [-.64,   .34]],
    [[-.22,  .39], [-.40,  .78], [-.79,   .80], [-1.36,  .40]],
])


def _frame(axes):
    down = np.array([0., 0., -1.])
    normal = np.cross(down, axes[4, 0]-axes[1, 0])
    normal /= np.linalg.norm(normal)
    return np.array([normal, np.cross(normal, down), down])


def fitted_axes(axes):
    """Standing, positive-X rest axes (5,4,3); preserve every link length."""
    a = np.asarray(axes, dtype=float)
    b = a + _SWEEP @ _frame(a)[:2]
    v = np.diff(a, axis=1)
    h = np.diff(b[..., :2], axis=1)
    drop = np.sqrt((v*v).sum(-1) - (h*h).sum(-1))
    b[:, 0, 2] += [0., .22, 0., .19, .41]
    b[:, 1:, 2] = b[:, 0, 2, None] - drop.cumsum(axis=1)
    b[2, :, 2] += a[2, -1, 2] - b[2, -1, 2]
    return b


def radius_scale(digit, t):
    """Multiplier of the existing tapered sections, not of a cylinder."""
    delta = np.interp(t, [0., .24, .50, .78, 1., 1.21, 1.54, 1.79, 2., 2.46, 2.64, 2.81, 3.],
                      [4.,  8.,  10.,  9., 5.,   8.,  11.,  10., 7.,  10.,   9.,  13., 19.])
    return 1. + .01 * delta * (.65, 1.03, .93, .91, 1.12)[digit]


# v012 connected glove topology, one side. Each tip follows 14 eight-point
# rings; the four non-thumb chains start after the shared web vertices.
_TIPS = (291, 421, 536, 651, 766)
_WINDOW = [118, 119, 138, 158, 157, 156, 137, 117]
_STATIONS = np.r_[.24, .50, .78, 1., 1.21, 1.54, 1.79, 2., 2.19, 2.46, 2.64,
                  2.64 + .36*np.sin(np.deg2rad([28., 53., 73.]))]


def _palm(p, q, frame, roots):
    # Rows run from thumb edge through dorsum to little edge and back.
    # The elliptical middle row lacks slot 18 inside the thenar opening.
    phi = np.arange(20)*np.pi/10.
    for i, start in enumerate((60, 80, 100, 120, 139, 159), 3):
        angle = np.delete(phi, 18) if i == 6 else phi
        ids = start + np.arange(len(angle))
        centre = (p[start] + p[start+10])*.5
        u, n = -np.cos(angle), np.sin(angle)
        change = ((p[ids]-centre) @ frame[:2].T) * [PALM_DEPTH[i]-1., PALM_WIDTH[i]-1.]
        strength = (0., .05, .44, .91, 1., .68)[i-3]
        # A shallow vault on the back; on the inside the two heel pads
        # rise separately and a concavity remains between them.
        def bulge(x, r):
            return np.exp(-((u-x)/r)**2)
        back = .44*np.maximum(n, 0.)**1.6
        inside = (.51*bulge(.06, .36) - .87*bulge(-.66, .38) - .57*bulge(.68, .38))
        change[:, 0] += strength*(back + np.maximum(-n, 0.)*inside)
        q[ids] += change @ frame[:2]

    # Move each web once, not once per neighbouring digit. The palm ridge
    # is fuller than the finger, so the indentations die out before the wrist.
    web = np.arange(292, 307).reshape(5, 3)
    shifts = np.vstack((roots[0]-.36*frame[1], .5*(roots[1:]+roots[:-1]),
                        roots[-1]+.28*frame[1]))
    q[web] += shifts[:, None] + np.array([-.13, 0., .17])[:, None]*frame[0]
    bases = np.arange(307, 767, 115)[:, None] + np.arange(2)
    q[bases] += roots[:, None] + np.array([.28, -.21])[:, None]*frame[0]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _path(chain, t):
    """Hermite centre and unit tangent in each phalanx's own length scale."""
    j = np.minimum(t.astype(int), 2)
    f = (t-j)[:, None]
    a, b = chain[j], chain[j+1]
    length = np.linalg.norm(b-a, axis=-1, keepdims=True)
    s = _unit(b-chain[np.maximum(0, j-1)])*length
    e = _unit(chain[np.minimum(3, j+2)]-a)*length
    c = a + (b-a)*f*f*(3.-2.*f) + (s*(1.-f)-e*f)*f*(1.-f)
    d = (b-a)*6.*f*(1.-f) + s*(1.-f)*(1.-3.*f) + e*f*(3.*f-2.)
    return c, _unit(d)


def _digit(p, q, i, before, after):
    tip = _TIPS[i]
    t = _STATIONS.copy()
    if i == 0:
        t[:3] = .50, .65, .81
    a, u = _path(before, t)
    b, v = _path(after, t)
    rings = p[tip-112:tip].reshape(14, 8, 3)
    centre = .5*(rings[:, 0]+rings[:, 4])
    change = b-a
    sections = (rings-centre[:, None])*radius_scale(i, t)[:, None, None]

    # Lift only the soft side of the glove between the two hard folds.
    pad = np.interp(t, [0., .55, 1., 1.48, 2., 2.50, 2.85, 3.],
                    [0., .12, 0., .13, 0., .17, .07, 0.])
    volar = np.maximum(0., -np.sin(np.arange(8)*np.pi/4.))
    inward = _unit(rings[:, 6]-rings[:, 2])
    sections += (pad[:, None]*volar)[..., None]*inward[:, None]

    # Shortest rotation u -> v, preserving the registration of all eight
    # points (including the inner UV seam), without a roll at the PIP.
    k = np.cross(u, v)[:, None]
    swing = np.cross(k, sections)
    sections += swing + np.cross(k, swing)/(1.+(u*v).sum(-1))[:, None, None]
    result = (centre+change)[:, None] + sections
    if i == 0:
        # Share the original 44%/12% bridge weights with the moving saddle.
        opening = q[_WINDOW]-p[_WINDOW]
        result[:2] += np.array([.44, .12])[:, None, None]*(opening-change[:2, None])
        # On the short side of the oblique opening the first two lofts
        # would nearly coincide. Redistribute those arcs along the web.
        fraction = np.array([.36, .68])[:, None, None]
        arc = (1.-fraction)*q[_WINDOW] + fraction*result[2]
        weight = np.array([0., 0., .15, .82, .71, .53, .12, 0.])
        result[:2] += weight[None, :, None]*(arc-result[:2])
    q[tip-112:tip] = result.reshape(-1, 3)
    q[tip] = after[-1]


def reshape(points, axes):
    """Refit both Hands halves and the positive-X plan without mutating inputs."""
    p, a = np.asarray(points, dtype=float), np.asarray(axes, dtype=float)
    if p.shape != (1534, 3) or a.shape != (5, 4, 3):
        raise ValueError('Expected the v012 Hands topology and five standing digit axes')
    q, b = p.copy(), fitted_axes(a)
    _palm(p, q, _frame(a), b[1:, 0]-a[1:, 0])
    for i, (before, after) in enumerate(zip(a, b)):
        _digit(p, q, i, before, after)
    # The two outside webs are part of the continuous contour. Ease each
    # three-point rim from the palm's last edge onto the first finger loop.
    for edge, web, finger, t, w in (
            ([178, 159, 160], [292, 293, 294], [316, 309, 310], .48, .54),
            ([170, 169, 168], [304, 305, 306], [659, 658, 657], .40, .65)):
        q[web] += w*((1.-t)*q[edge] + t*q[finger] - q[web])
    q[767:] = q[:767]*[-1., 1., 1.]
    return q, b


# Keep the covered wrist, use part of the full anthropometric correction.
PALM_FIT = .80


def warp(rows, axes, centre, f=PALM_FIT):
    """Shared positive-X field for palm sections, digit rings and joint axes."""
    v = np.asarray(rows, dtype=float)
    a = np.asarray(axes, dtype=float)
    down = np.array([0., 0., -1.])
    dorsal = np.cross(down, a[4, 0]-a[1, 0])
    dorsal /= np.linalg.norm(dorsal)
    ulnar = np.cross(dorsal, down)
    x, y = (v-centre) @ dorsal, (v-centre) @ ulnar
    z = v[..., 2]

    # Stop above the crease before the arm tube joins the covered forearm.
    free = np.interp(z, [420., 431., 441.], [1., .87, 0.])
    wrist = np.interp(z, [404., 418., 423., 431., 441.], [0., .13, .13, .08, 0.])
    # Grow the palm mostly across its rays. A slight ulnar sweep seats the
    # thumb inside the moving cuff; do not enlarge the whole hand radially.
    sweep = np.interp(z, [359., 394., 402., 414., 421.], [3.5, 3.95, 3.78, 1.3, 0.])
    saddle = np.clip(-(x+2.)/5., 0., 1.)*np.clip(-(y+7.)/4., 0., 1.)
    saddle *= np.interp(z, [380., 395., 405., 418.], [0., 1., 1., 0.])
    transverse = (.282*free+wrist)*y + sweep + 1.3*saddle
    delta = (.10*free*x)[..., None]*dorsal + transverse[..., None]*ulnar
    # Place the surface crease just distal to the wrist rather than stretching
    # every phalanx by the total hand-length ratio. z + offset is monotone.
    delta[..., 2] = np.interp(z, [359., 389., 404., 411., 421., 425., 432., 441.],
                              [-2.701, -2.25, 1.8, 4.5, 8., 7., 4., 0.])
    return v + f*delta


def centered(points, axes, f=PALM_FIT):
    """Return both fitted hands and matching positive-X finger axes."""
    p = np.asarray(points, dtype=float)
    a = np.asarray(axes, dtype=float)
    if p.shape != (1534, 3) or a.shape != (5, 4, 3):
        raise ValueError('Expected standing Hands and five four-point positive-X axes')
    centre = .5*(p[159]+p[169])
    left = warp(p[:767], a, centre, f)
    b = warp(a, a, centre, f)
    left[[291, 421, 536, 651, 766]] = b[:, -1]
    return np.vstack((left, left*[-1., 1., 1.])), b
