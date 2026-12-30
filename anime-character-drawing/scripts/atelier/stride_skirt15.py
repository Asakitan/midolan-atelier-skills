"""Instantaneous 3 x 8 skirt supports in the unrotated pelvis frame.

The acting pass adds these translations to the neutral carriers. Inertia,
aerodynamic drag and collisions belong to the subsequent cloth solve.
"""
import numpy as np


_PIVOT = np.array([0., 4., 435.])
_HIPS = np.array([[28., 6., 450.], [-28., 6., 450.]])
_ANKLES = np.array([[20.6, 15., 31.5], [-20.6, 15., 31.5]])
_SIDE = np.array([1., -1.])
_SWEEP = np.arange(8)*np.pi/4.


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _positive(x, radius=6.):
    """C1 pressure onset in the slack around each leg."""
    return np.maximum(x-radius, 0.) + np.clip(x+radius, 0., 2.*radius)**2/(4.*radius)


def _ankles(stride):
    # Both feet are in the travelling frame, before the final heading.
    # Remove the pelvis motion once; do not count root yaw or mileage twice.
    legs = _ANKLES + np.array([stride['feet'][s][0] for s in ('L', 'R')])
    x, y, z = np.deg2rad(stride['tilt'])
    u, v, w = np.cos([x, y, z])
    a, b, c = np.sin([x, y, z])
    rotation = np.array([[v*w, w*b*a-c*u, w*b*u+c*a],
                         [v*c, c*b*a+w*u, c*b*u-w*a],
                         [-b, v*a, v*u]])
    return _PIVOT + (legs-_PIVOT-stride['p']) @ rotation


def _loads(knees, ankles):
    # Sweep the portion of each thigh and shin that can reach the lining.
    # Measure with respect to the inner chord (rows 17 to 18), not the
    # wider curved outer shell. A moving knee has to clear the former.
    t = np.linspace(-.55, .65, 23)[None, :, None]
    ends = np.where(t < 0., _HIPS[:, None], ankles[:, None])
    axes = knees[:, None] + np.abs(t)*(ends-knees[:, None])
    x, y, z = np.moveaxis(axes, -1, 0)
    covered = _rise(z, 226., 260.)*_rise(z, 415., 362.)
    h = np.clip((421.-z)/161., 0., 1.)
    width = 68.+37.*h
    aperture = np.sqrt(np.maximum(.05, 1.-(x/width)**2))
    gain = .16+.84*h

    def support(sign, top, lip, allowance):
        room = (top+(lip-top)*h)*aperture-2.
        compression = (sign*y+allowance-room)/gain
        return np.max(_positive(compression)*covered, axis=1)
    # In the standing block the knee pivot lies toward the front of the
    # stocking, so the swept calf behind it needs more room than the shin.
    front = support(-1., 67., 96., 23.)
    back = support(1., 63., 105., 39.)
    return front, back


def panels(name, f, stride, knees):
    """Return world-grid offsets in _TIERS x _SECTORS order, without lag."""
    knees = np.asarray(knees, dtype=float)
    ankles = _ankles(stride)
    front, back = _loads(knees, ankles)
    reach = _positive(-knees[:, 1]-11., 4.)
    trail = _positive(knees[:, 1], 5.)
    # The toes still hold the front cloth open as the knee begins to
    # straighten. Model this slack before the contact barrier stiffens.
    toe = _positive(-ankles[:, 1]-15., 15.)
    effort = {'Run': 1., 'Walk': .3, 'Turn': 0.}[name]*stride['drive']
    slack = (.0021+.0012*effort)*reach**2 + (.07+.055*effort)*toe
    slack += effort*.07*reach
    front = slack + _positive(front-8.-slack, 8.)
    back += .070*trail
    # Centre front and the advancing leg's diagonal share the pressure.
    # The diametrically opposite leaves retain their own drape.
    left, right = front
    ahead = np.array([np.linalg.norm(front), .98*left+.34*right, .11*left, 0.,
                      0., 0., .11*right, .98*right+.34*left])
    left, right = back
    behind = np.array([0., 0., .12*left, .83*left+.32*right,
                       np.linalg.norm(back), .83*right+.32*left, .12*right, 0.])
    side = _positive(_SIDE*knees[:, 0]-29., 3.)
    fan = .065*(ahead+behind)
    fan[[1, 7]] += .17*side
    fan[[2, 6]] += .13*side
    pressure = ahead+behind
    lift = pressure*(.102+.00135*pressure)
    edge = np.stack([np.sin(_SWEEP)*fan, behind-ahead, lift], axis=-1)
    # The inner wall is held by Upper and Hem. Keep the middle course
    # slightly outside their straight chord even as the lip rises.
    return np.array([.16, .62, 1.])[:, None, None]*edge
