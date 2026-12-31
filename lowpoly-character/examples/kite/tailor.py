"""Kite's dress blues, starched collar and folded aviation silk. In drawing U."""
import numpy as np

from charfit.volumes import loft


def _panel(name, face, bottom, colors, reverse, axis=2):
    """Sew a folded sheet to its return, including all four free edges."""
    m, n = face.shape[:2]
    inside = face.copy()
    inside[..., axis] = bottom
    p = np.concatenate([face.reshape(-1, 3), inside.reshape(-1, 3)])
    indices = np.arange(m*n).reshape(m, n)
    a = indices[:-1, :-1].ravel()
    f = np.stack([a, a+1, a+n+1, a+n], axis=-1)
    edge = np.concatenate([indices[0, :-1], indices[:-1, -1],
                           indices[-1, :0:-1], indices[:0:-1, 0]])
    nxt = np.roll(edge, -1)
    sides = np.stack([nxt, edge, edge+m*n, nxt+m*n], axis=-1)
    faces = np.vstack([f, f[:, ::-1]+m*n, sides])
    # Reflection reverses both the front and the sewn edge.
    a, b, c = p[f[0, :3]]
    if np.cross(b-a, c-a)[axis]*(a[axis]-inside[0, 0, axis]) < 0.:
        faces = faces[:, ::-1]
    paint = np.broadcast_to(colors, (m-1, n-1)).ravel().tolist()
    paint += [reverse]*(len(faces)-len(paint))
    return name, 'Base', paint, (p, faces)


def _cloth(name, x, y, z, bottom, color, back='line'):
    face = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    return _panel(name, face, bottom, color, back)


def _neck(close, sections):
    neck = sections.copy()
    neck[:, 2] -= [3., 2., 1.8, 1.]
    neck[:, 3] *= [.96, .83, .80, .83]
    neck[:, 4:] *= np.array([.94, .81, .80, .88])[:, None]
    throat = .32*neck[1]+.68*neck[2]
    throat[3] *= .93
    rings, _ = loft(np.insert(neck, 2, throat, axis=0), 48, subdivisions=3)
    # Carry a single curved shadow beneath the jaw, across the actual throat.
    a = np.arange(48)*np.pi/24.
    arc = .88*np.sin(a)+1.80*np.sin(a)**2
    rings[7:10, :, 1] += np.array([.3, 1., .58])[:, None]*arc
    p, f = close(rings)
    paint = ['neck_shadow' if i//48>=8 else 'skin' for i in range(len(f))]
    return 'Neck', 'Base', paint, (p, f)


def _stand(close, cut):
    """Round the nape but fold the two front corners down to a V."""
    a = np.arange(64)*np.pi/32.
    c, s = np.cos(a), np.sin(a)
    top = -76.-np.where(c > 0., 11.5*(1.-np.abs(s)), 1.25*c*c)
    centre = cut[1, 2]-2.
    rings = []
    for half, depth, height in ((27., 30., -102.), (27.7, 30., -95.),
                                (23.2, 25.7, top-1.), (22.8, 25.5, top),
                                (21.1, 23.7, top-.1), (17., 18., top-2.)):
        rings.append(np.column_stack([half*s, height+0.*s, centre+depth*c]))
    points, faces = close(np.array(rings))
    tint = ['white' if i//64 in (1, 2) else 'linen' for i in range(len(faces))]
    return 'Collar stand', 'Base', tint, (points, faces)


def _cut(shoulder):
    """Retain the section heights, steepen the sleeve head, open the lower edge."""
    rows = shoulder.copy()
    power = 2.16
    rings, _ = loft(rows, 72, exponent=power, subdivisions=5)
    y = rings[:, 0, 1]
    width, centre = rings[:, 18, 0], rings[:, 18, 2]
    depth = rings[:, 0, 2]-centre

    def surface(x, height, back=False):
        half = np.interp(height, y, width)
        arc = np.maximum(0., 1.-np.abs(x/half)**power)**(1./power)
        radius = rings[:, 36, 2]-centre if back else depth
        return np.interp(height, y, centre) + np.interp(height, y, radius)*arc

    def shoulder_top(x, z):
        # Invert the same oval along +Y, not the frontal boundary in the drawing.
        lo, hi = y[0]+0.*x, y[-1]+0.*x
        for _ in range(14):
            level = .5*(lo+hi)
            axis = np.interp(level, y, centre)
            extent = np.where(z >= axis, np.interp(level, y, depth),
                              axis-np.interp(level, y, rings[:, 36, 2]))
            r = np.abs(x/np.interp(level, y, width))**power+abs((z-axis)/extent)**power
            lo, hi = np.where(r < 1., level, lo), np.where(r < 1., hi, level)
        return lo

    return rings, surface, shoulder_top


def _lapel(side, key, surface):
    # Two notches cut from the same lapel; a pale braid dies out before the tip.
    h = np.array([97., 99., 102., 105., 107., 111., 115., 118., 121.,
                  125., 130., 135., 140., 145., 150., 154., 158., 160.])[:, None]
    u = np.array([0., .20, .44, .69, .88, .916, 1.])
    inner = np.maximum(.65, 22.-.415*(h-96.))
    outer = np.interp(h, [97., 107., 111., 115., 160.], [33., 47., 39., 51., 1.75])
    x = side*(inner+(outer-inner)*u)
    base = surface(x, -h)
    relief = 1.81 + .74*np.sin(np.pi*u)
    tones = np.full((len(h)-1, len(u)-1), 'collar')
    tones[(h[:-1, 0]>=115.) & (h[:-1, 0]<154.), -2] = 'linen'
    return _cloth('Lapel.'+key, x, -h, base+relief, base-.28, tones)


def _point(side, key, surface, *, refine=False):
    """Unroll the white collar from its nape-facing end to the pointed lip."""
    # Tight folded tips cannot use the same sampling as a large flat lapel:
    # in a warped cell the exporter may choose opposite diagonals on the
    # two sides. Resolve the twist before offsetting the lining.
    u = np.linspace(0., 1., 33 if refine else 17)
    t = np.r_[0., .063, .089, np.linspace(.135 if refine else .19, 1., 20 if refine else 8)][:, None]
    a = np.arcsin(.975*u)
    x0 = .30+22.1*np.sin(a)
    y0 = -76.7-11.5*(1.-np.sin(a))
    z0 = -5.1+25.62*np.cos(a)
    x1 = 6.+32.*u
    y1 = np.interp(u, [0., .625, 1.], [-104.5, -117.5, -99.5])
    z1 = surface(x1, y1)+4.02
    x = side*((1.-t)*x0+t*x1)
    y = (1.-t)*y0+t*y1
    roll = (1.-t)*z0+t*z1+4.5*np.sin(np.pi*t)
    reach = np.clip((y0-y)/(y0+94.), 0., 1.)
    z = np.maximum(roll, z0+(surface(x, y)+3.35-z0)*reach*reach*(3.-2.*reach))
    tones = np.full((len(t)-1, len(u)-1), 'white')
    tones[:, (-4 if refine else -2):] = 'linen'
    tones[1, :(28 if refine else 14)] = 'linen'
    return _cloth('Collar point.'+key, x, y, z, z-1.34, tones, 'linen')


def _shoulder(side, key, surface, level):
    # The rank braid lies on the shoulder, then bends down towards the sleeve.
    s = np.array([54., 59., 64., 71., 74., 77., 80., 83., 88., 91.])[None, :]
    q = np.linspace(-1., 1., 11)[:, None]
    x = side*(s+(1.-q*q)*np.clip(61.-s, 0., 5.))
    z = -3.+q*(22.-.11*(s-54.))
    y = level(x, z)
    tones = ['collar']*(s.shape[1]-1)
    tones[4] = tones[6] = 'accent'
    panel = np.stack(np.broadcast_arrays(x, y+1.88, z), axis=-1)
    yield _panel('Shoulder strap.'+key, panel, y-.62, tones, 'line', axis=1)
    t = np.linspace(0., 1., 16)[:, None]
    x = side*(83.+12.*t*(2.-t)+np.array([-.40, .40])*(1.-.24*t))
    y = -116.-49.8*t
    z = surface(x, y)
    yield _cloth('Stroke.Sleeve.'+key, x, y, z+.52, z-.31, 'linen', 'collar')
    y = -112.6-53.2*t
    z = surface(x, y, back=True)
    yield _cloth('Stroke.Shoulder.'+key, x, y, z-.44, z+.34, 'collar')


def _silk(surface, *, return_lift=5.35):
    """A pair of unequal folded tails, the lower one turned under the knot."""
    for name, end, left, right, lift, fold in (
        ('Silk return', 132.6, [-1., 2.8, 13.5], [3.7, 17., 14.1], return_lift, 2.),
        ('Silk tail', 139., [-3.7, -20., -14.6], [3.5, -3., -14.0], 8.12, 1.9)):
        h = np.r_[np.linspace(104., 121., 9), np.linspace(121., end, 7)[1:]][:, None]
        lo = np.interp(h, [104., 121., end], left)
        hi = np.interp(h, [104., 121., end], right)
        k = (h-104.)/(end-104.)
        pinch = .065+.31*(1.-k)**2
        tuck = .57+.10*np.sin(np.pi*k)
        u = np.hstack([0.*k, pinch, tuck, tuck+.018+.15*(1.-k)**3, .88+0.*k, 1.+0.*k])
        x = lo+(hi-lo)*u
        if name=='Silk return':
            # The root remains under the knot and under the other tail;
            # only the lower return clears the notched lapel.
            blend=np.clip((k-.28)/.45,0.,1.)
            lift=5.35+(lift-5.35)*blend*blend*(3.-2.*blend)
        z = surface(x, -h)+lift*(1.-.40*k*k)
        z += fold*np.sin(np.pi*k)*np.array([0., .80, 1., .76, .71, .53])
        tones = np.full((len(h)-1, 5), 'cloth')
        tones[:, 0] = 'shade'
        tones[:7, 2] = 'shade'
        yield _cloth(name, x, -h, z, z-1.24, tones, 'shade')
    h = np.array([88.8, 92., 95.4, 98.5, 102., 106.])[:, None]
    x = np.array([6.5, 8., 10., 9.6, 7.9, 5.6])[:, None]*np.array([-1., -.72, -.3, .3, .76, 1.])
    root = surface(x, -h)-.68*np.maximum(94.-h, 0.)
    z = root+10.+np.array([0., 1., 1.7, 1.7, 1., 0.])
    yield _cloth('Silk knot', x, -h, z, root-.2, ['shade']+['cloth']*4, 'shade')


def _diamond(label, surface, cx, cy, w, h, lift, inset):
    a, b = np.meshgrid([0., .26, .74, 1.], [0., .26, .74, 1.])
    x, y = cx+w*(a-b), cy+h*(a+b-1.)
    z = surface(x, y)+lift
    paint = np.full((3, 3), 'accent')
    paint[1, 1] = inset
    return _cloth(label, x, y, z, z-1.95, paint, 'gold_dark')


def _insignia(surface):
    yield _diamond('Kite clasp', surface, 0., -97.5, 3.45, 4.3, 12.85, 'shade')
    # Two stepped feathers, stamped directly onto the curved left breast.
    for side, key in ((-1, 'R'), (1, 'L')):
        s = np.array([1., 4., 7., 9., 12., 16.])
        x = 65.+side*s
        y0 = np.array([-135.9, -135.6, -135., -133.7, -133.2, -129.65])
        y1 = -131.8+.165*s
        y = y0+np.array([0., .58, .74, 1.])[:, None]*(y1-y0)
        z = surface(x, y)
        yield _cloth('Brevet.'+key, x, y, z+1.04, z-.42,
                     np.array(['accent','gold_dark','accent'])[:, None], 'gold_dark')
    yield _diamond('Brevet shield', surface, 65., -132.5, 4.2, 5.8, 2.1, 'collar')


def _welts(surface):
    x = np.array([-.78, .78])
    y = -np.linspace(149., 165.89, 8)[:, None]
    z = surface(x, y)
    yield _cloth('Stroke.Placket', x, y, z+.42, z-.35, 'collar')
    x = np.linspace(-90.82, 90.82, 61)[:, None]
    y = -126.-8.*(x/90.82)**2+np.array([-.36, .36])
    z = surface(x, y, back=True)
    yield _cloth('Stroke.Yoke', x, y, z-.44, z+.34, 'collar')


def _uniform(data, close):
    jacket, surface, level = _cut(np.asarray(data['shoulder_sections'], float))
    yield 'Flight jacket', 'Base', 'jacket', close(jacket)
    yield _stand(close, np.asarray(data['neck_sections'], float))
    h = np.linspace(96., 151., 21)[:, None]
    x = (1.1+23.*(151.-h)/55.)*np.linspace(-1., 1., 11)
    z = surface(x, -h)
    yield _cloth('Shirt front', x, -h, z+1., z-.3, 'white', 'linen')
    for side, key in ((-1, 'R'), (1, 'L')):
        yield _lapel(side, key, surface)
        yield _point(side, key, surface)
        yield from _shoulder(side, key, surface, level)
    yield from _silk(surface)
    yield from _insignia(surface)
    yield from _welts(surface)


def tailor(plan, close, volume, bead):
    """Yield independent Base meshes in the approved portrait frame."""
    data = plan['design']
    yield _neck(close, np.asarray(data['neck_sections'], float))
    # Share the change in chin clearance between the visible throat and the
    # cut. Lift all layers in one field, keeping the lower framing line fixed.
    base, top = np.asarray(data['shoulder_sections'], float)[[0, -1], 0]
    lift = .5*(data['head_sections'][0][0]-top-27.)
    for label, bone, paint, (v, faces) in _uniform(data, close):
        t = np.clip((v[:, 1]-base)/(top-base), 0., 1.)
        v[:, 1] += lift*t*t*(3.-2.*t)
        yield label, bone, paint, (v, faces)
