"""A continuous bell, its turned hem and the four studs on the waist binding."""
import numpy as np

from linen import _HEM, _WAIST, _point, _skirt_fold
from master import _slopes, interpolate
from proportions import shape


_TABLE = np.asarray((_WAIST + _HEM)[::-1], float)
_SLOPES = _slopes(_TABLE)
_SEAM = '#201b25'


def _cloth(a, z):
    """Neutral shirt-to-lining chart; a = 0 faces forward."""
    a, z = np.broadcast_arrays(a, z)
    w, f, b = np.moveaxis(interpolate(z, _TABLE, _SLOPES), -1, 0)
    sn, cs = np.sin(a), np.cos(a)
    x = w * np.sign(sn) * np.abs(sn)**(2/2.05)
    dy = -.5 * (b-f) * np.sign(cs) * np.abs(cs)**(2/2.05)
    mid = (f+b)*.5
    t = np.maximum((457-z)/246, 0.)
    wave = np.cos(_skirt_fold(a, t))
    fold = wave + .24*(1-wave**2)
    radius = 1 + (.034 + .008*np.cos(3*a))*t*(1.55-.55*t)*fold
    lift = 2.6*sn**2 + 3.1*np.sin(2*a)**2 + 1.15*np.sin(2*a)*np.sin(5*a)
    lift -= (2.85 + 1.19*np.cos(3*a))*(1-.19*sn**2)*fold
    edge = 1.9*cs**2*np.interp(z, (482, 498), (0., 1.))
    edge -= _point(x, mid+dy)*np.interp(z, (452, 457, 461.4, 482), (0., 1., 1., 0.))
    return np.stack([x*radius, mid+dy*radius, z+t**3*lift+edge], -1)


def _lower_arc(rings, left, right):
    """Trace the bottom envelope, not just the innermost, narrower return."""
    lo, hi = left[:, 0].argmin(), right[:, 0].argmax()
    x = np.linspace(left[lo, 0], right[hi, 0], 241)
    y = np.full_like(x, -np.inf)
    # The side tangencies interpolate the gaps between adjacent narrow rings.
    # Omitting these two curves would cut a staircase into the rolled edge.
    arcs = [left[lo:], right[hi:]]
    for row in rings[min(lo, hi):]:
        arcs.append(row[row[:, 0].argmin():row[:, 0].argmax()+1])
    for arc in arcs:
        arc = arc[arc[:, 0].argsort()]
        y = np.maximum(y, np.interp(x, *arc.T, left=-np.inf, right=-np.inf))
    for _ in range(2):
        y[1:-1] = .25*(y[2:] + 2*y[1:-1] + y[:-2])
    return left[:lo+1], np.column_stack([x, y]), right[:hi+1]


def draw(p, project, side, stage, layer):
    """Fit once, project each curve and only ink its camera-facing arc."""
    k = np.sqrt(project.scale/1.3)
    middle = -np.radians(project.yaw)
    angles = middle + np.linspace(-2., 2., 241)

    def at(a, z):
        q = _cloth(a, z)
        fitted = shape(q.reshape(-1, 3), 'Skirt')
        return project(fitted).reshape(q.shape)[..., :2]

    def contours(z):
        rings = at(angles, z[:, None])
        i = np.arange(len(z))
        l, r = rings[..., 0].argmin(1), rings[..., 0].argmax(1)
        edges = (rings[i, l], rings[i, r])
        return rings, edges, angles[l], angles[r]

    def ink(points, color, width, pressure, offset, **kw):
        p.ink(stage, layer+offset, points, color, k*width, pressure, **kw)

    # The entire bell is opaque beneath the separated coloured folds.
    z = np.r_[np.linspace(460, 236, 43, endpoint=False), np.linspace(236, 211, 48)]
    rings, edges, lo, hi = contours(z)
    left, lip, right = _lower_arc(rings, *edges)
    top = at(np.linspace(lo[0], hi[0], 100), z[0])
    skirt = np.vstack([top, right[1:], lip[-2:0:-1], left[::-1]])
    mask = p.clip(skirt)
    wash = p.wash(top.mean(0), lip.mean(0), [(0., '#1b1821'), (.24, '#2b282c'),
                   (.76, '#302c31'), (.94, '#29252c'), (1., '#1c1720')])
    p.fill(stage, layer, skirt, wash, swatch='#2b282c')

    # Invert the monotone fold phase. The two pen edges change width along
    # the pleat and terminate before the lining. Odd phases are the valleys.
    stop = np.searchsorted(-z, -214.)
    h = z[:stop]
    t = np.clip((457-h)/246, 0., 1.)
    nearest = round(middle*10/np.pi)
    for n in range(nearest-7, nearest+8):
        a = n*np.pi/10
        hollow = n % 2
        weight = .62 + .19*np.cos(a-.48) + .16*np.cos(4*a-.6)
        breadth = (.56 + .56*t if hollow else np.arccos(.56-.58*t))
        bounds = n*np.pi + breadth[:, None]*[-1., 1.] + .22*np.sin(a*3. + t[:, None]*2.)
        theta = bounds/10
        for _ in range(6):
            theta += (bounds-_skirt_fold(theta, t[:, None]))/10
        theta = np.clip(theta, lo[:stop, None], hi[:stop, None])
        if np.max(np.diff(theta, axis=1)) < .012:
            continue
        pair = at(theta, h[:, None])
        path = np.vstack([pair[:, 0], pair[::-1, 1]])
        spine = at(theta.mean(1), h)
        dye = '#18151e' if hollow else '#484248'
        strength = .72 if hollow else .90*weight
        stops = [(0., dye, 0.), (.32, dye, .62), (.70, dye, 1.),
                 (.89, dye, .71), (1., dye, 0.)]
        p.fill(stage, layer+1, path, p.wash(spine[0], spine[-1], stops),
               alpha=strength, swatch=dye, clip=mask)
        if hollow:
            ink(spine[5:45], '#17141b', 1.07, (.02, .61, .92, .32, .01), 2, clip=mask)
        else:
            # A short brushed glint rounds the turn, not a stripe up the dress.
            glint = at(np.linspace(*theta[-6], 12), h[-6])
            ink(glint, '#897783', .98, (.02, 1., .54, .03), 2, alpha=.5*weight, clip=mask)

    ink(np.vstack([left, lip[1:-1], right[::-1]]), _SEAM, 1.72,
        (.65, .94, .79, 1., .89, .71, .9), 3)

    # A separate front arc for the waistband lets the shirt tuck into it
    # without painting across the rear half of the opening when seen from above.
    levels = np.r_[500., np.linspace(498, 457, 24)]
    _, (l, r), low, high = contours(levels)
    top = at(np.linspace(low[0], high[0], 96), levels[0])
    base = at(np.linspace(low[-1], high[-1], 128), levels[-1])
    belt = np.vstack([top, r[1:], base[-2:0:-1], l[::-1]])
    veil = p.clip(belt)
    tone = p.wash(l[10], r[10], [(0., '#1b1821'), (.27, '#2b282c'),
                   (.62, '#433c42'), (.9, '#29252c'), (1., '#1b1821')])
    p.fill(stage, layer+4, belt, tone, swatch='#302c30')
    ink(belt, '#19161d', 1.64, (.95, .71, 1., .9, .83, .98), 5)
    stitch = at(np.linspace(low[-2], high[-2], 129), 461.4)
    ink(stitch, '#a899a5', 1.12, (.04, .61, .85, .63, .16), 6, clip=veil)

    # Studs are circles in the front chart, not screen-space dots. A reversed
    # projected diameter means that column has turned away from the viewer.
    q = np.linspace(0, 2*np.pi, 25)
    for x in (-21., 21.):
        for up in (479.5+8.4, 479.5-8.4):
            def stud(radius):
                zc = up + radius*np.sin(q)
                w = interpolate(zc, _TABLE, _SLOPES)[:, 0]
                u = (x+radius*np.cos(q))/w
                return at(np.arcsin(np.sign(u)*np.abs(u)**1.025), zc)

            rim = stud(3.05)
            if rim[0, 0] - rim[12, 0] < .24:
                continue
            p.fill(stage, layer+7, rim, '#17141b', clip=veil)
            metal = stud(1.96)
            p.fill(stage, layer+8, metal, '#756970', clip=veil)
            ink(metal[5:13], '#d4c5ce', .94, (.08, .87, 1., .20), 9, clip=veil)
