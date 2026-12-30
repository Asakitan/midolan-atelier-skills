"""One continuous stocking, drawn from the standing calf and foot sections."""
import cv2
import numpy as np
import skia

from foot_plan import EXTRA, ROLLS, _TUCKS, rails
from master import spline


def _outline(rings):
    """Union short arcs of neighbouring sections, never a hull of the whole foot."""
    xy = np.concatenate((rings[..., :2], rings[:, :1, :2]), axis=1).astype('f')
    union = skia.OpBuilder()
    span = (xy.shape[1]-1)//8
    for a, b in zip(xy, xy[1:]):
        for j in range(0, len(a)-1, span):
            arc = np.vstack([a[j:j+span+1], b[j:j+span+1]])
            path = cv2.convexHull(arc)[:, 0]
            if len(path) > 2:
                union.add(skia.Path.Polygon(list(map(tuple, path)), True), skia.kUnion_PathOp)
    union.add(skia.Path.Polygon(list(map(tuple, xy[0])), True), skia.kUnion_PathOp)
    # Join the two lips of the final roll in pairs. In side projection the
    # top and bottom curves can retrace one another, cancelling a single fill.
    tip = xy[-1, :-1]
    for j in range(-len(tip)//4, len(tip)//4):
        k = len(tip)//2-j
        cap = cv2.convexHull(tip[[j, j+1, k-1, k]])[:, 0]
        if len(cap) > 2:
            union.add(skia.Path.Polygon(list(map(tuple, cap)), True), skia.kUnion_PathOp)
    loops = []
    for verb, points in union.resolve():
        if verb == skia.Path.kMove_Verb:
            loops.append([])
        if verb != skia.Path.kClose_Verb:
            loops[-1].append(tuple(points[-1]))
    border = max((np.array(q, 'f') for q in loops), key=cv2.contourArea)
    curve = cv2.approxPolyDP(border, .08, True)[:, 0]
    for _ in range(2):
        nxt = np.roll(curve, -1, axis=0)
        curve = np.stack((.82*curve+.18*nxt, .18*curve+.82*nxt), 1).reshape(-1, 2)
    return np.vstack([curve, curve[:1]])


def draw(p, project, side, stage, layer, *, extra=EXTRA, pattern=None):
    """Project the two sides independently; extra is a standing length, not pixels."""
    rows = (rails(extra) if pattern is None else pattern)*[side, 1., 1.]
    view = project(rows)
    shape = _outline(view)
    cloth = p.clip(shape)
    scale = project.scale
    nib = np.sqrt(scale/1.3)
    front = np.cos(np.deg2rad(project.yaw))
    facing = -side*project.yaw
    n = rows.shape[1]

    def body(index, degrees):
        angle = np.asarray(degrees)*n/360.
        j = np.floor(angle).astype(int)
        a = rows[index, j % n]
        b = rows[index, (j+1) % n]
        return a + (b-a)*(angle-j)[..., None]

    def line(track, pigment, width, pressure, alpha=1.):
        p.ink(stage, layer+4, project(track), pigment, width*nib, pressure,
              clip=cloth, alpha=alpha)

    # Under the skirt the white is cool. The foot picks up a little reflected
    # warmth before turning into the short, muted shadow under the arch.
    top = project(rows[2].mean(axis=0))
    # The heel is not the lowest projected point when the lens tips down.
    floor = (top[0], shape[:, 1].max())
    white = p.wash(top, floor, [
        (0., '#baa6bf'), (.17, '#f8f0f7'), (.47, '#fffdfc'), (.79, '#f6edf4'),
        (.92, '#fffaf7'), (.966, '#f5e6eb'), (1., '#d2b9cd')])
    p.fill(stage, layer, shape, white, swatch='#fffdfc')

    # The long reflected plane follows the calf, not the page's vertical.
    k = np.arange(1, 18)
    edge = project(body(k, facing+side*90.))[:, :2]
    bend = np.interp(k, [1, 5, 8, 11, 15, 17], [32, 36, 47, 54, 60, 90])
    inner = project(body(k, facing+side*bend))[:, :2]
    p.fill(stage, layer+1, np.vstack([edge, spline(inner, 60)[::-1]]),
           '#cbb7d2', clip=cloth, alpha=.43)
    for angle, weight, alpha in ((-22, 4.3, .56), (-36, 1., .9)):
        path = body(k[2:-3], facing+side*(angle+.7*k[2:-3]))
        line(spline(path, 48), '#ffffff', weight, (0., .52, .95, .45, 0.), alpha)

    # Tension releases in two unequal folds. Both vanish at the far tangent.
    for row, lo, hi, width in ((15, -32, 112, 1.22), (16, -8, 80, .85)):
        degrees = np.linspace(lo, hi, 43)
        light = np.cos(np.deg2rad(degrees-facing))
        visible = light > .06
        if visible.sum() < 3:
            continue
        fold = body(row, degrees[visible])
        fold[:, 2] += .23*(fold[:, 1]-10.) + .007*(fold[:, 1]-10.)**2
        press = np.sin(np.linspace(0., np.pi, len(fold)))*light[visible]**.5
        line(fold, '#a887a4', width, press, .62)
        line(fold+[0., 0., 1.16], '#ffffff', .97, press, .9)

    # A shallow pooled shadow rises over the hollow of the sole. Follow the
    # midline underneath; do not paint a straight shoe edge between contacts.
    profile = abs(np.sin(np.deg2rad(project.yaw)))
    if profile > .1:
        sole = rows[22:-4, n//2]
        line(spline(sole, 58), '#b89aad', 3., (.02, .73, .9, .45, .0), .36*profile**2)
        rim = body(np.arange(15, len(rows)-len(ROLLS)+3), .42*facing)
        line(spline(rim, 55), '#ffffff', 2.15, (.01, .75, 1., .06), .86*profile)

    # Only the facing portion of each short fold rolls over the leading edge.
    # Its projected transverse derivative changes sign at a returning tangent.
    for q, span, strength in _TUCKS:
        j = int(round(np.arcsin(q)*n/(2*np.pi)))
        width = side*(view[-1, j+1, 0]-view[-1, j-1, 0])
        weight = strength*np.clip(front, 0., 1.)*np.clip(width/(1.45*scale), 0., 1.)
        if weight < .08:
            continue
        # The fabric tucks toward the larger neighbour before relaxing beneath.
        last = np.arange(-round(5*strength), 0)
        t = np.linspace(-1., 1., 2*len(last))
        arc = np.degrees(np.arcsin(q+span*(.44*t-.67*t*t)))
        flow = np.vstack([body(last, arc[:len(last)]),
                          body(last[::-1], 180.-arc[len(last):])])
        line(flow, '#caa2b4', 2.15, (0., .46, .92, 1., .0), .43*weight)
        line(flow[1:-1], '#a57c94', .79, (0., .51, .95, .0), .58*weight)
        line(flow[:len(last)+1]+[side*.76, 0., 0.], '#fffdf9', 1.2,
             (0., 1., .72, .0), .95*weight)

    # Grounded turns carry more ink than the lit side of the calf.
    depth = np.clip(1.-(floor[1]-shape[:, 1])/(15.*scale), 0., 1.)
    p.ink(stage, layer+8, shape, '#392c3d', nib*1.62, .77+.21*depth)
