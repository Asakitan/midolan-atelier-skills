"""The gloved hand as a palm envelope and five projected, pressure-inked arcs."""
import numpy as np

from arm_plan import mount_hand
from hand_form import WRIST, THUMB, digit_plan, digit_sections
from master import ease, spline
from proportions import shape
from sleeve import cuff_shadow


def _palm(view, plan):
    # Support points of the wrist and palm sections. The final section falls
    # towards the middle web so the glove doesn't end on a horizontal seam.
    rows = np.array(WRIST)
    web = plan.webs
    reach = np.ptp(web[:, 1])
    x, y, z = plan.joints[:, 0].mean(0)
    rows = np.vstack([rows, [z + 2.7, x, y, 5.6, .51*reach],
                      [z + .3, x, y, 4.8, .45*reach], [z - 1.6, x, y, 3.7, .36*reach]])
    t = np.arange(48) * np.pi / 24
    axis = np.stack([np.cos(t), np.sin(t)], axis=1)
    support = np.sign(axis)*np.abs(axis)**(2/2.35)
    centres = rows[:, [1, 2, 0]]
    points = np.repeat(centres[:, None], len(t), axis=1)
    points[..., :2] += rows[:, None, 3:]*support
    q = view(points)
    sides = [spline(q[np.arange(len(q)), np.argmax(k*q[..., 0], axis=1)], 65)
             for k in (-1, 1)]
    return (*sides, spline(view(centres), 65))


def _digit(view,joints,radius,digit):
    t=np.linspace(0.,1.,73)
    path,volume=digit_sections(joints,radius,digit,t*3.,count=32)
    shift=((np.asarray(WRIST[5])[[1,2,0]]-joints[0])*ease(t,.36,0.)[:,None]
           if digit==THUMB else (joints[0]-joints[1])*(.34*ease(t,.16,0.))[:,None])
    axis=view(path+shift)
    ring=view(volume+shift[:,None,:])
    return _support(ring,axis)


def _support(ring,axis):
    tangent=np.gradient(axis[:,:2],axis=0)
    normal=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
    # Support in the actual projected normal, not in world X or Y.
    span=((ring[:,:,:2]-axis[:,None,:2])*normal[:,None]).sum(axis=2)
    def side(sign):
        d=sign*span
        i=np.arange(len(axis))
        j=d.argmax(axis=1)
        before,centre,after=d[i,j-1],d[i,j],d[i,(j+1)%d.shape[1]]
        step=.5*(after-before)/np.maximum(2.*centre-before-after,1.e-8)
        a,b,c=ring[i,j-1],ring[i,j],ring[i,(j+1)%d.shape[1]]
        f=step[:,None]
        return b+.5*f*(c-a+f*(a-2*b+c))
    return side(1.),side(-1.),axis


def _inside(points, polygon):
    """Odd crossings for curved tips where one height intersects a side twice."""
    x, y = points[:, 0:1], points[:, 1:2]
    a, b = polygon[:, 0], polygon[:, 1]
    u, v = np.roll(a, 1), np.roll(b, 1)
    crossed = (b > y) != (v > y)
    side = (x-a)*(v-b) - (y-b)*(u-a)
    return np.logical_xor.reduce(crossed & ((side < 0) == (v > b)), axis=1)


def _shade(p, view, anchor, size, thumb=None):
    """Fit the cut of the sleeve's cast shadow across the palm, not the page."""
    axes = np.diag([5., 7., 6.])
    probes = np.asarray(WRIST[-1])[[1, 2, 0]] + np.vstack([axes, -axes])
    light = cuff_shadow(*np.asarray(mount_hand(probes, WRIST)).T)
    xy = view(probes)[:, :2]
    middle = xy.mean(0)
    grad = np.linalg.lstsq(xy-middle, light-light.mean(), rcond=None)[0]
    if thumb is not None:
        # The thumb root is oblique to the palm. Anchor its shadow to the
        # actual web, then use the palm direction only as a weak prior.
        t=np.linspace(0.,1.,73)
        path=digit_sections(thumb,1.,THUMB,3.*t)[0]
        path+=(np.asarray(WRIST[5])[[1,2,0]]-thumb[0])*ease(t,.36,0.)[:,None]
        cast=cuff_shadow(*np.asarray(mount_hand(path,WRIST)).T)
        light=cuff_shadow(*np.asarray(mount_hand(thumb[1:2],WRIST)).T)
        middle=view(thumb[1:2])[0,:2]
        use=(cast>-8.)&(cast<13.)
        delta=view(path)[use,:2]-middle
        reg=(size*anchor)**2
        grad=np.linalg.solve(delta.T@delta+reg*np.eye(2),delta.T@(cast[use]-light[0])+reg*grad)
    step = grad/(grad@grad)
    rim = middle - light.mean()*step
    return p.wash(rim + 13.*step, rim - 8.*step,
                  [(0., '#bba6c0'), (.48, '#d7c7dc'), (.59, '#e6d9e7'),
                   (.65, '#fffafa'), (1., '#fffefb')])


def draw(p, project, side, stage, layer, *, pattern=None):
    def view(points):
        rows = mount_hand(np.asarray(points).reshape(-1, 3), WRIST)
        posed = shape(np.asarray(rows), 'Hands') * [side, 1., 1.]
        return project(posed).reshape(np.shape(points))

    plan = digit_plan(WRIST)
    if pattern is None:
        curves = [_palm(view, plan), _digit(view, plan.thumb, plan.thumb_radius, THUMB)]
        curves.extend(_digit(view,q,r,i) for i,(q,r) in enumerate(zip(plan.joints,plan.radii)))
    else:
        palm,rays = pattern
        curves = []
        roots=np.vstack([r[0] for r in rays[1:]])
        centre=palm[-1].mean(0)
        # Sink the rounded heel of each finger into the metacarpal arch:
        # no gap between the sampled digital rays and the last palm row.
        cap=roots.mean(0) + (palm[-1]-centre)*[.76,.93,.5] + [0.,0.,-3.2]
        palm=np.concatenate([palm, (.45*palm[-1]+.55*cap)[None],cap[None]])
        for raw in (palm,*rays):
            ring = project(raw*[side,1.,1.])
            centre = ring.mean(axis=1)
            curves.append(_support(ring,centre))
    contours = [np.vstack([a, b[::-1]]) for a, b, _ in curves]
    order = sorted(range(len(curves)), key=lambda k: curves[k][2][:, 2].mean())
    size = np.sqrt(project.scale/1.3)
    white = _shade(p,view,plan.thumb_radius,project.scale)
    thumb = _shade(p,view,plan.thumb_radius,project.scale,plan.thumb)
    for rank, i in enumerate(order):
        a, b, c = curves[i]
        key = layer+rank
        t = np.linspace(0., 1., len(a))
        poly = contours[i]
        if pattern is not None and i==1:
            # The thumb emerges from a broad saddle; do not ink its cap.
            gate=project(np.vstack([palm[3],palm[4],rays[0][0]])*[side,1.,1.])
            from cv2 import convexHull
            p.fill(stage,key-.05,convexHull(gate[:,:2].astype('f'))[:,0],white)
        p.fill(stage, key, poly, thumb if i==1 else white, swatch='#fffdfc')
        # Wide reflected shade on the inner edge, tapered back into the knuckle.
        dark, light = (a, b) if side > 0 else (b, a)
        if i:
            strength = .18 + .17*ease(t, .44, .74) + .15*np.exp(-((t-.33)/.085)**2)
            strength *= ease(t, .16, .35)
        else:
            strength = .24*ease(t, .77, .49)
        edge = dark + (light-dark)*strength[:, None]
        p.fill(stage, key+.1, np.vstack([dark, edge[::-1]]), '#d7c7dc', alpha=.77)
        if i:
            clip = p.clip(poly)

            def covered(q):
                return any(_inside(q, contours[j]).all() for j in order[rank+1:])

            arc = .7*edge[31:62]+.3*c[31:62]
            if not covered(arc):
                p.ink(stage, key+.2, arc, '#fffdfc', size, (.01, .89, .62, .03), clip=clip)
            # A shallow comma on the closing side, not a line across the joint.
            for knot, length in ((24, .56), (48, .4)):
                if i == 1 and knot == 24:
                    continue
                f = np.linspace(0., 1., 11)[:, None]
                q = dark[knot] + (light[knot]-dark[knot])*(.04 + length*f)
                q += (c[knot+2]-c[knot-2])*(f*(1-f)*1.25-.28*f)
                if covered(q):
                    continue
                p.ink(stage, key+.2, q, '#98728f', 1.08*size,
                      (.05, .78, .51, .02), alpha=.69, clip=clip)

        # A nearer finger replaces the far line. A fold between fingers is
        # narrower than the silhouette; no contour across a joined root.
        line = poly if not i else np.vstack([a, b[-2::-1]])
        visible = np.ones(len(line), bool)
        inner = np.zeros(len(line), bool)
        for j, other in enumerate(contours):
            if i == j:
                continue
            overlap = _inside(line, other)
            z = curves[j][2]
            behind = line[:, 2] < np.interp(line[:, 1], z[:, 1], z[:, 2])
            visible &= ~(overlap & (behind | (j == 0 and i != 1) | (i == 0)))
            inner |= overlap
        u = np.linspace(0., 1., len(line))
        pressure = np.where(inner, .56, .9) * (.93+.07*np.sin(5.5*np.pi*u))
        if i:
            q = np.minimum(u, 1-u)*2
            pressure *= np.where(inner & (i == 1), ease(q, .21, .45), ease(q, 0., .11))
        else:
            pressure *= ease(np.abs(u-.5), 0., .045)
        for run in np.split(np.arange(len(line)), np.flatnonzero(np.diff(visible))+1):
            if len(run) < 3 or not visible[run[0]] or not np.any(pressure[run] > .08):
                continue
            path = line[run].copy()
            f = pressure[run].copy()
            for end, step in ((0, -1), (-1, 1)):
                k = run[end]
                if inner[k] or not 0 <= k+step < len(line):
                    f[end] *= .2
                else:
                    path[end] = .5*(line[k] + line[k+step])
                    f[end] *= .75
            p.ink(stage, layer+8, path, '#332839', 1.63*size, f)
