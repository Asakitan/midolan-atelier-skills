"""Pressure inks on the projected sleeve sections. No surface or image inputs."""
from math import pi, tau

import numpy as np

from arm_plan import spine
from master import spline
from proportions import shape
from sleeve import _phase, panels


INK, DEEP, WOOL, LIGHT = '#302433', '#1b1821', '#2b282c', '#484248'
MILK, ROSE, FOLD, EDGE = '#fffdfc', '#f3eaf0', '#d7c7dc', '#9d879f'


def _sample(values, angles):
    """Travel around each closed section, interpolating across the azimuth seam."""
    n = values.shape[1]
    u = angles * (n / tau)
    i = np.floor(u).astype(int)
    a = np.arange(len(values))[:, None]
    lo, hi = values[a, i % n], values[a, (i+1) % n]
    return lo + (hi-lo)*(u-i)[..., None]


def _panel(project, side, cuff):
    raw, v, normals = panels()[int(cuff)]
    xyz = shape(raw.reshape(-1, 3), 'Cuffs' if cuff else 'Sleeves').reshape(raw.shape)
    flip = np.array([side, 1., 1.])
    q = project(xyz*flip)
    # The transverse support is normal to the *projected* arm, not screen X.
    # Use the same tangent on both sides of the binding, even in perspective.
    c, d = spine(xyz[:, :, 2].mean(axis=1))
    tangent = project((c+d)*flip) - project((c-d)*flip)
    span = q[:, :, 0]*tangent[:, None, 1] - q[:, :, 1]*tangent[:, None, 0]
    turn = tau / q.shape[1]
    # Fit each support between samples, or a tilted seam jumps one spoke.
    def support(i):
        a, b, c = np.take_along_axis(span, (i[:, None]+[-1, 0, 1]) % span.shape[1], 1).T
        return (i+.5*(a-c)/(a+c-2*b))*turn

    left, right = support(span.argmin(axis=1)), support(span.argmax(axis=1))
    if cuff:
        # At the flare the silhouette is tangent to a fold, not necessarily
        # the widest point of its ring. Keep the shared binding unchanged.
        around = np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)
        down = np.gradient(q, v, axis=0)
        jac = around[:, :, 0]*down[:, :, 1] - around[:, :, 1]*down[:, :, 0]
        for row in range(1, len(v)):
            a, b = jac[row], np.roll(jac[row], -1)
            i = np.flatnonzero((a < 0) != (b < 0))
            t = a[i] / (a[i]-b[i])
            extent = span[row, i]*(1-t) + np.roll(span[row], -1)[i]*t
            left[row], right[row] = ((i+t)*turn)[[extent.argmin(), extent.argmax()]]
    left = np.unwrap(left)[:, None]
    sweep = (right[:, None] - left) % tau
    f = np.linspace(0., 1., 41)
    a, b = left+sweep*f, left+(sweep-tau)*f
    face, rear = _sample(q, a), _sample(q, b)
    if np.mean(face[:, 20, 2]) < np.mean(rear[:, 20, 2]):
        face, rear, a = rear, face, b
    sign = np.sign(a[0, -1] - a[0, 0])
    phase = sign*_phase(cuff, a, v[:, None])
    lit = _sample(normals, a) @ (flip * [-.32, -.8, .5])
    return face[:, :, :2], rear[:, :, :2], v, phase, lit, sign*a


def _unloop(q, closed=False):
    """Cut the short return when two pleats overlap, even across the join."""
    while True:
        d = np.diff(q, axis=0)
        delta = q[None, :-1] - q[:-1, None]
        det = d[:, None, 0]*d[:, 1] - d[:, None, 1]*d[:, 0]
        t = (delta[..., 0]*d[:, 1]-delta[..., 1]*d[:, 0])/np.where(abs(det)>1e-8, det, np.inf)
        inside = (t > 1e-7) & (t < 1-1e-7)
        hits = np.argwhere(np.triu(inside & inside.T, 2))
        if not len(hits):
            return q
        i, j = hits[0]
        pt = q[i]+t[i, j]*d[i]
        if closed and j-i > len(q)//2:
            q = np.vstack([pt, q[i+1:j+1], pt])
        else:
            q = np.vstack([q[:i+1], pt, q[j+1:]])


def _arc(a):
    return _unloop(spline(a[::2], 61))


def _edges(face, start, finish):
    left = spline(face[:, 0], 4*len(face))
    right = spline(face[:, -1], 4*len(face))
    return _unloop(np.vstack([start[:-1], right[:-1], finish[:0:-1], left[::-1]]), True)


def draw_lining(p, project, side, stage, layer):
    """Lay down the inside of the fan before the hand. Follow the return hem."""
    face, rear, *_ = _panel(project, side, True)
    k = np.sqrt(project.scale/1.3)
    top, end = _arc(face[0]), _arc(rear[-1])
    shape = _edges(face, top, end)
    shade = p.wash(top[len(top)//2], end[len(end)//2], [(0., INK), (.65, '#795e7c'), (1., '#a18ca9')])
    p.fill(stage, layer, shape, shade, swatch=EDGE)
    # Turn up the cloth along each individual fold, never at a fixed height.
    inner = face[-1].mean(0)*.5 + rear[-1].mean(0)*.5 - rear[-1]
    step = rear[-2] - rear[-1]
    lip = _arc(rear[-1]+.047*inner+.10*step)
    return_edge = _arc(rear[-1]+.08*inner+.82*step)
    p.fill(stage, layer+1, np.vstack([lip, return_edge[::-1]]), FOLD, clip=p.clip(shape))
    p.ink(stage, layer+2, end, INK, 1.48*k, (.55, 1., .90, .64, .99, .55))


def _folds(p, stage, base, panel, cuff, clip, k):
    """Locate the visible valleys using the same five- or six-lobed phase."""
    face, _, v, phase, *_ = panel
    for i in range(int(np.floor(phase.min()/tau)), int(np.ceil(phase.max()/tau))):
        valley = tau*i + pi
        seen = (phase[:, 0] < valley) & (phase[:, -1] > valley)
        if not cuff:
            seen &= (v >= .74)
        rows = np.flatnonzero(seen)
        if len(rows) < 3:
            continue
        count = 4*len(rows)
        pressure = np.linspace(0., 1., len(rows))

        def trace(bias):
            phi = np.broadcast_to(valley+bias, rows.shape)
            return spline([[np.interp(value, phase[j], col) for col in face[j].T]
                           for j, value in zip(rows, phi)], count)

        crease = trace(0.)
        if np.linalg.norm(crease[-1]-crease[0]) < 2*k:
            continue
        if cuff:
            width = .26 + .93 * pressure
            low, high = trace(-width), trace(.54 * width)
            p.fill(stage, base, np.vstack([low, high[::-1]]), FOLD, alpha=.91, clip=clip)
            p.ink(stage, base+.2, crease, EDGE, 1.9*k, (.04, .37, .89, .21), clip=clip)
            p.ink(stage, base+.4, low, '#ffffff', 1.35*k, (.02, 1., .74, .1), clip=clip)
            p.ink(stage, base+.6, crease, INK, .92*k, (.05, .16, .46, .8), clip=clip)
        else:
            # Pinch at the binding; the short return catches the light.
            taper = np.sin(pi * pressure)
            flank = trace(.93*taper)
            p.fill(stage, base, np.vstack([crease, flank[::-1]]), DEEP, alpha=.84, clip=clip)
            p.ink(stage, base+.2, crease, '#15111c', 1.34*k, (.01, .34, 1., .36), clip=clip)
            catch = trace(-.55-.70*taper)
            p.ink(stage, base+.4, catch[count//3:], '#cbbdc4', .97*k,
                  (.01, .3, .92, .02), alpha=.83, clip=clip)


def draw(p, project, side, stage, layer, *, parts=(False, True)):
    """Front leaf and dark puff, above the glove and the lining."""
    k = np.sqrt(project.scale/1.3)
    for cuff in parts:
        panel = _panel(project, side, cuff)
        face, rear, v, _, lit, angle = panel
        top, end = _arc(face[0]), _arc(face[-1])
        if not cuff and rear[0, :, 1].mean() < top[:, 1].mean():
            top = _arc(rear[0])
        outline = _edges(face, top, end)
        clip = p.clip(outline)
        base = layer + (4 if cuff else 0)
        colors = ([(0., EDGE), (.12, FOLD), (.36, ROSE), (.62, MILK), (1., MILK)]
                  if cuff else [(0., DEEP), (.19, WOOL), (.61, '#353035'), (.90, WOOL), (1., DEEP)])
        ground = p.wash(top[len(top)//2], end[len(end)//2], colors)
        p.fill(stage, base, outline, ground, swatch=MILK if cuff else WOOL)
        # Keep one connected light plane across the elbow instead of tracing
        # every ridge with a glossy stripe. Its centre follows the key light.
        light = np.maximum(.02, lit)**3
        peak = (light @ np.arange(41)) / light.sum(axis=1)

        def line(columns, sections=face):
            points = [[np.interp(u, np.arange(41), col) for col in section.T]
                      for u, section in zip(columns, sections)]
            return spline(points, 4*len(points))

        lobe = np.sin(np.pi * v)**.64
        wash = np.vstack([line(peak-8*lobe), line(peak+6*lobe)[::-1]])
        p.fill(stage, base+1, wash, MILK if cuff else LIGHT, alpha=.66, clip=clip)
        dark = face if lit[:, 0].mean() < lit[:, -1].mean() else face[:, ::-1]
        wedge = np.vstack([dark[:, 0], dark[::-1, 8]])
        p.fill(stage, base+1.1, wedge, FOLD if cuff else DEEP, alpha=.7, clip=clip)
        if not cuff:
            if hasattr(p,'armhole'):
                p.armhole(stage,base,face,v,angle,side,k,clip)
            # Follow the inset thread only while it is on the near leaf.
            thread = tau*side*(.824 - .018*np.sin(pi*v) + .018*v**2)
            u = 40*((thread-angle[:, 0]) % tau)/(angle[:, -1]-angle[:, 0])
            seen = np.flatnonzero((u>1) & (u<39) & (v>.06) & (v<.94))
            for rows in np.split(seen, np.flatnonzero(np.diff(seen)>1)+1):
                if len(rows) >= 3:
                    p.ink(stage, base+1.4, line(u[rows], face[rows]), '#dbcbd2',
                          1.19*k, (.02, .82, .57, .91, .01), alpha=.72, clip=clip)
        _folds(p, stage, base+2, panel, cuff, clip, k)
        p.ink(stage, base+3, outline, INK if cuff else '#211928', 1.64*k,
              (.81, 1., .77, .95, .68, .9, .83))
        if cuff:
            lip = _arc(.84*face[-1]+.16*face[-2])
            p.ink(stage, base+3.1, lip, '#c3afc8', .93*k, (.2, .98, .6, .83, .18), clip=clip)
