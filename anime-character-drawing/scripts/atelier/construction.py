"""Seven construction passes for an orthographic portrait. No camera-space redrawing."""
from itertools import product

import numpy as np

import master


PAPER, BOX, CAP, AXIS, ORBIT, PLANE = '#527d7c', '#69727e', '#568783', '#a0484a', '#365f88', '#503f54'


class _Pencil:
    """Work in a D=176 drawing grid; scale both positions and pen widths on output."""
    def __init__(self, band, distance):
        self.band = band
        self.k = distance / master.M.distance
        self.radius, self.y = band.radius / self.k, band.eye_y / self.k
        self.axes = master.frame(band).T
        self.axes[np.abs(self.axes) < 1.e-12] = 0.
        x, top, _, _ = master.lids(np.array([0., 1.]))
        self.inner, self.outer = zip(x, top)
        self.top = master.PROFILE[0, 0] - master.M.eye_y
        self.chin = master.PROFILE[-1, 0] - master.M.eye_y
        self.datum = master.PROFILE[-1, 2]
        self.marks = {}

    def latitude(self, x, v):
        sample = np.stack(np.broadcast_arrays(x, v), axis=-1)
        return self.band.project(sample * self.k) / self.k

    def eye(self, x, v):
        sample = np.stack(np.broadcast_arrays(x, v), axis=-1)
        return master.orbital(self.band,sample)

    def middle(self, v):
        v = np.asarray(v)
        z = master.complexion(0, master.M.eye_y + v)
        return np.stack((np.zeros_like(v), self.y + v, z), axis=-1) @ self.axes

    def line(self, phase, path, color, width, opacity, dash=None):
        xy = np.asarray(path, float)[:, :2]
        # When a cut hits a sample exactly, do not retain its zero-length step.
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.e-8]]
        if len(xy) == 2:
            xy = np.linspace(*xy, 6)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if arc[-1] < .08:
            return
        # Light entry and release, with slightly later weight on a downstroke.
        down = (xy[-1, 1] - xy[0, 1]) / arc[-1]
        pressure = np.interp(arc / arc[-1], [0, .15, .5 + .12 * down, .9, 1],
                             [.65 - .1 * down, .93, 1., .85, .55 + .1 * down])
        mark = dict(phase=phase, points=(xy * self.k).tolist(), width=width * self.k,
                    pressure=pressure.tolist(), color=color, opacity=opacity)
        if dash:
            mark['dash'] = [x * self.k for x in dash]
        # At an exact frontal or profile view some back and front edges coincide.
        # Keep the stronger line instead of tracing the same projected edge twice.
        trace = xy.round(7)
        key = phase, min(tuple(trace.ravel()), tuple(trace[::-1].ravel()))
        if key not in self.marks or self.marks[key]['opacity'] < opacity:
            self.marks[key] = mark

    def edge(self, phase, path, color, width, opacity, visible=True):
        if visible:
            self.line(phase, path, color, width, opacity)
        else:
            self.line(phase, path, color, width * .88, opacity * .37, (5, 4))

    def arc(self, phase, path, color, width, opacity, facing=None):
        # On a sphere facing is exactly Z. Insert the shared endpoint before
        # switching pen: omitting the first hidden sample can leave a gap.
        q = np.asarray(path)
        z = np.array(q[:, 2] if facing is None else facing)
        z[np.abs(z) < 1.e-9] = 0
        front = z >= 0
        start, first = 1, q[0]
        for i in np.flatnonzero(front[1:] != front[:-1]) + 1:
            cut = q[i-1] + (q[i] - q[i-1]) * z[i-1] / (z[i-1] - z[i])
            self.edge(phase, np.vstack((first, q[start:i], cut)), color, width, opacity, front[i-1])
            start, first = i, cut
        self.edge(phase, np.vstack((first, q[start:])), color, width, opacity, front[-1])


def _head_box(p):
    # The front datum is the chin plane, not the tip of the nose.
    extents = ((-185., 185.), (p.y + p.top, p.y + p.chin), (-p.radius, p.datum))
    corners = np.array(list(product(*extents))) @ p.axes
    half = max(264., np.abs(corners[:, :2]).max() + 14)
    for edge in range(4):
        across = np.array(((1, 0), (0, 1), (-1, 0), (0, -1))[edge])
        inward = np.array([-across[1], across[0]])
        first = -half * (inward + across)
        p.line(0, [first, first + 2 * half * across], PAPER, 1., .53)
        for index in range(1, 16):
            at = first + index * half / 8 * across
            length = 16 if index == 8 else 9 if index % 2 == 0 else 4
            p.line(0, [at, at + length * inward], PAPER, .94, .67)
        if edge < 2:
            p.line(0, [-half * across, half * across], PAPER, .85, .38, (9, 6))

    # A convex box edge is solid iff one of its two incident faces is visible.
    normals = np.array(list(product((-1, 1), repeat=3))) * p.axes[:, 2]
    for axis, bit in enumerate((4, 2, 1)):
        for i in range(8):
            if i & bit:
                continue
            adjacent = np.delete(normals[i], axis)
            p.edge(1, corners[[i, i + bit]], BOX, 1.1, .74, adjacent.max() > 1.e-9)


def _skull(p):
    t = np.linspace(0, 2 * np.pi, 161)
    r, cut = p.radius, 164.
    # Orthographic limb: Z=0; local X decides where the side planes trim it.
    limb = r * np.stack([np.cos(t), np.sin(t)], axis=1)
    p.arc(2, limb, CAP, 1.14, .72, cut - abs(limb @ p.axes[0, :2]))
    equator = np.stack([r * np.sin(t), 0 * t, r * np.cos(t)], axis=1)
    p.arc(2, equator @ p.axes, CAP, .88, .44)
    radius = np.sqrt(r ** 2 - cut ** 2)
    for s in (-1, 1):
        rim = np.stack([np.full_like(t, s * cut), -radius * np.cos(t), radius * np.sin(t)], axis=1)
        turned = rim @ p.axes
        if p.axes[0, 2] == 0.:
            # The cut plane is edge-on: its two arcs project to one diameter.
            p.line(2, turned[[0, len(t) // 2]], CAP, 1.15, .8)
        else:
            facing = np.maximum(turned[:, 2], r * s * p.axes[0, 2])
            p.arc(2, turned, CAP, 1.15, .8, facing)


def _profile(p):
    # Keep the theoretical meridian distinct from the forehead and lower face.
    r = p.radius
    t = np.linspace(-np.pi / 2, np.pi / 2, 97)
    p.arc(3, np.stack([0 * t, r * np.sin(t), r * np.cos(t)], axis=1) @ p.axes, AXIS, 1., .44)
    crown = p.middle(p.top + (-102 - p.top) * np.linspace(0, 1, 55) ** 2)
    bridge = p.middle(np.linspace(-102, -18, 32))
    jaw = p.middle(np.linspace(-18,p.chin,120))
    for stroke in (crown, bridge, jaw):
        p.arc(3, stroke, AXIS, 1.4, .85)
    for point in (crown[-1], bridge[-1], p.middle(40), p.middle(90), jaw[-1]):
        datum = point - (point @ p.axes[2] - p.datum) * p.axes[2]
        p.line(3, [datum, point], AXIS, 1., .63, (3, 2))
        p.line(3, [point - 4 * p.axes[0], point + 4 * p.axes[0]], AXIS, 1.7, .9)


def _orbits(p):
    for v in (-102, -37, 0, 34):
        main = v in (-102, 0)
        arc = p.latitude(np.linspace(-162, 162, 121), v)
        p.arc(4, arc, AXIS if v == -102 else ORBIT, 1.33 if main else .97, .73 if main else .47)
    for s in (-1, 1):
        for x, _ in (p.inner, p.outer):
            p.arc(4, p.latitude(s * x, np.linspace(-45, 43, 31)), ORBIT, 1.05, .63)
        p.arc(4, p.latitude(s * 88, np.linspace(-6, 6, 5)), ORBIT, 1.6, .92)
    # Facets are guides, not eyelids. Sample every side in unturned band space.
    socket = [p.inner, (63, -33), (88, -37), (121, -29), p.outer,
              (141, 10), (123, 27), (88, 34), (57, 24), p.inner]
    for s in (-1, 1):
        for a, b in zip(socket, socket[1:]):
            u, v = np.linspace(a, b, 10).T
            p.arc(5, p.eye(s * u, v), ORBIT, 1.53, .94)
        for x, v in (p.inner, p.outer):
            t = np.linspace(0, 2 * np.pi, 21)
            p.arc(5, p.eye(s * (x + 2.2 * np.cos(t)), v + 2.2 * np.sin(t)), AXIS, 1.5, 1.)


def _planes(p):
    # Clockwise on the +X half, reversed on the -X half. Only the boundaries
    # between planes are drawn; socket and midline edges are already inked.
    patches = ('brow crest inner root', 'crest temple outer inner', 'root inner in_base wing',
               'in_base out_base cheek wing', 'out_base outer ridge cheek',
               'outer temple ear ridge', 'ridge ear jaw', 'cheek ridge jaw turn',
               'cheek turn chin lip', 'wing cheek lip', 'root wing tip', 'tip wing base',
               'base wing lip mouth', 'mouth lip chin')
    existing = {'root brow', 'outer inner', 'inner in_base', 'in_base out_base', 'out_base outer',
                'tip root', 'base tip', 'mouth base', 'chin mouth'}
    for s in (-1, 1):
        def at(x, v, z):
            return np.array([s * x, p.y + v, z]) @ p.axes

        nodes = dict(brow=p.middle(-102), crest=p.eye(s * 106, -112),
                     root=p.middle(-18), inner=p.eye(s * p.inner[0], p.inner[1]), in_base=p.eye(s * 57, 24),
                     out_base=p.eye(s * 123, 27), outer=p.eye(s * p.outer[0], p.outer[1]), temple=at(181, -43, 35),
                     ear=at(164, 23, -10), ridge=at(171, 37, 69), cheek=at(112, 62, 143),
                     jaw=at(126, 85, 68), turn=at(75, 117, 122), chin=p.middle(p.chin),
                     lip=at(24, 90, 179), wing=at(20, 44, 189), base=p.middle(52),
                     tip=p.middle(40), mouth=p.middle(90))
        edges = {}
        for patch in patches:
            polygon = patch.split()
            x, y = np.array([nodes[key][:2] for key in polygon]).T
            visible = s * (x @ np.roll(y, -1) - y @ np.roll(x, -1)) > 0
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                if a + ' ' + b in existing:
                    continue
                edge = (b, a) if (b, a) in edges else (a, b)
                edges.setdefault(edge, []).append(visible)
        for (a, b), sides in edges.items():
            silhouette = sum(sides) == 1
            p.edge(6, [nodes[a], nodes[b]], PLANE, 1.5 if silhouette else 1., .82, any(sides))
        # Ear insertion plane, not the final character-specific ear outline.
        t = np.linspace(0, 2 * np.pi, 73)
        rim = nodes['ear'] + np.stack([s * 10 * np.sin(t), -34 * np.cos(t),
                                       -27 * np.sin(t)], axis=1) @ p.axes
        normal = s * 27 * p.axes[0] + 10 * p.axes[2]
        p.edge(6, rim, CAP, 1.37, .84, normal[2] > 0)
        lip = nodes['lip']
        p.edge(6, [p.middle(83), lip, p.middle(97)], AXIS, 1.06, .88, lip[2] > 0)


def guides(band, D=176):
    """Return ordered pen records in drawing units relative to the cranium centre.

    Pass an anime-character-drawing ring.Band. The default landmarks describe
    Midolan; scale D, radius and eye height together to resize this template.
    Dashes describe construction lines, not the finished face's occlusion mask.
    """
    if D <= 0:
        raise ValueError('Pupil distance must be positive')
    p = _Pencil(band, D)
    if p.radius <= 164 or band.section <= 162 * p.k:
        raise ValueError('The side cut and orbital guides must fit the head')
    _head_box(p)
    _skull(p)
    _profile(p)
    _orbits(p)
    _planes(p)
    return list(p.marks.values())
