"""Characters as posed volumes: loft every part, resolve occlusion once, then ink the visible edges.

Frame: x right, y down, z towards the viewer, origin at the skull centre. Angles in degrees.
"""
import os
import tempfile
from dataclasses import dataclass, field, replace

os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(tempfile.gettempdir(), 'anime-form'))

import cv2
import numpy as np
from numba import njit
from PIL import Image

from ink import color, stamp


# ---------------------------------------------------------------- curves and pose

def turn(yaw=0, pitch=0, roll=0):
    """Matrix with the same convention as ring.Band: right turn, nod and clockwise lean are positive."""
    (sa, sb, sc), (ca, cb, cc) = np.sin(np.radians([yaw, pitch, roll])), np.cos(np.radians([yaw, pitch, roll]))
    return (np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cb, sb], [0, -sb, cb]])
            @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]))


def joint(matrix, pivot=(0, 0, 0), shift=(0, 0, 0)):
    pivot, shift = np.asarray(pivot, float), np.asarray(shift, float)
    return lambda points: (np.asarray(points, float) - pivot) @ np.asarray(matrix).T + pivot + shift


def sway(head, body, pivot, top, bottom):
    """Hair follows the head above `top`, the body below `bottom`, and twists smoothly in between."""
    head, body, pivot = (np.asarray(v, float) for v in (head, body, pivot))

    def place(points):
        points = np.asarray(points, float)
        k = np.clip((points[..., 1] - top) / (bottom - top), 0, 1)
        k = (1 - k * k * (3 - 2 * k))[..., None]
        yaw, pitch, roll = np.moveaxis(np.radians(body + (head - body) * k), -1, 0)
        x, y, z = np.moveaxis(points - pivot, -1, 0)
        x, z = x * np.cos(yaw) + z * np.sin(yaw), z * np.cos(yaw) - x * np.sin(yaw)
        y, z = y * np.cos(pitch) + z * np.sin(pitch), z * np.cos(pitch) - y * np.sin(pitch)
        x, y = x * np.cos(roll) - y * np.sin(roll), x * np.sin(roll) + y * np.cos(roll)
        return np.stack((x, y, z), -1) + pivot
    return place


def spline(points, count, bias=1.0, arc=True):
    """Catmull-Rom through points of any dimension; bias > 1 crowds samples towards the end."""
    p = np.asarray(points, float)
    if len(p) == 2:
        p = np.array([p[0], (p[0] + p[1]) / 2, p[1]])
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, 25)[:-1, None]
    dense = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    dense = np.vstack(dense + [p[-2:-1]])
    along = np.linspace(0, 1, len(dense))
    if arc:
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense[:, :3], axis=0), axis=1))]
        along /= max(along[-1], 1e-9)
    want = 1 - (1 - np.linspace(0, 1, count)) ** bias
    return np.stack([np.interp(want, along, column) for column in dense.T], -1)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- lofted grids (rows along, columns around, last column = first)

def tube(spine, width, thick, up, cols=14, power=2.0, bow=0.):
    """Loft an oval section along a spine. `up` is where the broad side looks.

    One vector is carried along the path, so flicked tips never collapse; one vector per row is used as given.
    Positive `bow` bends both edges inward by `bow` times the local half-width.
    """
    spine, up = np.asarray(spine, float), np.asarray(up, float)
    tangent = unit(np.gradient(spine, axis=0))
    normals = np.empty_like(tangent)
    hints = np.broadcast_to(up, tangent.shape)
    for row, direction in enumerate(tangent):
        hint = hints[row] if up.ndim == 2 or not row else normals[row - 1]
        normal = hint - direction * (hint @ direction)
        if np.linalg.norm(normal) < 1e-9:
            if row and up.ndim == 2:
                previous = normals[row - 1]
                normal = previous - direction * (previous @ direction)
            if np.linalg.norm(normal) < 1e-9:
                axis = np.eye(3)[np.argmin(np.abs(direction))]
                normal = axis - direction * (axis @ direction)
        normals[row] = unit(normal)
    across = np.cross(tangent, normals)
    a = np.linspace(0, 2 * np.pi, cols + 1)
    c, s = (np.sign(f) * np.abs(f) ** (2 / power) for f in (np.cos(a), np.sin(a)))
    width, thick = (np.broadcast_to(np.asarray(v, float), len(spine)) for v in (width, thick))
    height = (thick[:, None] * s - width[:, None] * bow * c ** 2) / 2
    return spine[:, None] + c[None, :, None] * (across * width[:, None] / 2)[:, None] + normals[:, None] * height[..., None]


def lock(points, width, thick, up=None, rows=24, cols=12, root=.45, belly=.42, tip=2.0, bias=1.2, bow=0.):
    """One hair clump: root sunk into the mass, widest at `belly`, long arc outside and short hook inside.

    Without `up` the clump lies flat on the head: it looks away from the skull centre all the way down.
    """
    spine = spline(points, rows, bias)
    if up is None:
        up = unit(spine * np.where(spine[:, 1:2] < 0, 1, [1, 0, 1]))
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
    t /= t[-1]
    k = np.where(t < belly, root + (1 - root) * np.sin(t / belly * np.pi / 2), 1 - (np.maximum(t - belly, 0) / (1 - belly)) ** tip)
    k = np.maximum(k, .012)
    return tube(spine, width * k, thick * (.35 * k + .65 * k * k), up, cols, 1.8, bow=bow)


def aside(points, sight, least=50, moved=3):
    """Draughtsman's cheat: swing a flicked tip sideways until it leaves the line of sight by `least` degrees.

    `sight` points at the camera in the space of the clump. Without it a tip aimed at the viewer reads as a roof tile.
    """
    points = np.array(points, float)
    pivot = points[-moved - 1]
    right, ahead = unit((sight[2], 0, -sight[0])), unit((sight[0], 0, sight[2]))
    reach = points[-1] - pivot
    side, depth = reach @ right, reach @ ahead
    now = np.degrees(np.arctan2(abs(side), abs(depth)))
    if now >= least:
        return points
    turned = np.radians(least - now) * np.sign(side or 1) * np.sign(depth or 1)
    rest = points[-moved:] - pivot
    s, d = rest @ right, rest @ ahead
    points[-moved:] = pivot + np.outer(s * np.cos(turned) + d * np.sin(turned), right) + np.outer(d * np.cos(turned) - s * np.sin(turned), ahead)
    points[-moved:, 1] = pivot[1] + rest[:, 1]
    return points


def rings(table, rows=40, cols=48, power=2.0, arc=True):
    """Stack of horizontal sections: (y, half width, front z, back z). Column 0 is the middle of the back."""
    y, half, front, back = spline(table, rows, arc=arc).T
    a = np.linspace(-np.pi, np.pi, cols + 1)
    s, c = (np.sign(f) * np.abs(f) ** (2 / power) for f in (np.sin(a), np.cos(a)))
    return np.stack((np.maximum(half, .5)[:, None] * s, np.repeat(y[:, None], cols + 1, 1),
                     ((front + back) / 2)[:, None] + ((front - back) / 2)[:, None] * c), -1)


def sheet(net, thick, centre=(0, 0, 0), rows=30, cols=26, thin=.25):
    """Curved panel through a control net (rows x columns x 3), given thickness on the side facing `centre`."""
    net = np.asarray(net, float)
    face = np.stack([spline(net[:, j], rows, arc=False) for j in range(net.shape[1])], 1)
    face = np.stack([spline(row, cols, arc=False) for row in face])
    normal = unit(np.cross(np.gradient(face, axis=1), np.gradient(face, axis=0)))
    if ((face - np.asarray(centre, float)) * normal).sum() < 0:
        normal = -normal
    edge = np.minimum(np.linspace(0, 1, cols), np.linspace(1, 0, cols)) * 5
    depth = thick * np.clip(thin + edge, 0, 1)[None, :, None]
    inner = (face - normal * depth)[:, ::-1]
    return np.concatenate((face, inner, face[:, :1]), 1)


def capped(grid, start=True, end=True):
    parts = [grid]
    if start:
        parts.insert(0, np.repeat(grid[:1].mean(1, keepdims=True), grid.shape[1], 1))
    if end:
        parts.append(np.repeat(grid[-1:].mean(1, keepdims=True), grid.shape[1], 1))
    return np.concatenate(parts)


def at(grid, u, v):
    """Points on a grid by section angle u and length v, both 0..1. Use it to attach marks and trims."""
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    rows, cols = grid.shape[0] - 1, grid.shape[1] - 1
    r, c = np.clip(v, 0, 1) * rows, (u % 1.0000001) * cols
    i, j = np.minimum(r.astype(int), rows - 1), np.minimum(c.astype(int), cols - 1)
    a, b = (r - i)[..., None], (c - j)[..., None]
    return (grid[i, j] * (1 - a) * (1 - b) + grid[i + 1, j] * a * (1 - b) + grid[i, j + 1] * (1 - a) * b + grid[i + 1, j + 1] * a * b)


def skin(table, x, y, lift=0.):
    """Front of a rings() table at (x, y), raised by `lift`: buttons, frills, decals and facial marks sit here."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    rows = np.asarray(table, float).T
    half, front, back = (np.interp(y, rows[0], v) for v in rows[1:])
    k = np.sqrt(np.maximum(0, 1 - (x / np.maximum(half, 1)) ** 2))
    return np.stack((x, y, (front + back) / 2 + (front - back) / 2 * k + lift), -1)


def ripple(grid, count, depth, drop=0., start=0., phase=0., cusp=False):
    """Pleats, scallops and ruffles: `count` waves around the section, growing from `start` to the hem."""
    rows, cols = grid.shape[:2]
    v = np.clip((np.linspace(0, 1, rows) - start) / (1 - start), 0, 1)[:, None]
    a = np.linspace(0, 2 * np.pi, cols)[None] * count + phase
    wave = 2 * np.abs(np.cos(a / 2)) - 1 if cusp else np.cos(a)
    centre = grid[:, :-1].mean(1, keepdims=True)
    along = unit(np.gradient(centre, axis=0))
    return centre + (grid - centre) * (1 + depth * v * wave)[..., None] + along * (drop * v * wave)[..., None]


def drape(table, azimuth, start, stop, width, out=90, rise=40, end=None, lift=10, sag=.8, face=None, **shape):
    """Hair clump running down a rings() table at `azimuth` (0 front, 90 at +x, 180 back) with a flicked tip.

    `end` is the azimuth of the tip, `out` and `rise` how far it leaves the mass, `sag` where the flick begins.
    `face` is where the broad side looks: clumps at the sides turn it forward, or they vanish edge-on from the front.
    """
    rows = np.asarray(table, float).T
    end = azimuth if end is None else end
    face = 180 - (180 - azimuth) * 1.6 if face is None else face

    def wall(degrees, y, off):
        half, front, back = (np.interp(y, rows[0], v) for v in rows[1:])
        a = np.radians(degrees)
        return np.array([(half + off) * np.sin(a), y, (front + back) / 2 + ((front - back) / 2 + off) * np.cos(a)])
    steps = np.array([0, .35, .7, 1]) * sag
    path = [wall(azimuth + (end - azimuth) * s * s * .5, start + (stop - start) * s, lift * min(1, s * 4)) for s in steps]
    path += [wall(azimuth + (end - azimuth) * .72, stop, lift + out * .42), wall(end, stop - rise, lift + out)]
    a = np.radians(face)
    return lock(path, width, shape.pop('thick', width * .34), (np.sin(a), -.05, np.cos(a)), **shape)


def push_out(points, table, gap=6):
    """Move points outside a stack of oval sections, for hair resting on shoulders, back or skirt."""
    points = np.array(points, float)
    y, half, front, back = np.asarray(table, float).T
    inside = (points[..., 1] > y[0]) & (points[..., 1] < y[-1])
    w, f, b = (np.interp(points[..., 1], y, v) for v in (half, front, back))
    mid, deep = (f + b) / 2, (f - b) / 2
    r = np.hypot(points[..., 0] / (w + gap), (points[..., 2] - mid) / (deep + gap))
    k = np.where(inside & (r < 1), 1 / np.maximum(r, .2), 1)
    points[..., 0] *= k
    points[..., 2] = mid + (points[..., 2] - mid) * k
    return points


# ---------------------------------------------------------------- parts

@dataclass
class Mark:
    """A drawn line that lives on a part: creases, strand lines, seams, stripes."""
    points: np.ndarray
    tone: str
    width: float = 2.2
    pressure: tuple = (.15, 1, .8, .1)
    on: tuple = ()


@dataclass
class Part:
    name: str
    grid: np.ndarray
    tone: str
    shade: str
    group: str
    anchor: str = 'body'
    inner: str = None          # colour of the inside, for open cloth
    dark: bool = False         # dark next to dark is separated by a light line
    lit: float = 0.0           # raise to keep more of the part in light
    flat: bool = False         # faceted shading
    paint: object = None       # paint(u, v, lit, points) -> rgb array or None
    shadow: tuple = None       # (slope x, slope y, reach): short shadow received from parts in front
    merge: tuple = (5., 34.)   # depth step where a seam inside the same group starts to show and is full
    line: float = 1.0
    marks: list = field(default_factory=list)

    def mirrored(self):
        flip = np.array([-1., 1., 1.])
        paint = self.paint and (lambda u, v, lit, points, inner=self.paint: inner(1 - u, v, lit, points * flip))
        return replace(self, name=self.name + "'", grid=(self.grid * flip)[:, ::-1], paint=paint,
                       marks=[replace(m, points=np.asarray(m.points) * flip) for m in self.marks])


def both(*parts):
    return [p for part in parts for p in (part, part.mirrored())]


# ---------------------------------------------------------------- rasteriser

@njit(cache=True)
def _raster(tri, x, y, z, depth, which, one, two, inv_w=None):
    high, wide = depth.shape
    for t in range(len(tri)):
        i, j, k = tri[t]
        area = (x[j] - x[i]) * (y[k] - y[i]) - (x[k] - x[i]) * (y[j] - y[i])
        if abs(area) < 1e-7:
            continue
        left, right = int(max(0, np.floor(min(x[i], x[j], x[k])))), int(min(wide - 1, np.ceil(max(x[i], x[j], x[k]))))
        top, bottom = int(max(0, np.floor(min(y[i], y[j], y[k])))), int(min(high - 1, np.ceil(max(y[i], y[j], y[k]))))
        for row in range(top, bottom + 1):
            for col in range(left, right + 1):
                px, py = col + .5 - x[i], row + .5 - y[i]
                a = (px * (y[k] - y[i]) - (x[k] - x[i]) * py) / area
                b = ((x[j] - x[i]) * py - px * (y[j] - y[i])) / area
                if a < 0 or b < 0 or a + b > 1:
                    continue
                if inv_w is not None:
                    total = (1 - a - b) * inv_w[i] + a * inv_w[j] + b * inv_w[k]
                    a, b = a * inv_w[j] / total, b * inv_w[k] / total
                here = z[i] + a * (z[j] - z[i]) + b * (z[k] - z[i])
                if here > depth[row, col]:
                    depth[row, col], which[row, col], one[row, col], two[row, col] = here, t, a, b


@njit(cache=True)
def _resolve(which, one, two, tri, normal, face, back, owner, flat, uv, light, region, lit, us, vs):
    for row in range(which.shape[0]):
        for col in range(which.shape[1]):
            t = which[row, col]
            if t < 0:
                continue
            i, j, k = tri[t]
            a, b = one[row, col], two[row, col]
            c = 1 - a - b
            part = owner[t]
            region[row, col] = part * 2 + 1 + back[t]
            if flat[part]:
                n0, n1, n2 = face[t]
            else:
                n0 = c * normal[i, 0] + a * normal[j, 0] + b * normal[k, 0]
                n1 = c * normal[i, 1] + a * normal[j, 1] + b * normal[k, 1]
                n2 = c * normal[i, 2] + a * normal[j, 2] + b * normal[k, 2]
            size = max(1e-9, np.sqrt(n0 * n0 + n1 * n1 + n2 * n2))
            value = (n0 * light[0] + n1 * light[1] + n2 * light[2]) / size
            lit[row, col] = -value if back[t] else value
            us[row, col] = c * uv[i, 0] + a * uv[j, 0] + b * uv[k, 0]
            vs[row, col] = c * uv[i, 1] + a * uv[j, 1] + b * uv[k, 1]


@njit(cache=True)
def _shadow(depth, region, slope, group, scale, out):
    high, wide = depth.shape
    for row in range(high):
        for col in range(wide):
            r = region[row, col]
            if r == 0 or slope[r, 2] <= 0:
                continue
            base = depth[row, col]
            step = 0.
            while step < slope[r, 2]:
                step += 3.
                y, x = int(row + step * slope[r, 1] * scale), int(col + step * slope[r, 0] * scale)
                if y < 0 or x < 0 or y >= high or x >= wide:
                    break
                other = region[y, x]
                if other and group[other] != group[r] and base + step + 4 < depth[y, x] < base + step + 150:
                    out[row, col] = 1
                    break


@njit(cache=True)
def _boxes(region, count):
    box = np.zeros((count, 5), np.int64)
    box[:, 0], box[:, 1] = 1 << 30, 1 << 30
    for row in range(region.shape[0]):
        for col in range(region.shape[1]):
            b = box[region[row, col]]
            b[0], b[1] = min(b[0], row), min(b[1], col)
            b[2], b[3] = max(b[2], row), max(b[3], col)
            b[4] += 1
    return box


def _blur(values, sigma, closed):
    size = max(1, int(sigma * 3))
    kernel = np.exp(-.5 * (np.arange(-size, size + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    values = np.asarray(values, float)
    flat = values.reshape(len(values), -1)
    if closed:
        reps = size // len(flat) + 1
        padded = np.vstack([np.tile(flat, (reps, 1))[-size:], flat, np.tile(flat, (reps, 1))[:size]])
    else:
        # odd reflection pins both ends of an open stroke
        size_in = min(size, len(flat) - 1)
        head = 2 * flat[0] - flat[size_in:0:-1]
        tail = 2 * flat[-1] - flat[-2:-size_in - 2:-1]
        padded = np.vstack([np.repeat(head[:1], size - size_in, 0), head, flat, tail, np.repeat(tail[-1:], size - size_in, 0)])
    return np.stack([np.convolve(c, kernel, 'valid') for c in padded.T], -1).reshape(values.shape)


class Cel:
    """One drawing. Order: add parts, colour(), face and decal fills, trace(), marks and lines over hair, image()."""

    def __init__(self, size, origin, scale=3, paper='faf9fb', light=(-.22, -.62, .75), view=None, lens=None,
                 line='241c2b', soft='5d4d6d', pale='cbbad8', width=2.7):
        self.size, self.origin, self.scale = size, np.asarray(origin, float), scale
        self.high, self.wide = size[1] * scale, size[0] * scale
        self.light, self.view, self.lens = unit(light), view, lens
        self.line, self.soft, self.pale, self.width = line, soft, pale, width
        self.canvas = np.empty((self.high, self.wide, 3), np.float32)
        self.canvas[:] = color(paper)
        self.ink = np.zeros((self.high, self.wide), np.float32)
        self.tones = np.zeros((self.high, self.wide, 3), np.uint8)
        self.parts = []

    # -- geometry
    def see(self, points):
        """Posed points -> camera space."""
        points = np.asarray(points, float)
        return self.view(points) if self.view else points

    def _lens_distance(self, points):
        return np.maximum(self.lens - points[..., 2], self.lens * .1)

    def screen(self, points):
        """Camera space -> pixel positions."""
        k = self.scale if self.lens is None else self.scale * self.lens / self._lens_distance(points)
        return points[..., :2] * np.asarray(k)[..., None] + self.origin * self.scale

    def build(self, parts, place):
        self.parts, self.place = parts, place
        tri, vert, norm, uv, owner, face, back = [], [], [], [], [], [], []
        start = 0
        for index, part in enumerate(parts):
            grid = self.see(place[part.anchor](part.grid))
            rows, cols = grid.shape[:2]
            ring = np.concatenate((grid[:, -2:-1], grid, grid[:, 1:2]), 1)
            n = np.cross(ring[:, 2:] - ring[:, :-2], np.gradient(grid, axis=0))
            weak = np.linalg.norm(n, axis=-1) < 1e-6
            n = unit(n)
            for r in (0, rows - 1):
                if weak[r].any():
                    other = n[1 if r == 0 else rows - 2].mean(0)
                    n[r][weak[r]] = unit(other + 1e-9)
            outward = grid - grid[:, :-1].mean(1, keepdims=True)
            if (n * outward).sum() < 0:
                n = -n
            a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel() + start
            t = np.vstack((np.stack((a, a + 1, a + cols), 1), np.stack((a + 1, a + cols + 1, a + cols), 1)))
            points, normals = grid.reshape(-1, 3), n.reshape(-1, 3)
            corner = points[t - start]
            g = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
            g *= np.sign((g * normals[t - start].sum(1)).sum(1) + 1e-12)[:, None]
            tri.append(t), vert.append(points), norm.append(normals), face.append(unit(g))
            away = g[:, 2] < 0 if self.lens is None else (g * ([0, 0, self.lens] - corner[:, 0])).sum(1) < 0
            back.append(away & (part.inner is not None))
            uv.append(np.stack(np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows)), -1).reshape(-1, 2))
            owner.append(np.full(len(t), index))
            start += rows * cols
        tri, vert = np.vstack(tri).astype(np.int64), np.vstack(vert)
        flat = np.array([p.flat for p in parts])
        xy = self.screen(vert)
        shape = self.high, self.wide
        self.depth = np.full(shape, -1e9, np.float32)
        which, one, two = np.full(shape, -1, np.int32), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        inv_w = None if self.lens is None else 1. / self._lens_distance(vert)
        _raster(tri, xy[:, 0], xy[:, 1], vert[:, 2], self.depth, which, one, two, inv_w)
        self.region = np.zeros(shape, np.int32)
        self.lit, self.u, self.v = (np.zeros(shape, np.float32) for _ in range(3))
        _resolve(which, one, two, tri, np.vstack(norm), np.vstack(face), np.concatenate(back).astype(np.int64), np.concatenate(owner),
                 flat, np.vstack(uv), self.light, self.region, self.lit, self.u, self.v)
        names = sorted({p.group for p in parts})
        self.group = np.array([-1] + [names.index(p.group) for p in parts for _ in range(2)])
        self.box = _boxes(self.region, 2 * len(parts) + 1)
        return self

    def lut(self, on):
        """Region table for part names or groups; an empty `on` allows everything."""
        if not on:
            return np.ones(2 * len(self.parts) + 1, np.uint8)
        table = np.zeros(2 * len(self.parts) + 1, np.uint8)
        for i, part in enumerate(self.parts):
            if part.group in on or part.name.rstrip("'") in on:
                table[2 * i + 1] = 1
        return table

    # -- colour
    def colour(self):
        count = 2 * len(self.parts) + 1
        slope = np.zeros((count, 3))
        for i, part in enumerate(self.parts):
            if part.shadow:
                slope[2 * i + 1:2 * i + 3] = part.shadow
        cast = np.zeros(self.region.shape, np.uint8)
        _shadow(self.depth, self.region, slope, self.group, float(self.scale), cast)
        for i, part in enumerate(self.parts):
            for side in (0, 1):
                top, left, bottom, right, area = self.box[2 * i + 1 + side]
                if not area:
                    continue
                roi = np.s_[top:bottom + 1, left:right + 1]
                mask = self.region[roi] == 2 * i + 1 + side
                if side:
                    self.canvas[roi][mask] = color(part.inner)
                    continue
                bright = (self.lit[roi][mask] > -part.lit) & (cast[roi][mask] == 0)
                tones = np.where(bright[:, None], np.float32(color(part.tone)), np.float32(color(part.shade)))
                if part.paint:
                    u, v = self.u[roi][mask], self.v[roi][mask]
                    painted = part.paint(u, v, bright, at(part.grid, u, v))
                    if painted is not None:
                        tones = painted
                self.canvas[roi][mask] = tones
        return self

    def fill(self, points, tone, on=(), clip=(), alpha=1.0, tolerance=None, lift=False):
        """Flat shape in camera space, limited to parts in `on` and to other shapes in `clip`."""
        if len(points) < 3:
            return
        pixel = self.screen(points)
        left, top = np.maximum(np.floor(pixel.min(0)).astype(int) - 1, 0)
        right, bottom = np.minimum(np.ceil(pixel.max(0)).astype(int) + 2, (self.wide, self.high))
        if right <= left or bottom <= top:
            return
        roi = np.s_[top:bottom, left:right]
        mask = self.lut(on)[self.region[roi]].astype(np.uint8)
        for shape in (pixel, *(self.screen(c) for c in clip)):
            if len(shape) < 3:
                return
            stencil = np.zeros(mask.shape, np.uint8)
            cv2.fillPoly(stencil, [np.rint((shape - (left, top)) * 16).astype(np.int32)], 1, shift=4)
            mask &= stencil
        if tolerance is not None:
            plane = np.linalg.lstsq(np.column_stack((pixel - pixel.mean(0), np.ones(len(pixel)))), points[:, 2], rcond=None)[0]
            rows, cols = np.mgrid[top:bottom, left:right]
            z = plane[0] * (cols - pixel[:, 0].mean()) + plane[1] * (rows - pixel[:, 1].mean()) + plane[2]
            mask &= (self.depth[roi] < z + tolerance).astype(np.uint8)
        area = self.canvas[roi]
        area[mask > 0] = area[mask > 0] * (1 - alpha) + np.float32(color(tone)) * alpha
        if lift:
            self.ink[roi][mask > 0] = 0

    def decal(self, anchor, points, tone, on, edge=None, width=1.8):
        """Closed mark given in the space of a part: buttons, crosses, badges."""
        points = self.see(self.place[anchor](points))
        self.fill(points, tone, on, tolerance=16)
        if edge:
            self.stroke(np.vstack((points, points[:1])), edge, width, (1, 1), on, 16)

    def wash(self, centre, across, down, tone, alpha, on=()):
        """Soft blush: centre and two half axes in camera space."""
        c = self.screen(np.array([centre, centre + across, centre + down]))
        basis = np.stack((c[1] - c[0], c[2] - c[0]), 1)
        if abs(np.linalg.det(basis)) < 4:
            return
        reach = np.abs(basis).sum(1)
        left, top = np.maximum((c[0] - reach).astype(int), 0)
        right, bottom = np.minimum((c[0] + reach).astype(int) + 1, (self.wide, self.high))
        if right <= left or bottom <= top:
            return
        roi = np.s_[top:bottom, left:right]
        rows, cols = np.mgrid[top:bottom, left:right]
        s, t = np.einsum('ij,jkl->ikl', np.linalg.inv(basis), np.stack((cols - c[0, 0], rows - c[0, 1])))
        k = alpha * np.maximum(0, 1 - s * s - t * t) ** 1.4 * self.lut(on)[self.region[roi]]
        self.canvas[roi] += (np.float32(color(tone)) - self.canvas[roi]) * k[..., None].astype(np.float32)

    # -- line
    def pen(self, pixel, radius, tone, on=()):
        stamp(self.ink, self.tones, self.region, self.lut(on), np.asarray(pixel, float), np.asarray(radius, float),
              np.array(color(tone), np.uint8))

    def stroke(self, points, tone=None, width=2.4, pressure=(.2, 1, .85, .15), on=(), tolerance=9, hidden=False):
        """Pressure line in camera space; stretches behind other parts are lifted off the paper."""
        points = np.asarray(points, float)
        if len(points) < 2:
            return
        pixel = self.screen(points)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pixel, axis=0), axis=1))]
        if length[-1] < 2:
            return
        want = np.linspace(0, length[-1], int(length[-1]) + 2)
        pixel = np.stack([np.interp(want, length, c) for c in pixel.T], 1)
        z = np.interp(want, length, points[:, 2])
        force = np.interp(want / length[-1], np.linspace(0, 1, len(pressure)), pressure)
        seen = np.ones(len(z), bool)
        if not hidden:
            col, row = np.clip(pixel.astype(int), 0, (self.wide - 1, self.high - 1)).T
            seen = z > self.depth[row, col] - tolerance
        edges = np.flatnonzero(np.diff(np.r_[0, seen.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < min(9 * self.scale, .6 * len(z)):
                continue
            ends = np.minimum(np.arange(b - a) if a else np.inf, np.arange(b - a)[::-1] if b < len(z) else np.inf)
            self.pen(pixel[a:b], force[a:b] * np.minimum(1, ends / (7 * self.scale)) * width * self.scale / 2, tone or self.line, on)

    def trace(self):
        """Every visible border is drawn once, by the part in front. Pressure follows the depth step."""
        region = np.pad(self.region, 1, mode='edge')
        depth = np.pad(self.depth, 1, mode='edge')
        around = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)])
        for r in np.flatnonzero(self.box[:, 4] > 12 * self.scale ** 2):
            if r == 0:
                continue
            part = self.parts[(r - 1) // 2]
            top, left, bottom, right, _ = self.box[r]
            mask = np.pad((self.region[top:bottom + 1, left:right + 1] == r).astype(np.uint8), 1)
            for chain in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                if len(chain) < 7 * self.scale:
                    continue
                chain = chain[:, 0] + (left - 1, top - 1)
                rows, cols = chain[:, 1] + 1, chain[:, 0] + 1
                near = region[rows[:, None] + around[:, 0], cols[:, None] + around[:, 1]]
                behind = depth[rows[:, None] + around[:, 0], cols[:, None] + around[:, 1]]
                gap = np.where(near != r, depth[rows, cols][:, None] - behind, -1e12)
                best = gap.argmax(1)
                pick = np.arange(len(chain))
                gap, other = gap[pick, best], near[pick, best]
                same = self.group[other] == self.group[r]
                low, high = part.merge
                step = np.clip((gap - low) / (high - low), 0, 1)
                force = np.where(other == 0, 1.12, np.where(same, step * step * (3 - 2 * step) * .92, 1.0))
                force = np.where((gap > 0) | ((np.abs(gap) < 1.5) & (r > other)), force, 0)
                force = _blur(force, 1.6 * self.scale, True)
                on = force > .12
                if not on.any():
                    continue
                night = np.array([False] + [p.dark for p in self.parts for _ in range(2)])
                tone = self.pale if part.dark and night[other[on]].mean() > .6 else self.line
                self._runs(chain, force, on, part, tone)
        for part in self.parts:
            for mark in part.marks:
                self.stroke(self.see(self.place[part.anchor](mark.points)), mark.tone, mark.width, mark.pressure,
                            mark.on or (part.name.rstrip("'"),), 14)
        return self

    def _runs(self, chain, force, on, part, tone):
        base = self.width * self.scale / 2 * part.line
        if on.all():
            self.pen(_blur(chain, .9 * self.scale, True) + .5, force * base, tone)
            return
        start = np.flatnonzero(~on)[0]
        chain, force, on = np.roll(chain, -start, 0), np.roll(force, -start), np.roll(on, -start)
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 4 * self.scale:
                self.pen(_blur(chain[a:b], .9 * self.scale, False) + .5, force[a:b] * base * (.8 if tone == self.pale else 1), tone)

    def image(self):
        k = self.ink[..., None]
        full = self.canvas * (1 - k) + self.tones * k
        return Image.fromarray(np.clip(cv2.resize(full, self.size, interpolation=cv2.INTER_AREA) + .5, 0, 255).astype(np.uint8))
