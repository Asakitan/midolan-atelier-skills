"""Head and face for any character: one frontal eye master, drawn on the skull band at any angle.

Head space is form.py space: origin at the skull centre, x right, y down, z out of the face.
Eye masters use (across from the midline, below the eye line) for the eye on the +x side.
"""
from dataclasses import dataclass, field

import numpy as np

from form import rings, skin, unit
from ring import Band, clip_front, iris_basis


@dataclass
class Layer:
    """One brush shape of the eye. `follow`: lid | low | skin | iris (iris points are relative to its centre)."""
    points: np.ndarray
    tone: str = None
    edge: str = None
    width: float = 2.2
    pressure: tuple = (1, 1)
    follow: str = 'lid'
    over: tuple = ()        # hair parts this layer may be drawn on
    closed: bool = True     # keep it when the eye is shut
    open: bool = False      # leave the line between the last and the first point undrawn


@dataclass
class Eye:
    middle: tuple           # neutral pupil
    upper: np.ndarray       # lid edges, inner corner -> outer corner
    lower: np.ndarray
    layers: list
    white: str = None
    socket: float = 13.     # eyeball centre to iris plane
    wrap: float = .45       # legacy argument; ignored by planar projection
    rest: float = .65       # where the lids meet, 0 upper edge .. 1 lower edge
    slide: float = 0.       # legacy argument; ignored by spherical projection

    def lids(self, points, amount, follow):
        points = np.array(points, float)
        if follow not in ('lid', 'low') or amount == 1:
            return points
        inner, outer = self.upper[[0, -1]]
        span = outer[0] - inner[0]
        phase = np.clip((points[:, 0] - inner[0]) / span, 0, 1)
        centre = self.middle[1] + (self.rest - .5) * np.ptp(np.r_[self.upper[:, 1], self.lower[:, 1]])
        meet = centre + (outer[1] - inner[1]) * (phase - .5) + .08 * span * (2 * phase - 1) ** 2
        edge = self.upper if follow == 'lid' else self.lower
        if np.array_equal(points, edge):
            base = points[:, 1]
        else:
            order = np.argsort(edge[:, 0])
            base = np.interp(points[:, 0], edge[order, 0], edge[order, 1])
        points[:, 1] += (1 - amount) * (meet - base)
        return points


@dataclass
class Mouth:
    """`curve` > 0 smiles. `gape` is the opening height; `teeth` and `tongue` are fractions of it."""
    y: float
    half: float = 8.
    curve: float = 0.
    gape: float = 0.
    tilt: float = 0.
    round: float = .5       # 1 pulls the corners in towards an O
    teeth: float = 0.
    tongue: float = .35
    width: float = 2.6


@dataclass
class Look:
    """Expression and gaze. `gaze`: 'camera', 'ahead', ('at', x, y, z) in camera space, ('shift', dx, dy) on paper."""
    open: tuple = (1., 1.)       # (-x eye, +x eye)
    brow: tuple = (0., 0.)       # lift, inner-end drop
    mouth: Mouth = None
    gaze: object = 'camera'
    blush: float = .3


def head(table, nose=(100, 26, 12), rows=70, cols=112):
    """Loft the skull and jaw from (y, half width, front z, back z); add a nose (height, reach, half width)."""
    grid = rings(table, rows, cols)
    y, reach, half = nose
    x, height, z = np.moveaxis(grid, -1, 0)
    rise = np.where(height < y, np.exp(-((height - y) / 34) ** 2), np.exp(-((height - y) / 15) ** 2))
    grid[..., 2] += reach * np.exp(-(x / half) ** 2) * rise * (z > 0)
    return grid


@dataclass
class Face:
    table: list
    eye: Eye
    eye_y: float
    radius: float
    mouth: Mouth
    brow: np.ndarray = None
    brow_over: tuple = ()      # Legacy positional slot only; never grants access to hair.
    brow_width: float = 2.4
    cheek: tuple = (98, 116, 40, 27)     # across, y, half width, half height
    line: str = '241c2b'
    inside: str = '7d2c3c'
    part: str = 'face'
    blush_tone: str = 'ff9eac'
    under: str = 'eec3d0'                # underside of the jaw, seen when the head tips back
    jaw_from: float = .55                # height on the table, 0 crown .. 1 chin, where the jaw edge starts

    def skin(self, x, y):
        """Point on the front of the head loft."""
        return skin(self.table, x, y)

    def facing(self, x, y):
        """How far the head loft turns towards the camera at a point: 1 straight on, below 0 hidden."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        rows = np.asarray(self.table, float).T
        w, f, b = (np.interp(y, rows[0], v) for v in rows[1:])
        depth = self.skin(x, y)[..., 2] - (f + b) / 2
        normal = unit(np.stack((x / w ** 2, np.zeros_like(x), depth / ((f - b) / 2) ** 2), -1))
        return normal @ np.array([self.right[2], self.down[2], self.ahead[2]])

    def bind(self, cel):
        """Resolve the head frame without drawing any pixels."""
        self.cel = cel
        self.cam = lambda points: cel.see(cel.place['head'](points))
        self.centre = self.cam(np.zeros(3))
        axes = self.cam(np.eye(3)) - self.centre
        self.right, self.down, self.ahead = unit(axes)
        self.near = -1 if self.right[2] <= 0 else 1
        self.band = Band(self.radius, self.eye_y)

    def draw(self, cel, look):
        """Call after colour(), then over() after trace()."""
        self.bind(cel)
        for side in (-1, 1):
            self._blush(side, look)
        self._jaw()
        self._mouth(look.mouth or self.mouth)
        for side in (-self.near, self.near):
            self._eye(side, look)
            if self.brow is not None:
                self._brow(side, look)

    def over(self, look):
        """Only eye layers with an explicit overlap, never eyebrows."""
        for side in (-self.near, self.near):
            self._eye(side, look, True)

    def on_band(self, side, points):
        return self.cam(self.band.project(np.asarray(points, float) * [side, 1]))

    def front(self, points):
        return clip_front(points - self.centre) + self.centre

    def _socket(self, side, points):
        return self.on_band(side, points)

    def _visibility(self, points):
        horizontal = unit(np.array([self.down[1], -self.down[0]]))
        span = np.ptp(points[:, :2] @ horizontal)
        ratio = np.clip(span / (.24 * np.ptp(self.eye.upper[:, 0])), 0, 1)
        return ratio ** 2 * (3 - 2 * ratio)

    def iris(self, side, look):
        """Iris centre, normal, local offset and zero skull wrap for a planar iris."""
        neutral = self.on_band(side, [self.eye.middle])[0]
        gaze = look.gaze
        if isinstance(gaze, tuple) and gaze[0] == 'shift':
            move = np.array([gaze[1], gaze[2], 0.])
            normal = np.array([0., 0., 1.])
        else:
            pivot = neutral - self.eye.socket * self.ahead
            if isinstance(gaze, str):
                normal = {'camera': np.array([0., 0., 1.]), 'ahead': self.ahead}[gaze]
            else:
                direction = np.asarray(gaze[1:]) - pivot
                if np.linalg.norm(direction) < 1e-9:
                    raise ValueError('Gaze target coincides with an eye centre')
                normal = unit(direction)
            move = self.eye.socket * (normal - self.ahead)
        left, right = self._socket(side, self.eye.middle + np.array([[-.5, 0], [.5, 0]]))
        basis = np.column_stack((right - left, self.down))[:2]
        offset = np.linalg.pinv(basis, rcond=.05) @ move[:2]
        return neutral + move, normal, offset, 0.

    def _iris_axes(self, side, normal, wrap):
        across, down = iris_basis(normal, self.down)
        return across * side, down

    def _eye(self, side, look, over=False):
        eye, cel = self.eye, self.cel
        amount = np.clip((look.open[side > 0] - .05) / .95, 0, 1)
        upper, lower = eye.lids(eye.upper, amount, 'lid'), eye.lids(eye.lower, amount, 'low')
        socket = self._socket(side, np.vstack((upper, lower[::-1])))
        opening = self.front(socket)
        if len(opening) < 3:
            return
        visible = self._visibility(opening)
        aperture = visible * min(1., amount * 6)
        if eye.white and aperture and not over:
            cel.fill(opening, eye.white, (self.part,), alpha=aperture)
        if aperture:
            centre, normal, _, wrap = self.iris(side, look)
            across, below = self._iris_axes(side, normal, wrap)
        for layer in eye.layers:
            alpha = aperture if layer.follow == 'iris' or not layer.closed else visible
            if bool(layer.over) != over or not alpha:
                continue
            points = np.asarray(layer.points, float)
            clip = ()
            if layer.follow == 'iris':
                points = centre + points[:, :1] * across + points[:, 1:] * below
                clip = (opening,)
            elif layer.follow == 'skin':
                points = self.on_band(side, points)
                alpha *= np.clip((points[:, 2].mean() - self.centre[2]) / (.3 * self.radius), 0, 1)
            else:
                points = self._socket(side, eye.lids(points, amount, layer.follow))
            points = self.front(points)
            if len(points) < 3:
                continue
            on = (self.part, *layer.over)
            if layer.tone:
                cel.fill(points, layer.tone, on, clip, alpha=alpha, lift=over)
            if layer.edge:
                line = points if layer.open else np.vstack((points, points[:1]))
                cel.stroke(line, layer.edge, layer.width * alpha, layer.pressure, on, 40, hidden=bool(layer.over))

    def _brow(self, side, look):
        lift, drop = look.brow
        points = np.array(self.brow, float)
        t = (points[:, 0] - points[0, 0]) / np.ptp(points[:, 0])
        points[:, 1] += drop * (1 - t) - lift
        points = self.on_band(side, points)
        points = points[points[:, 2] > self.centre[2]]
        if len(points) >= 2:
            width = self.brow_width * self._visibility(points)
            # Keep even short gaps between locks: clip every dab by visible
            # skin, not by the coarse centreline depth/run-length test.
            self.cel.stroke(points, self.line, width, (.35, 1, .9, .2), (self.part,), hidden=True)

    def _blush(self, side, look):
        x, y, wide, high = self.cheek
        c, r, d = self.cam(self.skin([side * x, side * (x + wide * .5), side * x], [y, y, y + high]))
        if look.blush and c[2] > self.centre[2] + 20:
            self.cel.wash(c, (r - c) * 2, d - c, self.blush_tone, look.blush, (self.part,))

    def _jaw(self):
        """Head tipped back: the widest line of the jaw turns inside the outline and the plane below it goes dark."""
        if self.down[2] < .1:
            return
        y, half, front, back = np.asarray(self.table, float).T
        level = np.linspace(y[0] + (y[-1] - y[0]) * self.jaw_from, y[-1], 60)
        half, middle = np.interp(level, y, half), np.interp(level, y, (front + back) / 2)
        middle = middle + np.interp(level, level[[0, -1]], [0, .5]) * (np.interp(level, y, front) - middle)
        edge = np.vstack((np.stack((-half, level, middle), 1), np.stack((half, level, middle), 1)[::-1]))
        edge = self.cam(edge)
        self.cel.fill(np.vstack((edge, edge[-1:] + self.down * 260, edge[:1] + self.down * 260)), self.under, (self.part,))
        self.cel.stroke(edge, self.line, 2.4, (.1, 1, 1, 1, .1), (self.part,), 14)

    def _mouth(self, mouth):
        cel, on = self.cel, (self.part,)
        half = mouth.half * (1 - .35 * mouth.round * min(1, mouth.gape / max(mouth.half, 1)))
        rows = np.asarray(self.table, float).T
        width, front, back = (np.interp(mouth.y, rows[0], row) for row in rows[1:])
        turn = self.right[2]
        forward = width * self.ahead[2]
        horizon = width * forward / max(np.hypot(forward, .5 * (front - back) * turn), 1e-9)
        if half <= 0 or horizon <= -half:
            return
        end = min(1., horizon / half)
        t = np.linspace(-1 if self.near < 0 else -end, end if self.near < 0 else 1, 81)

        def lip(phase, height):
            surface = self.skin(half * phase, height)
            inset = 3 + half * (.45 + .8 * turn * phase + .35 * max(0., end))
            surface[:, 2] += 3 * (1 - turn ** 2) - turn ** 2 * inset
            return self.cam(surface)

        upper = mouth.y - mouth.curve * t * t + mouth.tilt * t - mouth.gape * .3 * np.sqrt(1 - t * t) * mouth.round
        if mouth.gape < 1:
            cel.stroke(lip(t, upper), self.line, mouth.width, (.55, 1, .55), on, hidden=True)
            return
        lower = mouth.y - mouth.curve * t * t + mouth.tilt * t + mouth.gape * (1 - .3 * mouth.round) * np.sqrt(1 - t * t)
        phase = np.r_[t, t[::-1]]
        shape = lip(phase, np.r_[upper, lower[::-1]])
        cel.fill(shape, self.inside, on)
        if mouth.tongue:
            top = lower - (lower - upper).max() * mouth.tongue * np.sqrt(1 - t * t)
            cel.fill(lip(phase * .8, np.r_[top, lower[::-1] + 3]), 'd9737f', on, (shape,))
        if mouth.teeth:
            low = upper + mouth.gape * mouth.teeth
            cel.fill(lip(phase, np.r_[upper - 2, low[::-1]]), 'fffdfd', on, (shape,))
        cel.stroke(np.vstack((shape, shape[:1])), self.line, mouth.width * .85, (1, 1), on, hidden=True)
