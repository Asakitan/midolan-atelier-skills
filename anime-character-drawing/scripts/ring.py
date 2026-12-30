"""Orthographic drawing coordinates: right, down, towards viewer. Angles in degrees."""
from dataclasses import dataclass
from math import asin, cos, degrees, radians, sin, sqrt

import numpy as np


def estimate_turn(offset, radius):
    if radius <= 0 or abs(offset) > radius:
        raise ValueError('Midline outside eye-height section')
    return degrees(asin(offset / radius))


def flat_far(mirrored, inner, bottom, crossing, initial_width, near_width):
    if near_width <= 0:
        raise ValueError('Near eye must have positive width')
    scale = max(0, initial_width - abs(bottom - crossing)) / near_width
    result = np.array(mirrored, dtype=float, copy=True)
    result[..., 0] = inner + (result[..., 0] - inner) * scale
    return result if scale else result[:0]


def unit(vector):
    length = np.linalg.norm(vector)
    if length <= 1e-10:
        raise ValueError('Undefined direction')
    return vector / length


def iris_basis(normal, down):
    normal, down = unit(np.asarray(normal, float)), unit(np.asarray(down, float))
    if abs(down @ normal) > .999:
        down = np.eye(3)[np.argmin(np.abs(normal))]
    across = unit(np.cross(down, normal))
    return across, np.cross(normal, across)


def clip_front(points):
    """Clip one closed patch to the camera-facing hemisphere."""
    result = []
    previous = points[-1]
    for current in points:
        if (previous[2] >= 0) != (current[2] >= 0):
            result.append(previous + (current - previous) * previous[2] / (previous[2] - current[2]))
        if current[2] >= 0:
            result.append(current)
        previous = current
    return np.asarray(result).reshape(-1, 3)


@dataclass(frozen=True)
class Band:
    radius: float
    eye_y: float
    yaw: float = 0
    pitch: float = 0
    roll: float = 0

    def __post_init__(self):
        if self.radius <= abs(self.eye_y):
            raise ValueError('Eye line must cross the sphere')

    @property
    def section(self):
        return sqrt(self.radius ** 2 - self.eye_y ** 2)

    def tilt(self, points):
        angle = radians(self.roll)
        across, down, depth = np.moveaxis(np.asarray(points), -1, 0)
        return np.stack((across * cos(angle) - down * sin(angle),
                         across * sin(angle) + down * cos(angle), depth), axis=-1)

    def latitude(self, longitude, height):
        longitude, height = np.broadcast_arrays(longitude, height)
        if np.any(np.abs(height) > self.radius):
            raise ValueError('Latitude outside sphere')
        local = longitude + radians(self.yaw)
        pitch = radians(self.pitch)
        radius = np.sqrt(self.radius ** 2 - height ** 2)
        depth = radius * np.cos(local)
        return self.tilt(np.stack((radius * np.sin(local), height * cos(pitch) + depth * sin(pitch),
                                   depth * cos(pitch) - height * sin(pitch)), axis=-1))

    def project(self, samples):
        across, vertical = np.moveaxis(np.asarray(samples, dtype=float), -1, 0)
        if np.any(np.abs(across) > self.section):
            raise ValueError('Stroke outside eye-height section')
        return self.latitude(np.arcsin(across / self.section), self.eye_y + vertical)

    @property
    def forward(self):
        return self.latitude(0, 0) / self.radius

    def iris(self, anchor, distance, target=None, shift=None):
        """Return centre and plane basis in the same observation frame as project()."""
        if target is not None and shift is not None:
            raise ValueError('Select a common target OR a screen offset')
        neutral = self.project(anchor)
        center = neutral - distance * self.forward
        normal = np.array([0., 0., 1.]) if target is None else unit(np.asarray(target) - center)
        position = center + distance * normal
        if shift is not None:
            position = neutral + np.array([*shift, 0.])
        return position, *iris_basis(normal, self.tilt([0., 1., 0.]))


def disc(plane, radii, count=96):
    position, across, vertical = plane
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)[:, None]
    return position + radii[0] * np.cos(angle) * across + radii[1] * np.sin(angle) * vertical
