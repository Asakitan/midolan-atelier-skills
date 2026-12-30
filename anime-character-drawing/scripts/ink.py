"""Deterministic sampled brush paths. Colours are RGB, in drawing order."""
import cv2
import numpy as np
from numba import njit
from PIL import Image


def color(value):
    return tuple(bytes.fromhex(value.strip('#')))


@njit(cache=True)
def stamp(ink, tones, region, allowed, pixel, radius, tone):
    """Lay round dabs along a path on the parts marked in `allowed`; later lines win where they are solid."""
    high, wide = ink.shape
    for i in range(len(pixel)):
        x, y, r = pixel[i, 0], pixel[i, 1], radius[i]
        if r < .15:
            continue
        for row in range(max(0, int(y - r - 1)), min(high, int(y + r + 2))):
            for col in range(max(0, int(x - r - 1)), min(wide, int(x + r + 2))):
                if not allowed[region[row, col]]:
                    continue
                cover = r + .5 - np.sqrt((col + .5 - x) ** 2 + (row + .5 - y) ** 2)
                if cover <= 0:
                    continue
                cover = min(1., cover)
                if cover > .5 or cover > ink[row, col]:
                    tones[row, col] = tone
                ink[row, col] = max(ink[row, col], cover)


def path(*controls):
    start = np.asarray(controls[0], float)
    chunks = [start[None, :]]
    for segment in controls[1:]:
        points = np.vstack([start, np.asarray(segment, float).reshape(-1, 2)])
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        fraction = np.linspace(0, 1, max(3, int(length / 2) + 1))[1:, None, None]
        work = points[None, :, :]
        while work.shape[1] > 1:
            work = work[:, :-1] * (1 - fraction) + work[:, 1:] * fraction
        chunks.append(work[:, 0])
        start = points[-1]
    return np.vstack(chunks)


def oval(horizontal, vertical, width, height):
    phase = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    return np.column_stack([horizontal + width * np.cos(phase), vertical + height * np.sin(phase)])


class Ink:
    def __init__(self, size, origin, scale=2, background='faf9fb'):
        self.image = np.full((size[1] * scale, size[0] * scale, 3), color(background), np.uint8)
        self.scale, self.origin, self.size = scale, np.array(origin), size
        self.rotation = np.eye(2)
        self.pivot = np.zeros(2)

    def turn(self, degrees, pivot):
        angle = np.radians(degrees)
        self.pivot = np.asarray(pivot)
        self.rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])

    def pixel(self, points):
        positions = (np.asarray(points)[..., :2] - self.pivot) @ self.rotation + self.pivot
        return np.rint((positions + self.origin) * self.scale).astype(np.int32)

    def fill(self, points, tone):
        if len(points) > 2:
            cv2.fillPoly(self.image, [self.pixel(points)], color(tone), lineType=cv2.LINE_AA)

    def stroke(self, points, tone, width=2.5, pressure=(.22, 1, .88, .16)):
        points = np.asarray(points)[:, :2]
        if len(points) < 2:
            return
        delta = np.diff(points, axis=0)
        arc = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
        if arc[-1] < .001:
            return
        weight = np.interp(arc / arc[-1], np.linspace(0, 1, len(pressure)), pressure)
        tangent = np.gradient(points, axis=0)
        normal = tangent[:, ::-1] * [-1., 1.]
        normal /= np.maximum(1e-9, np.linalg.norm(normal, axis=1)[:, None])
        offset = normal * (weight * width * .5)[:, None]
        self.fill(np.vstack([points + offset, (points - offset)[::-1]]), tone)

    def shape(self, points, tone, edge='332637', width=2.5):
        self.fill(points, tone)
        if edge and len(points) > 2:
            cv2.polylines(self.image, [self.pixel(points)], True, color(edge), max(1, round(self.scale * width)), cv2.LINE_AA)

    def wash(self, center, radii, tone, opacity):
        horizontal, vertical = self.pixel(center)
        radius_x, radius_y = np.rint(np.array(radii) * self.scale).astype(int)
        left, top = max(0, horizontal-radius_x), max(0, vertical-radius_y)
        right, bottom = min(self.image.shape[1], horizontal+radius_x), min(self.image.shape[0], vertical+radius_y)
        if right <= left or bottom <= top:
            return
        rows, cols = np.ogrid[top:bottom, left:right]
        distance = ((cols-horizontal)/radius_x)**2 + ((rows-vertical)/radius_y)**2
        alpha = opacity * np.maximum(0, 1-distance)[..., None]**1.7
        region = self.image[top:bottom, left:right]
        region[:] = region * (1-alpha) + alpha * color(tone)

    def render(self):
        return Image.fromarray(cv2.resize(self.image, self.size, interpolation=cv2.INTER_AREA))


def intersect(subject, boundary):
    """Clip filled strokes to a convex boundary before applying the brush transform."""
    if len(subject) < 3 or len(boundary) < 3:
        return []
    hull = cv2.convexHull(np.ascontiguousarray(np.asarray(boundary)[:, :2], np.float32))
    patch = cv2.convexHull(np.ascontiguousarray(np.asarray(subject)[:, :2], np.float32))
    area, clipped = cv2.intersectConvexConvex(patch, hull)
    return clipped[:, 0] if area > 0 else []
