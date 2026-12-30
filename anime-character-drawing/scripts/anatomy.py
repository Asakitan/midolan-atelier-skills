"""Canonical anatomy in interpupillary units. No camera or drawing operations."""
from dataclasses import dataclass

import numpy as np

from form import capped, lock, tube, unit


def ease(amount):
    amount = np.clip(amount, 0., 1.)
    return amount ** 2 * (3 - 2 * amount)


def aperture(centre, width, inner, outer, arch, opening, samples=81):
    phase = np.linspace(0., np.pi, samples)
    ratio = (1 - np.cos(phase)) / 2
    across = centre + width * (ratio - .5)
    top = inner + (outer - inner) * ratio - 4 * arch * ratio * (1 - ratio)
    return np.column_stack((across, top)), np.column_stack((across, top + opening * np.sin(phase)))


@dataclass(frozen=True)
class Cranium:
    distance: float
    half: float
    crown: float
    chin: float
    front: float
    rear: float
    chin_depth: float
    taper: float = 3.65

    def sections(self, count=49):
        if min(self.distance, self.half, self.crown, self.chin, self.front, self.rear, self.taper) <= 0:
            raise ValueError('Positive skull dimensions required')
        level = np.linspace(-1., 1., count)
        upper = np.maximum(-level, 0.)
        jaw = np.maximum(level, 0.)
        dome = np.sqrt(np.maximum(1 - upper ** 2, 0))
        width = self.half * dome * (1 - .16 * jaw ** 2 - .84 * jaw ** self.taper)
        front = self.front * dome + (self.chin_depth - self.front) * jaw ** 7
        back = -self.rear * dome + (self.chin_depth + self.rear) * jaw ** 3.6
        height = self.chin * jaw - self.crown * upper
        return self.distance * np.column_stack((height, np.maximum(width, .002), front + .002, back - .002))

    def fringe(self, count, span, depth, root_y, hem_y, sweep=1.23):
        if count < 2:
            raise ValueError('A fringe needs at least two locks')
        travel = np.linspace(0., 1., 36)
        for index, angle in enumerate(np.linspace(-sweep, sweep, count)):
            offset = np.sin(index * 2.4)
            azimuth = angle * (.16 + .84 * np.sin(travel * np.pi / 2)) + .025 * offset * travel
            height = root_y + (hem_y - root_y + .042 * angle ** 2 + .014 * offset) * travel
            radius = depth * (.65 + .38 * np.sin(travel * np.pi * .62) - .03 * travel ** 6)
            spine = np.column_stack((span * np.sin(azimuth), height, radius * np.cos(azimuth)))
            tangent_speed = np.hypot(span * np.cos(azimuth), radius * np.sin(azimuth))
            width = tangent_speed * (2 * sweep / (count - 1)) * (.24 + .84 * np.sin(travel * 1.9))
            normals = unit(np.column_stack((radius * np.sin(azimuth), -.2 * (1 - travel), span * np.cos(azimuth))))
            yield self.distance * capped(tube(spine, width, .04 + .048 * travel, normals, 16))

    def sidelock(self, radius, end_x, end_y, root_z, temple_z, end_z, width, crest=.22):
        travel = np.linspace(0., 1., 34)
        turn = travel * np.pi / 2
        hook = ease((travel - .68) / .32)
        across = .035 + (radius - .035) * np.sin(np.minimum(1., travel / .68) * np.pi / 2) - (radius - end_x) * hook
        height = -1.32 + (end_y + 1.32) * np.sin(turn) ** 2 - crest * np.sin(np.pi * np.minimum(1., travel / .32))
        depth = root_z + (temple_z - root_z) * ease(travel / .65) + (end_z - temple_z) * hook
        spine = np.column_stack((across, height, depth))
        return self.distance * lock(spine, width, .28 * width, rows=48, cols=20, root=.22, belly=.48, tip=2.5, bow=.26)

    def flick(self, start, reach, drop, retreat, rise, width):
        travel = np.linspace(0., 1., 32)
        delta = np.column_stack((reach * travel ** 1.6, drop * (2 * travel - travel ** 2) - rise * travel ** 6,
                                 -retreat * travel ** 1.45))
        return self.distance * lock(delta + start, width, .42 * width, (.65, .05, .76), rows=36, cols=16, root=.38, tip=2.3)

    def horn(self, base, length, lift, flare, radius, facets=8):
        travel = np.linspace(0., 1., 25)
        arc = 1 - (1 - travel) ** 5
        height = -lift * (arc + .085 * np.sin(2 * np.pi * travel) + .2 * travel ** 10)
        across = flare * (.34 * arc + .66 * travel ** 3) + .10 * np.sin(2 * np.pi * travel)
        spine = base + np.column_stack((across, height, -length * travel))
        diameter = 2 * radius * (.55 + .45 * ease(travel / .24)) * (1 - travel ** 1.65) + .012
        return self.distance * capped(tube(spine, diameter, diameter * .9, (1, 0, 0), facets))

    def ear(self, base, reach, drop, retreat, width):
        travel = np.linspace(0., 1., 32)
        spine = base + np.column_stack((reach * travel, drop * travel ** 2, -retreat * travel))
        return self.distance * capped(tube(spine, width * (1 - travel ** 2) + .008,
                                           width * .25 * (1 - travel) + .008, (.55, -.12, .82), 20))
