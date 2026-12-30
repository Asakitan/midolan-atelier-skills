"""Garment surfaces in form's y-down frame, from (y, half, front, back) sections."""

import numpy as np

from form import rings, ripple, sheet, spline


def pleated(table, count, depth, drop, start=0., phase=0., cusp=False):
    """Grow folds along the loft's arc length, with the back seam at u=0."""
    sections = np.asarray(table, float)
    long = sections[-1, 0] - sections[0, 0] > 500
    cols = max(48, 16 * count)
    base = rings(sections, rows=60 if long else 30, cols=cols)
    grid = ripple(base, count, depth, drop, start, phase, cusp)
    if long:
        # Interpolate a broad bias between quarters, leaving the local waves intact.
        quarter = cols // 4
        offsets = base[-1, ::quarter, 1] - grid[-1, ::quarter, 1]
        offsets[1::2] -= 60
        sector = np.arange(cols) // quarter
        blend = np.sin(np.linspace(0, 2 * np.pi, cols + 1)[:-1]) ** 2
        blend = np.where(sector % 2, 1 - blend, blend)
        bias = offsets[sector] * (1 - blend) + offsets[sector + 1] * blend
        along = np.clip((np.linspace(0, 1, len(grid)) - start) / (1 - start), 0, 1)
        grid[:, :-1, 1] += along[:, None] ** 2 * bias
    grid[:, -1] = grid[:, 0]
    return grid


def collar(table):
    """Right half of a turned collar, from the neckline to the free edge, front to back."""
    height, half, front, back = spline(table, 128).T
    span = height[-1] - height[0]
    around = np.linspace(0, 1, 25)
    across = np.linspace(0, 1, 9)[:, None]
    rear = -.24 + .32 * across
    fall = (.42 + .23 * across) * (1 - around) ** 2
    level = height[0] + span * (rear + fall)
    width, near, far = (np.interp(level, height, values) for values in (half, front, back))
    ease = span * (.14 + .08 * across)
    opening = .03 + .0435 * across
    angle = np.pi * (opening + (1 - opening) * around)
    lateral = (width + ease) * np.sin(angle)
    forward = (near + far) / 2 + ((near - far) / 2 + ease) * np.cos(angle)
    net = np.stack((lateral, level, forward), axis=-1)
    centre = (0, height[0], (front[0] + back[0]) / 2)
    grid = sheet(net, .04 * span, centre, rows=18, cols=40)
    grid[:, 39:41, 0] = 0
    return grid
