"""Long hair in skull space, grown from (y, half width, front, back) sections."""

import numpy as np

import form
from ink import color


def _ease(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def falls(table, paint, mass_paint, hair, lilac, fine, *, tiers=3) -> list[form.Part]:
    """Return a continuous back and mirrored fans. Tiers counts curls per fan."""
    if tiers < 1:
        raise ValueError('tiers must be positive')
    levels, widths, fronts, backs = np.asarray(table, float).T
    top = levels[0]
    height = levels[-1] - top
    breadth = widths.max()
    depth = (fronts - backs).max()
    base, shade = (np.float32(color(tone)) for tone in (hair, lilac))

    def section(level):
        return tuple(np.interp(level, levels, column) for column in (widths, fronts, backs))

    def chevrons(tones, points):
        offset = np.abs(points[:, 0]) / breadth
        drop = (points[:, 1] - top) / height
        _, front, back = section(points[:, 1])
        rear = points[:, 2] < (front + back) / 2
        for start, end, span in ((.07, .50, .19), (.35, .72, .39), (.66, 1.02, .32)):
            phase = (drop - start) / (end - start)
            fold = 1 - phase ** 2 - offset / span
            tones[rear & (phase > 0) & (fold > 0) & (fold < .92 * phase ** 2)] = shade
        return tones

    def mantle(across, along, lit, points):
        drop = (points[:, 1] - top) / height
        span = .068 * np.sin(np.pi * np.clip(drop, 0, 1))
        inside = np.abs(across - .5) < span
        tones = np.broadcast_to(base, (len(points), 3)).copy()
        if inside.any():
            inner = .5 + .25 * (across[inside] - .5) / span[inside]
            tones[inside] = mass_paint(inner, along[inside], lit[inside], points[inside])
        return chevrons(tones, points)

    def lock_paint(across, along, lit, points):
        tones = paint(across, along, lit, points) if paint else None
        if tones is None:
            tones = np.where(lit[:, None], base, shade)
        return chevrons(tones, points)

    mass = form.rings(table, 80, 80)
    taper = _ease(((mass[:, :, 1] - top) / height - .84) / .16)
    mass[:, :, 1] += .035 * height * taper
    mass[:, :, 2] -= .15 * depth * taper
    mass[-1] = mass[-1, :-1].mean(axis=0)
    parts = [form.Part('mass', mass, hair, lilac, 'hair', 'hair', paint=mantle)]

    travel = np.linspace(0, 1, 42)
    bend = np.minimum(travel / .74, 1)
    fall = 1 - (1 - bend) ** 1.55
    curl = np.maximum((travel - .74) / .26, 0) ** 2
    release = _ease((travel - .32) / .68)
    fullness = 1 - np.abs((travel - .50) * 2) ** 2.6
    fullness += .2 * (1 - _ease(travel / .45)) * (1 - fullness)

    def pair(horizontal, vertical, forward, width, normal):
        spine = np.column_stack((horizontal, vertical, forward))
        radius = breadth * width * fullness
        grid = form.tube(spine, radius, radius * (.22 + .19 * fullness), normal, cols=16, power=1.8)
        stroke = form.at(grid, .22, np.linspace(.16, .82, 26))
        part = form.Part('fall', grid, hair, lilac, 'hair', 'hair', lit=.35, paint=lock_paint,
                         merge=(5, 30), marks=[form.Mark(stroke, fine, 1.8)])
        parts.extend(form.both(part))

    def arc(root, tip, rise):
        return top + height * (root + (tip + rise - root) * fall - rise * curl)

    grades = np.linspace(0, 1, tiers) if tiers > 1 else (.5,)
    for grade in grades:
        swell = grade * (1 - grade)
        vertical = arc(.07 + .07 * grade ** 2, .317 + .064 * grade + .09 * grade ** 2, .019 + .036 * grade + .044 * swell)
        half, front, back = section(vertical)
        reach = breadth * (1.185 + .42 * grade + .44 * swell)
        horizontal = half * (.73 + .40 * bend) + (reach - half * 1.13) * travel ** 2
        forward = (front + back) / 2 - depth * (.18 + .24 * grade) * (1 - release)
        forward += depth * (.43 + .37 * grade + .48 * swell) * travel ** 3
        pair(horizontal, vertical, forward, .26 + .22 * grade + .24 * swell, (.32, 0, 1))

        vertical = arc(.01 + .22 * grade ** 2, .395 + .125 * grade + .12 * grade ** 2, .034 + .011 * grade)
        half, front, back = section(vertical)
        horizontal = half * (.50 - .16 * release) + breadth * (.25 - .14 * grade) * travel ** 3
        reach = backs.min() - depth * (.48 * grade + .095 * grade ** 2)
        forward = back + depth * (.22 - .28 * bend) * (1 - travel ** 3) + (reach - back) * travel ** 3
        pair(horizontal, vertical, forward, .42 + .09 * grade, (1, 0, -.24))

        vertical = arc(.23 + .23 * grade, .67 + .27 * grade + .073 * swell, -.055 - .022 * grade)
        half, front, back = section(vertical)
        hip = section(vertical[0] + .73 * (vertical[-1] - vertical[0]))[0]
        horizontal = half * (.52 + .48 * bend) * (1 - release)
        horizontal += release * (hip + breadth * (.19 + .49 * swell)) + breadth * .23 * np.sin(np.pi * release)
        horizontal -= breadth * .22 * travel ** 6
        forward = (front + back) / 2 + depth * (1.02 * travel ** 3 - .31 * (1 - release))
        pair(horizontal, vertical, forward, .50 + .06 * grade, (.65, 0, .76))

    for grade in np.linspace(0, 1, tiers + 1):
        vertical = arc(.11 + .37 * grade, .405 + .46 * grade, .026)
        half, front, back = section(vertical)
        horizontal = half * (.61 + .44 * bend) + breadth * .035 * curl
        forward = (front + back) / 2 + depth * (.12 + .69 * travel ** 3)
        pair(horizontal, vertical, forward, .33 + .14 * grade, (1, 0, .42))

    vertical = top + height * (1.012 - .472 * (1 - travel) ** 1.45)
    half, _, back = section(vertical)
    horizontal = half * .60 + breadth * (.16 * release + .54 * travel ** 8)
    forward = back - depth * .14 * np.sin(np.pi * travel)
    pair(horizontal, vertical, forward, .49, (0, 0, -1))
    return parts
