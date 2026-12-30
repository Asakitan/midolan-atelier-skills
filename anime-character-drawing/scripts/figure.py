"""Pose, limbs, hands and feet as form.py grids, plus the labelled contact sheet.

`side` is +1 for the limb at +x on the paper (the character's left) and -1 for the other one.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from form import Mark, Part, capped, joint, push_out, spline, sway, tube, turn, unit


@dataclass
class Pose:
    head: tuple = (0, 0, 0)          # yaw, pitch, roll relative to the chest
    chest: tuple = (0, 0, 0)         # relative to the hips
    view: tuple = (0, 0, 0)          # the whole figure towards the camera
    wrists: tuple = (None, None)     # (-x, +x) targets in chest space, None hangs
    elbows: tuple = (None, None)     # direction each elbow points to
    palms: tuple = (None, None)      # direction each palm faces
    points: tuple = (None, None)     # direction the fingers point, None follows the forearm
    curl: tuple = (18, 18)           # per hand: degrees or (index, middle, ring, little, thumb)


def rig(pose, neck, waist, hang, torso=None):
    """Anchors: body (hips), chest, head, hair. `hang` is the height range over which hair lets go of the head."""
    chest, head = joint(turn(*pose.chest), waist), joint(turn(*pose.head), neck)
    swing = sway(pose.head, (0, 0, 0), neck, *hang)
    rest = (lambda points: push_out(points, torso)) if torso is not None else (lambda points: points)
    return {'body': lambda points: np.asarray(points, float), 'chest': chest,
            'head': lambda points: chest(head(points)), 'hair': lambda points: chest(rest(swing(points)))}


def _direction(vector, fallback):
    vector = np.asarray(vector, float)
    length = np.hypot.reduce(vector)
    return vector / length if length else np.asarray(fallback, float)


def _perpendicular(axis, hint):
    normal = np.cross(axis, _direction(hint, (0, 0, 0)))
    if np.linalg.norm(normal) < 1e-9:
        basis = np.eye(3)[::-1]
        normal = np.cross(axis, basis[np.argmin(np.abs(basis @ axis))])
    return unit(np.cross(normal, axis))


def bend(root, target, upper, fore, hint):
    """Two-bone reach: returns the middle joint and the end that is actually reachable."""
    root, target = np.asarray(root, float), np.asarray(target, float)
    delta = target - root
    span = np.hypot.reduce(delta)
    if span == 0:
        direction = _direction(hint, (0, 1, 0))
        return root + direction * upper, root + direction * (upper - fore)
    axis = delta / span
    if span >= upper + fore:
        return root + axis * upper, root + axis * (upper + fore)
    if span <= abs(upper - fore):
        along = upper if upper >= fore else -upper
        return root + axis * along, root + axis * abs(upper - fore)
    along = .5 * (span + (upper - fore) * (upper + fore) / span)
    offset = np.sqrt(max(0., (upper - along) * (upper + along)))
    return root + axis * along + _perpendicular(axis, hint) * offset, target.copy()


def limb(points, table, up, rows=40, cols=20):
    """Tapered limb through its joints; `table` holds (fraction of length, width, thickness)."""
    points = np.asarray(points, float)
    middle = [(a + b) / 2 for a, b in zip(points, points[1:])]
    path = [points[0], *(p for pair in zip(middle, points[1:]) for p in pair)]
    spine = spline(path, rows)
    t, width, thick = spline(table, 80, arc=False).T
    want = np.linspace(0, 1, rows)
    return tube(spine, np.interp(want, t, width), np.interp(want, t, thick), up, cols)


def hand(name, wrist, along, palm, side, tone, shade, line, size=1., curl=18., spread=5., anchor='chest'):
    """Palm wedge; curl is a scalar or degrees for index, middle, ring, little, thumb."""
    along = _direction(along, (0, 1, 0))
    palm = _perpendicular(along, palm)
    thumb = side * np.cross(along, palm)
    curls = np.asarray(curl, float)
    if curls.ndim == 0:
        curls = np.full(5, curls)
    elif curls.shape != (5,):
        raise ValueError('curl must be a scalar or five values from index to thumb')
    wrist = np.asarray(wrist, float)
    group = f'hand{side}'

    def place(a, t, p=0.):
        return wrist + (along * a + thumb * t + palm * p) * size

    def part(grid, marks=()):
        return Part(name, grid, tone, shade, group, anchor, lit=.25, line=.85, marks=list(marks))
    body = tube([place(-14, 0), place(10, 0), place(38, 2), place(66, 1), place(82, 0)], np.array([36, 38, 60, 64, 48]) * size,
                np.array([26, 26, 28, 24, 14]) * size, palm, 16)
    parts = [part(capped(body))]
    fat = np.array([1, 1.02, .98, .94, .9, .8, .62, .22])

    def finger(root, first, turns, lengths, width):
        angle, spot, path = 0., root, [root]
        for step, length in zip(turns, lengths):
            angle += np.radians(step)
            spot = spot + (first * np.cos(angle) + palm * np.sin(angle)) * length * size
            path.append(spot)
        spine = spline(path, len(fat), bias=1.5)
        across = unit(np.cross(palm, first))
        edge = [Mark(spine + s * across * (fat * width * size / 2)[:, None], line, 1.7, (.1, .9, 1, .9)) for s in (-1, 1)]
        return part(capped(tube(spine, fat * width * size, fat * width * .92 * size, palm, 12)), edge)
    fingers = ((23, 68, .92), (8, 73, 1.), (-8, 71, .95), (-22, 64, .78))
    for (offset, base, length), angle in zip(fingers, curls[:4]):
        first = unit(along + thumb * np.radians(spread) * offset / 14)
        parts.append(finger(place(base, offset), first, (angle * .8, angle, angle * .8), np.array([36, 27, 21]) * length, 15.5))
    first = unit(along * .8 + thumb * .62 + palm * .28)
    parts.append(finger(place(20, 22, 3), first, (0, curls[4] * .6, curls[4] * .5), (32, 25, 19), 17))
    return parts


def foot(name, ankle, toe, tone, shade, group, length=235, width=104, height=84, anchor='body'):
    """Use toe's horizontal heading; the sole rests at ankle.y + height."""
    ankle = np.asarray(ankle, float)
    heading = _direction((toe[0], 0, toe[2]), (0, 0, 1))
    shape = [(-.27, .34, .3), (-.2, .74, .92), (0, .8, 1.12), (.12, .8, 1.04),
             (.42, 1., .72), (.66, .8, .46), (.735, .3, .22)]
    distance, breadth, depth = spline(shape, 26, arc=False).T
    spine = ankle + heading * (distance * length)[:, None]
    grid = tube(spine, breadth * width, depth * height, (0, -1, 0), 20, 2.4)
    grid[:, :, 1] += (height * (1 - depth / 2))[:, None]
    return Part(name, capped(grid), tone, shade, group, anchor, lit=.35)


def contact(frames, columns, width, ink='#544659', paper='#faf9fb'):
    """Labelled sheet of (image, label) pairs."""
    height = round(width * frames[0][0].height / frames[0][0].width)
    board = Image.new('RGB', (width * columns, (height + 40) * -(-len(frames) // columns)), paper)
    pen = ImageDraw.Draw(board)
    for index, (frame, label) in enumerate(frames):
        left, top = index % columns * width, index // columns * (height + 40)
        board.paste(frame.resize((width, height), Image.Resampling.LANCZOS), (left, top))
        pen.text((left + width // 2, top + height + 18), label, fill=ink, anchor='mm', font_size=18)
    return board
