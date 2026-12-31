"""Neutral head and separate iris planes in sheet units."""
import math
import sys
from pathlib import Path

import numpy as np

import body
from lowpoly import Shape, SCALE

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'anime-character-drawing' / 'scripts'))
from ring import Band

BAND = Band(205, 75)
RATIO = 57 / 176
EYE_HEIGHT = 688.
DEPTH = 1.
LENGTH = 13.
DISK = 34.
EYES = ('IrisLeft', 'IrisRight')


def sheet_point(point):
    horizontal, down, forward = point
    return np.array([RATIO * horizontal, DEPTH - RATIO * forward, EYE_HEIGHT - RATIO * (down - BAND.eye_y)])


def eye_centre(side):
    return sheet_point(BAND.project((side * 88, 0)) - LENGTH * BAND.forward)


def head():
    shape = Shape('Head')
    levels = sorted(set([row[0] for row in body.HEAD] + [681., 686., 691., 695., 700.]))
    rows = []
    for height in levels:
        width, front, back = body.table(body.HEAD, height)
        jaw = max(0., min(1., (688 - height) / 47.3))
        width = width * (1 - .05 * math.exp(-((height - 669) / 17) ** 2))
        front -= 6.5 * jaw ** 2
        rows.append((height + .22 * jaw, width, front, back))
    surface = body.rings(rows, 56, 2.12)
    for row in surface:
        for index, (horizontal, depth, height) in enumerate(row):
            if depth > -12 or not 641 < height < 731:
                continue
            lateral = abs(horizontal)
            nose = 6.2 * math.exp(-(lateral / 5.2) ** 2 - ((height - 678) / (8 if height > 678 else 3.2)) ** 2)
            cheek = 1.8 * math.exp(-((lateral - 33) / 16) ** 2 - ((height - 672) / 7.8) ** 2)
            lips = 1.25 * math.exp(-(lateral / 8) ** 2 - ((height - 659) / 4) ** 2)
            radius = math.hypot((lateral - 28.5) / 13, (height - 688) / 12.6)
            weight = math.exp(-.42 * radius ** 4)
            orbit = -52.1 + 1.16 * radius ** 2
            surface_depth = (depth - nose - cheek - lips) * (1 - weight) + orbit * weight
            surface_depth += 6.9 * math.exp(-((lateral - 40) / 10) ** 2 - ((height - 688) / 11) ** 4)
            row[index] = horizontal, surface_depth, height
    indexes = shape.grid(surface, 'skin')
    shape.ladder(indexes[0], 'skin')
    shape.ladder(indexes[-1], 'skin')
    shape.grid(body.rings([(616, 15, -18, 19), (636, 15, -18, 20), (656, 16, -20, 22)], 16), 'skin')
    return shape


def iris(side):
    shape = Shape(EYES[int(side > 0)])
    centre, across, down = BAND.iris((88 * side, 0), LENGTH)
    rows = []
    for height in np.linspace(-25.5, DISK - .15, 25):
        half = math.sqrt(DISK ** 2 - height ** 2)
        row = [sheet_point(centre + across * horizontal + down * height) for horizontal in np.linspace(-half, half, 9)]
        edge = row[-1] if side > 0 else row[0]
        arc = np.linspace(0, np.pi / 2, 6)[1:]
        rim = [edge + half / DISK * np.array([side * 1.1 * math.sin(angle), 10.4 * (1 - math.cos(angle)), 0]) for angle in arc]
        rows.append(row + rim if side > 0 else rim[::-1] + row)
    indexes = shape.grid(rows[::-1], 'black', close=False)
    boundary = 8 if side > 0 else 5
    shape.seams.extend((first[boundary], second[boundary]) for first, second in zip(indexes, indexes[1:]))
    return shape


def pivots(objects):
    from mathutils import Vector
    for obj in objects:
        if obj.name not in EYES:
            continue
        side = -1 if obj.name == EYES[0] else 1
        centre = Vector(eye_centre(side)) * SCALE
        for vertex in obj.data.vertices:
            vertex.co -= centre
        obj.location = centre
        obj['iris_distance'] = LENGTH * RATIO * SCALE
        obj['neutral_axis'] = [0., -1., 0.]


def pigment(paint):
    def skin_colour(colours, material, horizontal, depth, height, along, vertical):
        lateral = np.abs(horizontal)
        front = depth < -10
        colours[:] = paint.rgb('#fff5f2')
        shadow = ((height < 640) | ((height < 650) & (depth > -22)))
        colours[shadow] = paint.rgb('#e3b2c3')
        warmth = np.exp(-((lateral - 32) / 12) ** 2 - ((height - 672) / 8) ** 2) * front
        colours[:] += (paint.rgb('#ffb3bd') - colours) * (.49 * warmth[:, None])
        fade = np.clip((height - 698 + .001 * lateral ** 2) / 5, 0, 1) * front
        colours[:] += (paint.rgb('#e7bdcc') - colours) * fade[:, None]
        below = (EYE_HEIGHT - height) / RATIO
        section = np.sqrt(np.maximum(1., BAND.radius ** 2 - (BAND.eye_y + below) ** 2))
        master = lateral / RATIO * BAND.section / section
        phase = np.clip((master - 40) / 107, 0., 1.)
        rim = -21 + 8 * phase - 36 * phase * (1 - phase)
        upper = rim - 11 * (1 - phase ** 3)
        distance = np.maximum.reduce([upper - below, below - rim, 40 - master, master - 147])
        corner = np.hypot(master - 45, below + 26.9) - 5.3
        distance = np.where(master < 45, corner, distance)
        spike = np.maximum.reduce([np.abs(master - 92) - (below + 57) * .31, below + 34, -57 - below])
        signed = np.minimum(distance, spike)
        colours[front & (signed < 1.05)] = paint.INK
        colours[front & (signed < -.95)] = paint.WHITE
        colours[front & (signed < -.95) & (master < 55)] = paint.RED
        for across, offset in ((135, 27), (123, 32)):
            spot = sheet_point(BAND.project((across, offset)))
            colours[front & (np.hypot(lateral - spot[0], height - spot[2]) < .76)] = paint.INK
        mouth = EYE_HEIGHT - 90 * RATIO
        colours[front & (np.hypot(np.maximum(0., lateral - 2.1), height - mouth) < .44)] = paint.INK
        paint.eyebrow(colours, lateral, height, front)

    def eye_colour(colours, material, horizontal, depth, height, along, vertical):
        across = (np.abs(horizontal) - 28.5) / (RATIO * DISK)
        below = (EYE_HEIGHT - height) / (RATIO * DISK)
        radius = np.hypot(across, below)
        angle = np.arctan2(below, across)
        fibres = .76 + .12 * np.cos(angle * 43) + .12 * np.cos(angle * 79 + 2 * radius)
        value = np.clip((below + .25) * .8, 0, 1) * np.exp(-((radius - .74) / .23) ** 2) * fibres
        colours[:] = paint.rgb('#100d18') + value[:, None] * paint.rgb('#453150')
        colours[(radius > .94) | (radius < .36)] = paint.rgb('#090711')
        cross = (np.abs(across) < .042 * (1 - (below / .86) ** 6)) | (np.abs(below) < .042 * (1 - (across / .89) ** 6))
        colours[cross] = paint.WHITE
        colours[np.hypot(across + .45 * np.sign(horizontal), below + .40) < .065] = paint.rgb('#dbd5f2')
        rim = depth - sheet_point(BAND.project((88, 0)))[1]
        colours[rim > .03] = paint.rgb('#17121f')
        colours[(rim > .03) & (below > .32)] = paint.rgb('#30243e')
        colours[(rim > .03) & (np.abs(below) < .038) & (rim < 6.7)] = paint.rgb('#c9b8d6')

    paint.PAINT['Head'] = skin_colour
    for name in EYES:
        paint.PAINT[name] = eye_colour
        paint.ROUGH[name] = .32
