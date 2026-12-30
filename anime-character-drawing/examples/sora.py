"""Sora, a coastal courier. Local lengths are in interpupillary distances."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from face import Eye, Face, Layer, Look, Mouth, head
from figure import Pose, contact, limb, rig
from form import Cel, Mark, Part, both, capped, joint, lock, rings, turn
from ink import color


DISTANCE = 144
INK, SKIN, SHADE = '322131', 'ffdbba', 'e99a83'
PAPER = 'f3f8f5'
SMILE = Mouth(1.005 * DISTANCE, .235 * DISTANCE, curve=.047 * DISTANCE, tilt=-1.8)
SKULL = DISTANCE * np.array([
    (-1.18, .02, .04, -.16), (-1.08, .54, .53, -.72), (-.74, .98, .96, -1.11),
    (-.29, 1.19, 1.18, -1.29), (0, 1.22, 1.22, -1.3), (.27, 1.19, 1.19, -1.25),
    (.56, 1.12, 1.11, -1.11), (.8, 1.01, 1.06, -.85), (1., .86, 1.04, -.51),
    (1.19, .62, .96, -.12), (1.38, .28, .91, .45), (1.44, .055, .83, .73)])


def features():
    along = np.linspace(0, 1, 65)
    arch = np.sin(np.pi * along) ** .72
    baseline = .052 - .091 * along

    def lid(height):
        return DISTANCE * np.column_stack((.213 + .605 * along, baseline + height * arch))

    def oval(across, down, wide, high, tone):
        angle = np.linspace(0, 2 * np.pi, 64)
        points = np.column_stack((across + wide * np.cos(angle), down + high * np.sin(angle)))
        return Layer(DISTANCE * points, tone, follow='iris')

    upper, lower = lid(-.153), lid(.128)
    layers = [oval(0, 0, .157, .188, '192337'), oval(0, .015, .135, .155, '117f82'),
              oval(0, .085, .108, .07, '64ebce'), oval(0, -.023, .072, .117, '14253a'),
              oval(-.06, -.072, .04, .035, 'ffffff'), oval(.069, .068, .019, .017, 'fffce0'),
              Layer(upper, edge=INK, width=6.3, pressure=(.1, .8, 1, 1.18, .45), open=True),
              Layer(lower, edge='623b3d', width=2.5, pressure=(.1, .35, .3, .65, 1), follow='low', open=True),
              Layer(lid(-.207)[13:56], edge='b67062', width=1.8, pressure=(.1, 1, .1), open=True)]
    eye = Eye((.5 * DISTANCE, 0), upper, lower, layers, white='fffdf6', wrap=.78, slide=6)
    brow = DISTANCE * np.column_stack((.205 + .64 * along, -.31 - .088 * arch - .044 * along))
    return Face(SKULL, eye, .27 * DISTANCE, 1.22 * DISTANCE, SMILE,
                brow=brow, brow_width=7, cheek=(.7 * DISTANCE, .556 * DISTANCE, 49, 23), line=INK)


def complexion():
    face = head(SKULL, nose=(.714 * DISTANCE, .16 * DISTANCE, .093 * DISTANCE), rows=240, cols=160)
    across, down, depth = np.moveaxis(face, -1, 0)
    span = across / SMILE.half
    lip = (down - SMILE.y + SMILE.curve * span ** 2 - SMILE.tilt * span) / DISTANCE
    profile = .036 * np.exp(-(lip / .084) ** 2) - .051 * np.exp(-(lip / .018) ** 2)
    depth += DISTANCE * profile * np.maximum(0, 1 - span ** 2) ** 2 * (depth > 0)
    ear = rings(DISTANCE * np.array([(.18, .02, .07, .01), (.26, .143, .202, -.113),
                                     (.48, .16, .22, -.13), (.68, .094, .155, -.04), (.72, .02, .07, .04)]))
    ear[..., 0] += 1.125 * DISTANCE
    angle = np.linspace(-1.1, 1.9, 36)
    fold = np.column_stack((1.226 + .03 * np.cos(angle), .43 - .16 * np.sin(angle), .15 - .052 * np.sin(angle)))
    return [Part('face', face, SKIN, SHADE, 'face', 'head', lit=.35, shadow=(-.23, -.54, 64)),
            *both(Part('ear', ear, SKIN, SHADE, 'ear', 'head', lit=.35,
                       marks=[Mark(DISTANCE * fold, 'c57362', 3.2)]))]


def copper(around, along, bright, points):
    across, down, depth = (points / DISTANCE).T
    angle = np.arctan2(across, depth)
    band = down + .77 - .19 * np.sin(angle - .5) ** 2
    glint = (np.abs(band) < .05 + .024 * np.sin(27 * angle)) & (np.cos(16 * angle) > -.58)
    tones = np.where(bright[:, None], color('e76538'), color('a0363a'))
    tones[glint & bright] = color('ffb55e')
    return tones


def hair():
    def scalp(azimuth, polar, lift=0):
        return DISTANCE * np.stack(((1.365 + lift) * np.sin(polar) * np.sin(azimuth),
                                    -(1.46 + lift) * np.cos(polar),
                                    (1.438 + lift) * np.sin(polar) * np.cos(azimuth) - .056), -1)

    def tuft(grid):
        return Part('crop', grid, 'e76538', 'a0363a', 'hair', 'head', paint=copper, merge=(3, 20))

    azimuth = np.linspace(-np.pi, np.pi, 121)
    edge = 1.195 + 1.26 * ((1 - np.cos(azimuth)) / 2) ** 1.48
    cap = scalp(azimuth, np.linspace(0, 1, 45)[:, None] * edge)
    parts = [tuft(cap)]
    phase = np.linspace(0, 1, 10)
    fringe = [(-38, -68, 1.96, .37), (-31, -49, 1.61, .49), (-27, -29, 1.45, .43),
              (-24, -9, 1.56, .38), (-21, 14, 1.64, .48), (-12, 35, 1.46, .55),
              (8, 54, 1.55, .48), (30, 68, 1.91, .4)]
    for start, end, stop, width in fringe:
        sweep = np.radians(start + (end - start) * phase ** 1.75)
        polar = .49 + (stop - .49) * phase
        path = scalp(sweep, polar, -.09 + .16 * np.sin(np.pi * phase))
        parts.append(tuft(lock(path, width * DISTANCE, .155 * DISTANCE, belly=.62, tip=1.4)))
    for index, start in enumerate(range(77, 180, 17)):
        stop = 1.77 + .74 * np.sin(np.radians(start - 75)) + .09 * np.sin(4 * index)
        sweep = np.radians(start + 18 * phase ** 2)
        path = scalp(sweep, .86 + (stop - .86) * phase, -.07 + .25 * phase ** 3)
        parts.extend(both(tuft(lock(path, .51 * DISTANCE, .22 * DISTANCE, belly=.57))))
    crest = DISTANCE * np.array([(-.5, -1.22, .12), (-.27, -1.51, .15), (.04, -1.65, .14), (.32, -1.59, .07)])
    parts.append(tuft(lock(crest, .17 * DISTANCE, .12 * DISTANCE, up=(0, 0, 1))))
    return parts


def jacket():
    def cloth(around, along, bright, points):
        across, down, depth = (points / DISTANCE).T
        seam = down - .24 * np.abs(across)
        tones = np.where(bright[:, None], color('fffbdf'), color('b0d4cb'))
        sea = (seam < 2.58) | (down > 3.39)
        tones[sea] = np.where(bright[sea, None], color('176474'), color('15394d'))
        tones[(seam > 2.64) & (seam < 2.69)] = color('f3a939')
        zipline = (np.abs(across) < .053) & (depth > 0)
        tones[zipline] = color('193244')
        tones[zipline & (np.abs(across) < .015)] = color('ecad47')
        return tones

    neck = rings(DISTANCE * np.array([(.77, .44, .47, -.42), (1.48, .38, .42, -.43), (1.98, .59, .53, -.56)]))
    torso = rings(DISTANCE * np.array([(1.72, .46, .43, -.49), (1.94, 1.09, .62, -.68),
                                       (2.16, 1.65, .72, -.82), (2.69, 1.58, .9, -.86), (3.96, 1.35, .79, -.72)]))
    collar = rings(DISTANCE * np.array([(1.36, .69, .69, -.7), (1.47, .676, .67, -.68),
                                        (1.79, .64, .65, -.65), (2.015, 1., .78, -.76)]), cols=96)
    front = np.linspace(-np.pi, np.pi, collar.shape[1])
    collar[..., 1] += DISTANCE * .42 * np.maximum(0, np.cos(front)) ** 5
    cuff = collar[:5] * [1.012, 1., 1.012]
    sleeve = limb(DISTANCE * np.array([(1.31, 2.03, 0), (1.62, 2.67, -.02), (1.82, 3.97, -.08)]),
                  [(0, 3, 5), (.19, 128, 167), (.58, 137, 164), (1, 123, 154)], (0, 0, 1))
    return [Part('neck', neck, SKIN, SHADE, 'neck', 'chest', shadow=(-.25, -.7, 130)),
            Part('jacket', torso, '176474', '15394d', 'coat', 'chest', paint=cloth),
            *both(Part('sleeve', capped(sleeve), '176474', '15394d', 'arms', 'chest', paint=cloth)),
            Part('collar', collar, '176474', '15394d', 'collar', 'chest', inner='112d42'),
            Part('binding', cuff, 'ffc352', 'dc7336', 'collar', 'chest')]


def portrait(parts, yaw):
    pose = Pose(view=(yaw, 0, 0))
    anchors = rig(pose, (0, DISTANCE, 0), (0, 4 * DISTANCE, 0), (DISTANCE, 2 * DISTANCE))
    cel = Cel((672, 784), (336, 272), scale=2, paper=PAPER, line=INK, view=joint(turn(*pose.view)))
    cel.build(parts, anchors).colour()
    face, look = features(), Look(gaze='camera', blush=.36)
    face.draw(cel, look)
    cel.trace()
    face.over(look)
    return cel.image()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)
    parts = complexion() + hair() + jacket()
    frames = [(portrait(parts, yaw), f'SORA   /   {yaw:02d} deg') for yaw in (0, 40, 90)]
    contact(frames, 3, 600, ink='#176474', paper='#' + PAPER).save(output / 'sora.png')


if __name__ == '__main__':
    main()
