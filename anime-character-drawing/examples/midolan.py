"""Midolan: calibrated in a canonical frame with 176 units between the pupils."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from anatomy import Cranium, aperture, ease
from face import Eye, Face, Layer, Look, Mouth, head
from figure import Pose, bend, contact, foot, hand, limb, rig
from form import Cel, Mark, Part, at, both, capped, joint, ripple, rings, sheet, skin, tube, turn, unit
from garment import collar, pleated
from ink import color, oval
from mane import falls

LINE, FINE, SKIN, ROSE = '2c2230', '7f6d95', 'fff4f1', 'eec3d0'
HAIR, LILAC, DARK, LIGHT = 'ece6f6', 'c5b4de', '9d8abb', 'fffaff'
COAT, FOLD, DEEP, WHITE, PALE = '27232e', '3b3345', '1a1720', 'fffaff', 'b7a5c9'
NECK, WAIST, HANG = (0, 165, -20), (0, 680, 50), (90, 620)
MODEL = Cranium(176, 1., 1.22, 221 / 176, 1.145, 1.11, .9)
SKULL = MODEL.sections()
EYE_Y = 75
MASS = [(-150, 120, -20, -160), (-60, 192, -30, -222), (100, 216, -60, -252), (300, 246, -84, -286),
        (500, 284, -112, -322), (700, 322, -150, -368), (900, 346, -210, -436), (1100, 314, -290, -500),
        (1240, 226, -370, -496), (1330, 110, -420, -470), (1384, 8, -452, -460)]
TORSO = [(238, 52, 48, -52), (262, 108, 78, -66), (290, 156, 120, -78), (340, 160, 158, -84),
         (420, 156, 190, -76), (480, 147, 188, -66), (560, 130, 176, -54), (640, 122, 168, -48), (720, 126, 168, -54)]
BELT = [(588, 131, 184, -60), (650, 126, 177, -56), (700, 133, 181, -62), (746, 149, 192, -80)]
CAPE = [(240, 50, 46, -48), (260, 92, 76, -70), (292, 174, 130, -98), (330, 208, 172, -114), (364, 220, 197, -122)]
BELL = [(262, 7, 128, 108), (288, 22, 158, 116), (326, 43, 198, 130), (356, 58, 228, 136), (370, 61, 236, 138)]
LEAN = [(150, 60, 40, -90), (262, 150, 80, -84), (290, 226, 130, -112), (350, 240, 190, -136),
        (560, 210, 176, -110), (740, 200, 190, -110), (1000, 290, 282, -240), (1300, 400, 370, -378)]


def identity():
    upper, lower = aperture(93.5, 107, -21, -13, 9, 70)
    ratio = (upper[:, 0] - 40) / 107
    crest = upper.copy()
    crest[:, 1] -= 11 * (1 - ratio ** 3) * ease(ratio / .055) ** .25
    lash = np.vstack((crest, upper[::-1]))
    tear = np.vstack((crest[:20], upper[:20][::-1]))
    spike = np.array([[85, -35], [92, -57], [99, -35]])
    layers = [Layer(oval(0, 0, radius, radius), tone, follow='iris') for radius, tone in ((34, '15121c'), (31, '0b0911'))]
    layers.extend(Layer(oval(0, 0, *axes), 'fffdfa', follow='iris') for axes in ((29, 1.18), (1.18, 29)))
    layers.extend([Layer(lash, 'fffdff', LINE, 2.1), Layer(tear, '922b39', LINE, 1.4),
                   Layer(spike, 'fffdff', LINE, 2.1, over=('bangs', 'fore'), open=True)])
    layers.extend(Layer(oval(across, below, 2.25, 2.25), LINE, follow='skin') for across, below in ((128, 27), (117, 32)))
    eyes = Eye((MODEL.distance / 2, 0), upper, lower, layers, slide=7, rest=.55)
    brow = aperture(87, 82, -103, -100, 7, 0)[0]
    return Face(SKULL, eyes, EYE_Y, 205, Mouth(165), brow=brow, brow_width=2.2,
                cheek=(96, 124, 40, 28), line=LINE, inside='8e2433')


FACE = identity()
LOOKS = {
    'calm': Look(),
    'shout': Look(brow=(-4, 32), mouth=Mouth(141, half=40, gape=61, curve=3, round=.22, teeth=.22, tongue=.3), blush=.45),
    'smile': Look(open=(0, 0), brow=(5, -3), mouth=Mouth(163, half=15, curve=7), blush=.6),
    'doubt': Look(open=(.55, .55), brow=(-4, 6), mouth=Mouth(166, half=10, curve=-4), gaze='ahead'),
    'wink': Look(open=(1, 0), brow=(4, 0), mouth=Mouth(163, half=13, curve=5, gape=13, tongue=.45), blush=.5),
    'awe': Look(brow=(12, -8), mouth=Mouth(165, half=9, gape=15, round=1), gaze=('shift', 0, -5)),
}
POSES = {
    'rest': Pose(),
    'gather': Pose(head=(-8, 4, 14), view=(-24, 0, 0), wrists=((-124, 715, 302), (125, 705, 323)),
                   elbows=((-1, .3, -.3), (1, .3, -.3)), points=((1, .22, .1), (-1, .22, .1)), palms=((0, .2, -1), (0, .2, -1))),
    'wave': Pose(head=(10, 3, 6), chest=(3, 0, 2), wrists=(None, (415, 228, 244)), elbows=(None, (.9, 1, -.2)),
                 points=(None, (.13, -1, .06)), palms=(None, (-.1, 0, 1)), curl=(18, (4, 3, 5, 8, 6))),
    'point': Pose(head=(-16, 0, -5), chest=(-9, 0, -3), wrists=((-437, 333, 446), (210, 613, 235)),
                  elbows=((-.3, 1, 0), (1, .2, -.7)), points=((-1, -.1, .4), (-.75, .1, .6)), palms=((0, 1, 0), (0, .3, -1)),
                  curl=((2, 68, 74, 72, 32), (65, 68, 72, 74, 30))),
    'return': Pose(head=(-60, -4, -6), chest=(-14, 0, 0), view=(112, 0, 0)),
}


def tones(*values):
    return [np.float32(color(value)) for value in values]


def bang_paint(u, v, lit, points):
    across = np.cos(2 * np.pi * u)
    out = np.where((across > 1.15 - .68 * v)[:, None], *tones(LILAC, HAIR))
    out[np.abs(across + .15) / .57 + np.abs(v - .42) / .07 < 1] = color(LIGHT)
    out[v < .16 + .06 * np.maximum(across, 0)] = color('b3a0d0')
    return out


def mass_paint(u, v, lit, points):
    return np.where((np.abs(u - .5) < .15)[:, None], *tones(DARK, LILAC))


def face_paint(u, v, lit, points):
    shadow = (points[:, 1] < 37 + .0003 * points[:, 0] ** 2) | (points[:, 2] < 20)
    return np.where(shadow[:, None], *tones(ROSE, SKIN))


def ear_paint(u, v, lit, points):
    inside = (np.sin(2 * np.pi * u) > 0) & (np.abs(np.cos(2 * np.pi * u)) < .72 - .43 * v) & (v < .87)
    return np.where(inside[:, None], *tones('f3bfcc', SKIN))


def tip_paint(u, v, lit, points):
    across = np.cos(2 * np.pi * u)
    fold = np.abs(across - .5 + .2 * v) < .3 * np.minimum(v - .34, (.88 - v) * 2.4)
    return np.where((lit & (across > -.92 + 1.15 * v ** 3) & ~fold)[:, None], *tones(HAIR, LILAC))


@lru_cache(None)
def head_parts():
    level = np.linspace(-1, 1, 48)
    dome = np.sqrt(1 - np.minimum(0, level) ** 2)
    cap = np.column_stack((253 * level, 223 * dome + 1, 205 * dome - 245 * ease((level + .46) / 1.4), -(242 + 35 * level) * dome))
    parts = [Part('face', head(SKULL, (100, 28, 12)), SKIN, ROSE, 'face', 'head', paint=face_paint),
             Part('cap', rings(cap, 52, 80), HAIR, LILAC, 'hair', 'head', lit=.2)]
    for grid in MODEL.fringe(13, .98, 1.46, -1.28, .12):
        parts.append(Part('bangs', grid, HAIR, LILAC, 'bangs', 'head', paint=bang_paint, merge=(1.6, 7), line=.75))
    paired = []
    for params in ((1.02, .52, .97, .96, .28, .79, .57), (1.25, .51, 1.44, .66, .11, .75, .82, .16),
                   (1.38, .84, 1.63, .25, -.15, .31, .88, .08)):
        grid = MODEL.sidelock(*params)
        marks = [Mark(at(grid, .23, np.linspace(.14, .86, 44)), FINE, 1.6)]
        paired.append(Part('fore', grid, HAIR, LILAC, 'hair', 'head', merge=(4, 20), marks=marks, lit=.16))
    for base, reach, drop, retreat, rise, wide in (((.71, -1.26, .23), 1.41, 1.59, 1.06, .17, .55),
            ((1.03, -.32, .02), 1.04, 1.42, .83, .23, .39), ((1.05, .02, 0), 1.02, 1.32, .72, .23, .34)):
        paired.append(Part('side', MODEL.flick(base, reach, drop, retreat, rise, wide), HAIR, LILAC, 'hair', 'head', paint=tip_paint))
    horn = MODEL.horn((.85, -.18, .17), 3.03, 1.44, .8, .58)
    bands = [Mark(at(horn, np.linspace(0, 1, 97), level), PALE, 2.5, (1, 1)) for level in (.30, .47, .64, .81)]
    paired.append(Part('horn', horn, '352d3e', '19151f', 'horn', 'head', dark=True, flat=True, lit=-.16, marks=bands))
    ear = MODEL.ear((1.08, .48, -.12), .9, .11, .69, .44)
    paired.append(Part('ear', ear, SKIN, ROSE, 'ear', 'head', paint=ear_paint))
    return parts + both(*paired)


@lru_cache(None)
def long_hair():
    return falls(MASS, tip_paint, mass_paint, HAIR, LILAC, FINE)


def arm(pose, side):
    index = int(side > 0)
    root = np.array([164 * side, 296, 8])
    goal = pose.wrists[index] or (308 * side, 948, 84)
    elbow, wrist = bend(root, goal, 339, 339, pose.elbows[index] or (.7 * side, .1, -.7))
    fore = unit(wrist - elbow)
    sleeve = limb([root, elbow, wrist], [(0, 74, 84), (.06, 122, 122), (.2, 132, 130), (.5, 146, 140),
                  (.74, 174, 164), (.9, 178, 166), (.97, 128, 120), (1, 84, 80)], (0, 0, 1), 56, 40)
    creases = [Mark(at(sleeve, phase, np.linspace(.56, .97, 28)), FOLD, 3) for phase in np.arange(.05, 1, .1)]
    flare = np.linspace(0, 1, 24) ** .8
    cuff = tube(np.linspace(wrist - fore * 14, wrist + fore * 124, 24), flare * 112 + 84, flare * 92 + 80, (0, 0, 1), 96)
    cuff = ripple(cuff, 9, .1, 7, .12)
    pleats = [Mark(at(cuff, (fold + .5) / 9, np.linspace(.04, .9, 20)), FINE, 1.8, (.9, .7, .1)) for fold in range(9)]
    bridge = tube(np.linspace(wrist - fore * 16, wrist + fore * 93, 9), np.linspace(51, 36, 9), np.linspace(44, 29, 9), (0, 0, 1))
    parts = [Part('sleeve', sleeve, COAT, DEEP, f'sleeve{side}', 'chest', dark=True, lit=.35, marks=creases),
             Part('wrist', bridge, SKIN, ROSE, f'hand{side}', 'chest', lit=.25),
             Part('cuff', cuff, WHITE, LILAC, f'cuff{side}', 'chest', inner=LILAC, lit=.1, marks=pleats)]
    return parts + hand('hand', wrist + fore * 84, unit(pose.points[index] or fore), pose.palms[index] or (-side, 0, -.6),
                        side, SKIN, 'f3d9de', LINE, 1.08, pose.curl[index])


def skirt_paint(u, v, lit, points):
    wave = np.cos(2 * np.pi * u * 11 + .5)
    out = np.where((wave > .95 - .2 * v)[:, None], *tones(FOLD, COAT))
    out[wave < -.95 + .12 * v] = color(DEEP)
    return out


@lru_cache(None)
def dress():
    neck = Part('neck', rings([(146, 42, 26, -58), (200, 40, 26, -52), (254, 54, 36, -54)], 14, 40),
                SKIN, ROSE, 'neck', 'chest', lit=2, shadow=(-.1, -1, 80))
    torso = Part('blouse', rings(TORSO, 44, 72), WHITE, LILAC, 'blouse', 'chest', lit=-.2)
    belt = Part('belt', rings(BELT, 16, 72), COAT, DEEP, 'belt', dark=True, lit=.5)
    belt.marks = [Mark(at(belt.grid, np.linspace(0, 1, 96), level), PALE, 2, (1, 1)) for level in (.05, .95)]
    length = np.linspace(0, 1, 25)
    skirt_table = np.column_stack((700 + 782 * length, 131 + 333 * length ** .94, 178 + 244 * length, -60 - 376 * length ** 1.13))
    skirt = pleated(skirt_table, 11, .035, 11, .08, .5)
    hem = Mark(at(skirt, np.linspace(0, 1, 241), .975), '6b5f76', 2, (1, 1))
    cape = pleated(CAPE, 14, 0., 13, .3, cusp=True)
    trim = Mark(at(cape, np.linspace(0, 1, 241), .93), PALE, 2.2, (1, 1))
    parts = [neck, torso, belt, Part('skirt', skirt, COAT, DEEP, 'skirt', inner=DEEP, dark=True, paint=skirt_paint, marks=[hem]),
             Part('cape', cape, COAT, DEEP, 'cape', 'chest', inner=DEEP, dark=True, lit=.5, marks=[trim])]
    level = np.linspace(330, 590, 64)
    strip = np.stack([skin(TORSO, across, level, lift) for across, lift in ((-20, 4), (0, 9), (20, 4))], 1)
    parts.append(Part('placket', sheet(strip, 5, (0, 450, 0), 40, 12), 'f6edf9', LILAC, 'placket', 'chest', lit=1, line=.7))
    wave = np.abs(np.sin((level - 330) / 36 * np.pi))
    frill = np.stack([skin(TORSO, 20 + (34 + 11 * wave) * step, level, 6 + 9 * step * wave) for step in (0, .5, 1)], 1)
    gathers = [Mark(skin(TORSO, np.linspace(22, 52, 10), height + np.linspace(0, -7, 10), 14), FINE, 1.6, (.9, .8, .1))
               for height in range(366, 590, 36)]
    parts += both(Part('frill', sheet(frill, 5, (0, 450, 0), 90, 14), WHITE, LILAC, 'frill', 'chest', line=.75, marks=gathers),
                  Part('collar', collar(CAPE), WHITE, LILAC, 'collar', 'chest', lit=.3))
    parts.append(Part('tie', ripple(rings(BELL, 26, 72), 6, .03, 3, .4), WHITE, LILAC, 'tie', 'chest', inner=LILAC, lit=.35))
    knot = tube([(0, 254, 100), (0, 266, 126), (0, 279, 136)], [14, 25, 13], [12, 20, 10], (0, 0, 1), 14)
    parts.append(Part('knot', capped(knot), WHITE, LILAC, 'tie', 'chest', lit=.3, merge=(0, 6)))
    ankle = (64, 2040, -16)
    leg = limb([(80, 1250, -5), (88, 1690, 4), ankle], [(0, 156, 170), (.42, 140, 156), (.57, 122, 138),
               (.68, 120, 140), (.86, 94, 112), (1, 82, 100)], (0, 0, 1), 60, 32)
    parts += both(Part('leg', leg, 'f7f1fb', LILAC, 'leg', lit=.2, shadow=(0, -1, 90), merge=(14, 40)),
                  foot('foot', ankle, (.1, 0, 1), 'f7f1fb', LILAC, 'leg', height=114, width=112))
    return parts


def model(pose):
    return head_parts() + long_hair() + dress() + arm(pose, -1) + arm(pose, 1)


def analyse(pose, look):
    anchors = rig(pose, NECK, WAIST, HANG, LEAN)
    camera = joint(turn(*pose.view))
    surfaces = []
    for index, part in enumerate(model(pose)):
        local = part.grid[:, :-1]
        posed = camera(anchors[part.anchor](local))
        centres = local.mean(axis=1)
        radii = np.linalg.norm(local - centres[:, None], axis=2).max(axis=1)
        sections = np.column_stack((centres, radii))
        surfaces.append(dict(id=index, name=part.name, anchor=part.anchor, group=part.group,
                             xyz_min=posed.min((0, 1)).round(4).tolist(), xyz_max=posed.max((0, 1)).round(4).tolist(),
                             local_sections=sections.round(4).tolist()))
    face = replace(FACE)
    cel = Cel((1, 1), (0, 0), 1, view=camera)
    cel.place = anchors
    face.bind(cel)
    eyes = []
    for side in (-1, 1):
        centre, normal, _, _ = face.iris(side, look)
        eyes.append(dict(side=side, centre=centre.tolist(), normal=normal.tolist()))
    return dict(frame='X right, Y down, Z toward viewer; bounds and eyes in camera space',
                local_sections='mean X,Y,Z and maximum radial distance per sampled row before anchor transform',
                cranium=asdict(MODEL), eye_y=EYE_Y, eye_radius=face.radius, pose=asdict(pose), look=asdict(look),
                eyes=eyes, parts=surfaces)


def draw(pose=Pose(), look=Look(), size=(1320, 1050), origin=(660, 550), scale=2, lens=None, stage='finish'):
    cel = Cel(size, origin, scale, view=joint(turn(*pose.view)), lens=lens, line=LINE, soft=FINE, pale=PALE)
    parts = model(pose)
    if stage == 'skull':
        parts = [replace(part, paint=None, lit=1) for part in parts if part.group in ('face', 'neck')]
    cel.build(parts, rig(pose, NECK, WAIST, HANG, LEAN)).colour()
    if stage == 'surface':
        return cel.image()
    face = replace(FACE)
    face.draw(cel, look)
    for height in range(404, 549, 48):
        cel.decal('chest', skin(TORSO, *oval(0, height, 9, 9).T, 12), COAT, ('placket',), LINE)
    cross = np.array([(-4,-20),(4,-20),(4,-10),(13,-10),(13,-3),(4,-3),(4,20),(-4,20),(-4,-3),(-13,-3),(-13,-10),(-4,-10)])
    cel.decal('chest', skin(BELL, *(cross + [0, 328]).T, 2), WHITE, ('tie',), LINE, 1.9)
    for across in (-68, 68):
        for height in (628, 688):
            cel.decal('body', skin(BELT, *oval(across, height, 6, 6).T, 1), COAT, ('belt',), 'd9cbe4', 2)
    if stage != 'colour':
        cel.trace()
    face.over(look)
    return cel.image()


def full(pose=Pose(), look=Look(), scale=2):
    return draw(pose, look, (1600, 2820), (800, 570), scale, lens=9000)


OUTPUTS = ('portrait', 'midolan', 'turns', 'looks', 'walk', 'poses', 'gaze', 'process', 'surface', 'model')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=OUTPUTS, default=OUTPUTS)
    parser.add_argument('--pose', type=float, nargs=3, metavar=('YAW', 'PITCH', 'ROLL'))
    parser.add_argument('--view', type=float, nargs=3)
    parser.add_argument('--chest', type=float, nargs=3)
    parser.add_argument('--gesture', choices=POSES, default='rest')
    parser.add_argument('--look', choices=LOOKS, default='calm')
    gaze = parser.add_mutually_exclusive_group()
    gaze.add_argument('--target', type=float, nargs=3)
    gaze.add_argument('--shift', type=float, nargs=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pose = POSES[args.gesture]
    pose = replace(pose, head=args.pose or pose.head, chest=args.chest or pose.chest, view=args.view or pose.view)
    look = LOOKS[args.look]
    if args.target or args.shift:
        look = replace(look, gaze=('at', *args.target) if args.target else ('shift', *args.shift))
    if 'model' in args.only:
        with (args.out / 'model.json').open('w', encoding='utf-8') as stream:
            json.dump(analyse(pose, look), stream, allow_nan=False, indent=2)
    if 'surface' in args.only:
        draw(pose, look, (1600, 2820), (800, 570), 2, 9000, 'surface').save(args.out / 'surface.png')
    if 'portrait' in args.only:
        draw(pose, look).save(args.out / 'portrait.png')
    if 'midolan' in args.only:
        full(pose, look).save(args.out / 'midolan.png')
    if 'turns' in args.only:
        angles = [(-90, 0, 0), (-55, 0, 0), (-30, 0, 0), (0, 0, 0), (30, 0, 0), (55, 0, 0),
                  (75, 0, 0), (90, 0, 0), (-38, -14, -7), (28, 17, 7), (0, -28, 0), (-33, 5, 15)]
        frames = [(draw(Pose(head=angle)), ' / '.join(f'{value:+d}' for value in angle)) for angle in angles]
        contact(frames, 4, 660).save(args.out / 'turns.png')
    if 'looks' in args.only:
        views = [(0, 0, 0), (-24, 4, -8), (18, 6, 4), (32, 6, 0), (-20, 0, 6), (10, -12, 0)]
        contact([(draw(Pose(head=angle), style), name) for angle, (name, style) in zip(views, LOOKS.items())], 3, 680).save(args.out / 'looks.png')
    if 'walk' in args.only:
        frames = [(full(Pose(view=(yaw, 0, 0)), Look(gaze='camera'), 1), f'{yaw:+d}') for yaw in (0, -45, -90, -135, 180)]
        contact(frames, 5, 560).save(args.out / 'walk.png')
    if 'poses' in args.only:
        frames = [(full(POSES[name], LOOKS[style], 1), name) for name, style in zip(('gather', 'wave', 'point', 'return'), ('calm', 'wink', 'shout', 'calm'))]
        contact(frames, 4, 640).save(args.out / 'poses.png')
    if 'gaze' in args.only:
        frames = [(draw(look=Look(gaze=('shift', offset, 0)), size=(440, 230), origin=(220, 40), scale=3), f'dX {offset:+d}') for offset in (-13, 0, 13)]
        contact(frames, 3, 440).save(args.out / 'gaze.png')
    if 'process' in args.only:
        frames = [(draw(POSES['gather'], stage=stage), stage) for stage in ('skull', 'surface', 'colour', 'finish')]
        contact(frames, 2, 850).save(args.out / 'process.png')


if __name__ == '__main__':
    main()
