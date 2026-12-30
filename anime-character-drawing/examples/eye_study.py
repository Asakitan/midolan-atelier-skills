"""Midolan eye construction plate and ordered, simulated brush samples."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from midolan import FACE, LINE, SKIN
from ink import Ink, oval, path
from ring import Band, clip_front, disc, unit


EYE = FACE.eye
BAND = Band(FACE.radius, FACE.eye_y, 32, 8, -6)
TARGET = np.array([-160., 24., 620.])
PAPER, BLUE, RED, MUTE = 'fffdf9', '147f82', 'c44e46', '706777'
STAGES = ('颅球与环带', '内外眼角与眼框', '眉弓与眼睑', '中性灰虹膜', '双眼共视校正', '眼裂与鼻梁遮挡', '白尖睫与十字瞳')
SUBTITLES = ('SPHERE', 'FRAME', 'CONTOUR', 'NEUTRAL', 'FIXATION', 'OCCLUSION', 'FINISH')
MIRRORS = (-1, 1)
TOP, BOTTOM = EYE.upper[:, 1].min(), EYE.lower[:, 1].max()
INNER, OUTER = EYE.upper[[0, -1], 0]


def closed(points):
    return np.vstack((points, points[0]))


def front_runs(points):
    visible = points[:, 2] >= 0
    for indices in np.split(np.arange(len(points)), np.flatnonzero(np.diff(visible)) + 1):
        if visible[indices[0]] and len(indices) > 1:
            yield points[indices]


def gaze(band, side):
    anchor = np.array(EYE.middle) * [side, 1]
    neutral = band.project(anchor)
    center = neutral - EYE.socket * band.forward
    plane = band.iris(anchor, EYE.socket, target=TARGET)
    return neutral, center, plane


class Panel:
    def __init__(self, log, stage, offset, size, origin, zoom, band=BAND):
        self.stage, self.log, self.band = stage, log, band
        self.zoom, self.offset = zoom, np.array(offset)
        self.ink = Ink(size, origin, 2, SKIN if stage == 7 else PAPER)
        self.index = len(log['views'])
        self.view = dict(stage=stage, offset=offset, size=size, origin=origin, zoom=zoom,
                         band=asdict(band), masks={}, eyes=[])
        log['views'].append(self.view)
        self.clip = None

    def xy(self, points):
        return np.asarray(points)[..., :2] * self.zoom

    def sheet(self, points):
        return (self.xy(points) + self.ink.origin + self.offset).round(5).tolist()

    def mark(self, name, points, tone, width=0, pressure=(.12, .93, 1., .12)):
        pixels = self.xy(points)
        if len(pixels) < 2:
            return
        record = dict(order=len(self.log['strokes']), stage=self.stage, view=self.index,
                      name=name, color='#' + tone, mask=self.clip)
        if width:
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pixels, axis=0), axis=1))]
            if arc[-1] < .001:
                return
            weight = np.interp(arc / arc[-1], np.linspace(0, 1, len(pressure)), pressure)
            base = self.zoom * width
            samples = np.column_stack((pixels + self.ink.origin + self.offset, arc, weight, base * weight))
            record.update(kind='stroke', base_width=base, pressure_curve=pressure,
                          points=samples.round(6).tolist())
            self.ink.stroke(pixels, tone, base, pressure)
        else:
            if len(points) < 3:
                return
            record.update(kind='fill', polygon=self.sheet(points))
            self.ink.fill(pixels, tone)
        self.log['strokes'].append(record)

    def line(self, name, points, tone, width, pressure=(.12, .93, 1., .12)):
        for run in front_runs(points):
            self.mark(name, run, tone, width, pressure)

    def guide(self, across, vertical):
        return self.band.project(np.column_stack(np.broadcast_arrays(across, vertical)))

    def guides(self):
        radius = self.band.radius
        if self.stage == 1:
            self.mark('skull', closed(oval(0, 0, radius, radius)), '777687', 2, (1, 1))
            for axis in ([1, 0], [0, 1]):
                self.mark('axis', np.outer([-radius, radius], axis), 'd0cdd3', 1.3, (1, 1))
            arc = np.linspace(-np.pi / 2, np.pi / 2, 241)
            self.line('midline', self.guide(0, radius * np.sin(arc) - self.band.eye_y), RED, 3)
            for vertical in (TOP, 0, BOTTOM):
                circle = self.band.latitude(np.linspace(-np.pi, np.pi, 501), self.band.eye_y + vertical)
                self.line('latitude', circle, BLUE if not vertical else '9ebcc0', 2.7, (1, 1))
            return
        across = np.linspace(-160, 160, 201)
        self.line('midline', self.guide(0, np.linspace(-108, 55, 120)), 'dfaaa4', 1.1)
        for vertical in (TOP, 0, BOTTOM):
            self.line('latitude', self.guide(across, vertical), 'a5c9ca', .95)
        for side in MIRRORS:
            for corner in (INNER, OUTER):
                self.line('meridian', self.guide(side * corner, np.linspace(TOP - 9, BOTTOM + 9)), BLUE, 1.2)
            for vertical in (TOP, BOTTOM):
                self.line('frame', self.guide(side * np.linspace(INNER, OUTER), vertical), BLUE, 1.35, (1, 1))
            for point in self.band.project(EYE.upper[[0, -1]] * [side, 1]):
                self.mark('corner', oval(*point[:2], 2.3, 2.3), RED)

    def bridge(self):
        height = np.linspace(10, 130, 121)
        lift = 28 * np.exp(-((height - 100) / np.where(height < 100, 34, 15)) ** 2)
        ridge = self.guide(0, height - self.band.eye_y) + lift[:, None] * self.band.forward
        flank = self.guide(-12 * np.sin(np.linspace(0, np.pi, len(height))) ** 1.4, height - self.band.eye_y)
        self.view['bridge'] = dict(ridge=ridge.tolist(), flank=flank.tolist())
        depth = np.full(self.ink.image.shape[:2], -np.inf)
        for strip in zip(flank, ridge, flank[1:], ridge[1:]):
            for triangle in (strip[:3], strip[1:]):
                vertices = np.array(triangle)
                pixels = (self.xy(vertices) + self.ink.origin) * self.ink.scale
                left, top = np.maximum(0, np.floor(pixels.min(0)).astype(int))
                right, bottom = np.minimum(depth.shape[::-1], np.ceil(pixels.max(0)).astype(int))
                if right <= left or bottom <= top:
                    continue
                rows, cols = np.mgrid[top:bottom, left:right]
                matrix = np.column_stack((pixels, np.ones(3)))
                if abs(np.linalg.det(matrix)) < 1e-9:
                    continue
                bary = np.linalg.inv(matrix)
                weights = np.stack((cols + .5, rows + .5, np.ones_like(rows)), -1) @ bary
                patch = depth[top:bottom, left:right]
                np.maximum(patch, weights @ vertices[:, 2], out=patch, where=weights.min(-1) >= -1e-8)
        rows, cols = np.where(np.isfinite(depth))
        coords = ((np.column_stack((cols, rows)) + .5) / self.ink.scale - self.ink.origin) / self.zoom
        surface = np.sqrt(np.maximum(0, self.band.radius ** 2 - (coords ** 2).sum(1)))
        self.nose = np.zeros_like(depth, dtype=bool)
        self.nose[rows, cols] = depth[rows, cols] > surface
        self.ridge, self.flank = ridge, flank

    def arrow(self, start, end):
        direction = unit(end[:2] - start[:2])
        wing = direction[::-1] * [-1, 1] * 2.8
        base = end[:2] - direction * 4
        self.mark('gaze shift', [start, end], RED, 1.6, (.6, 1))
        self.mark('arrow', [base + wing, end[:2], base - wing], RED)

    def iris(self, neutral, plane):
        position, across, down = plane
        rim, core, horizontal, vertical = [layer for layer in EYE.layers if layer.follow == 'iris']

        def local(points):
            return position + points @ np.array([across, down])

        forward = self.band.forward
        right = unit(np.cross(self.band.tilt([0., 1., 0.]), forward))
        reference = neutral + rim.points @ np.array([right, np.cross(forward, right)])
        if self.stage == 4:
            self.mark('neutral grey', reference, 'a4a5af')
            self.mark('neutral center', oval(*neutral[:2], 2, 2), LINE)
        elif self.stage in (5, 6):
            self.mark('target grey', local(rim.points), '8f96a3')
            self.mark('iris rim', closed(local(rim.points)), '515366', 1.25, (1, 1))
            self.mark('center', oval(*position[:2], 2, 2), LINE)
            if self.stage == 5:
                self.mark('neutral trace', closed(reference), 'df8677', 1, (1, 1))
                self.arrow(neutral, position)
        else:
            for layer in (rim, core):
                self.mark('iris', local(layer.points), layer.tone)
            for radius, tone in ((28, '332941'), (24, '55405e'), (20, '825e7a')):
                self.mark('lower light', local(oval(0, 28 - radius, radius, radius)), tone)
            for angle in np.linspace(.18, np.pi - .18, 32):
                ray = np.array([np.cos(angle), np.sin(angle)])
                self.mark('iris fibre', local(np.outer([19 + 3 * np.sin(23 * angle), 29], ray)), 'b88caa', .68)
            self.mark('pupil', disc(plane, (16, 18)), '130f20')
            for layer in (horizontal, vertical):
                self.mark('cross', local(layer.points), layer.tone)
            for across_light, below, radius in ((-14, -13, 4.2), (-8, -17, 1.6), (15, 16, 2)):
                self.mark('glint', local(oval(across_light, below, radius, radius)), 'fffdf9')

    def eye(self, side):
        def project(points):
            return self.band.project(points * [side, 1])

        upper, lower = project(EYE.upper), project(EYE.lower)
        aperture = clip_front(np.vstack((upper, lower[::-1])))
        neutral, center, plane = gaze(self.band, side)
        info = dict(side=side, neutral=neutral.tolist(), center=center.tolist(), plane=np.array(plane).tolist())
        self.view['eyes'].append(info)
        if not self.view['detail']:
            self.line('brow', project(FACE.brow), MUTE, FACE.brow_width, (.2, 1, .8, .05))
        if len(aperture) < 3:
            return
        if self.stage >= 6:
            before = self.ink.image.copy()
            self.clip = f'aperture:{side}'
            self.view['masks'][self.clip] = self.sheet(aperture)
            mask = np.zeros(self.nose.shape, np.uint8)
            cv2.fillPoly(mask, [self.ink.pixel(self.xy(aperture))], 1)
            info['nose_overlap_px2'] = int(np.count_nonzero(mask & self.nose)) / self.ink.scale ** 2
            self.mark('sclera', aperture, 'fffefe' if self.stage == 7 else 'e7eeee')
        if self.stage >= 4:
            self.iris(neutral, plane)
        if self.stage >= 6:
            self.mark('lid shadow', upper, '705875' if self.stage == 7 else '626575', 9)
            np.copyto(self.ink.image, before, where=(mask == 0)[..., None])
            self.clip = 'front of skull'
        if self.stage == 7:
            self.line('lower waterline', project(EYE.lower + [0, 2]), 'e6a9b3', 2.6, (.05, .72, .24, .05))
        self.line('upper lid', upper, LINE, 3.4, (.15, .94, 1., .78, .06))
        self.line('lower lid', lower, MUTE, 1.6, (.05, .55, .36, 1, .14))
        if self.stage == 7:
            for layer in EYE.layers:
                if layer.follow == 'iris':
                    continue
                shape = project(layer.points)
                self.mark(layer.follow, clip_front(shape), layer.tone)
                if layer.edge:
                    self.line('lash', shape if layer.open else closed(shape), layer.edge, layer.width,
                              (.45, 1, .68, 1, .42))
            for index in (42, 47, 52):
                root = EYE.lower[round((len(lower) - 1) * index / 60)]
                self.line('lash tip', project(path(root, [root + [2, 4], root + [6, 5]])), LINE, 1.35, (1, .6, .02))
        if self.stage >= 6:
            np.copyto(self.ink.image, before, where=self.nose[..., None])
            self.clip = None

    def render(self, detail=False, bridge=True):
        self.view.update(detail=detail, show_bridge=bridge)
        if self.stage <= 2:
            self.guides()
        if self.stage >= 6:
            self.bridge()
            if not bridge:
                self.nose.fill(False)
        if self.stage >= 3:
            for side in ((1,) if detail else MIRRORS):
                self.eye(side)
        if self.stage >= 6 and bridge:
            before = self.ink.image.copy()
            self.clip = 'bridge'
            self.mark('bridge plane', np.vstack((self.flank, self.ridge[::-1])), 'f8dce0' if self.stage == 7 else 'f8d6c8')
            np.copyto(self.ink.image, before, where=~self.nose[..., None])
            self.clip = None
            self.mark('nose ridge', self.ridge[24:105], 'b9707d' if self.stage == 7 else RED, 1.1)
        return self.ink.render()


def plate():
    image = Image.new('RGB', (2040, 1790), '#f1eeea')
    draw = ImageDraw.Draw(image)
    log = dict(master='midolan.FACE.eye', target=TARGET.tolist(), stages=STAGES,
               canvas=image.size, units='sheet px, x right, y down; camera z toward viewer',
               columns=['x', 'y', 'arc', 'pressure', 'width'], pressure='simulated, linear in arc length',
               masks='aperture intersects visible skull minus nearer bridge; front of skull excludes bridge',
               views=[], strokes=[])

    def text(left, top, value, size=22, tone=LINE, bold=False):
        font = ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc', size)
        draw.text((left, top), value, fill='#' + tone, font=font, anchor='lt')

    def label(stage, left, top):
        text(left, top, f'{stage:02}', 28, RED, True)
        text(left + 60, top, STAGES[stage - 1], 27, LINE, True)
        text(left + 400, top + 6, SUBTITLES[stage - 1], 18, BLUE, True)

    text(52, 36, '米多岚   /   眼部构造研究', 48, LINE, True)
    text(840, 54, 'MIDOLAN     •     EYE STUDY     /     01 — 07', 23, BLUE, True)
    text(1530, 55, '右转 32°     低头 8°     侧倾 −6°', 23, MUTE)
    for stage in range(1, 7):
        left = 48 + (stage - 1) % 3 * 654
        top = 131 + (stage - 1) // 3 * 432
        label(stage, left, top)
        origin, zoom = ((218, 178), .78) if stage == 1 else ((183, 38 if stage == 2 else 90), 1.75)
        panel = Panel(log, stage, (left, top + 49), (636, 356), origin, zoom)
        image.paste(panel.render(), (left, top + 49))
        if stage == 1:
            for index, (name, tone) in enumerate((('颅球   R 205', MUTE), ('面中弧', RED), ('眼高   Y 75', BLUE), ('上下缘纬线', '6b9398'))):
                text(left + 415, top + 134 + 48 * index, name, 22, tone, True)
        if stage == 5:
            text(left + 22, top + 69, 'T  (−160, 24, 620)', 19, RED, True)

    for left, bridge in ((1360, False), (1680, True)):
        inset = Panel(log, 6, (left, 1092), (306, 240), (-610, -164), 4.2, Band(FACE.radius, FACE.eye_y, 60, 8, -6))
        image.paste(inset.render(detail=True, bridge=bridge), (left, 1092))
        text(left + 15, 1110, '鼻梁' if bridge else '眼裂', 19, RED if bridge else MUTE, True)
    text(1360, 1030, '鼻梁深度对照   /   右转 60°', 26, BLUE, True)
    label(7, 48, 1010)
    final = Panel(log, 7, (48, 1060), (1288, 680), (365, 162), 3.5)
    image.paste(final.render(), (48, 1060))
    stroke = next(item for item in log['strokes'] if item['stage'] == 7 and item['name'] == 'upper lid')
    samples = np.array(stroke['points'])
    text(1360, 1380, '近眼上睑   /   模拟压感', 26, LINE, True)
    text(1360, 1435, '内眼角    →    眼尾', 21, MUTE)
    text(1750, 1435, f"峰值   {samples[:, 4].max():.1f} px", 21, MUTE)
    graph = np.column_stack((1370 + 600 * samples[:, 2] / samples[-1, 2], 1640 - 125 * samples[:, 3]))
    draw.polygon([(1370, 1640), *map(tuple, graph), (1970, 1640)], fill='#c9e2de')
    draw.line(list(map(tuple, graph)), fill='#' + BLUE, width=4)
    text(1360, 1680, '0%', 18, MUTE)
    text(1590, 1680, '归一化弧长', 18, MUTE)
    text(1920, 1680, '100%', 18, MUTE)
    return image, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    image, log = plate()
    args.out.mkdir(parents=True, exist_ok=True)
    image.save(args.out / 'eye-study.png')
    with (args.out / 'strokes.json').open('w', encoding='utf-8') as stream:
        json.dump(log, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    print('strokes:', sum(item['kind'] == 'stroke' for item in log['strokes']))
    for view in log['views']:
        if view['stage'] == 6:
            print('yaw:', view['band']['yaw'], 'bridge overlap (px^2):', [eye.get('nose_overlap_px2') for eye in view['eyes']])


if __name__ == '__main__':
    main()
