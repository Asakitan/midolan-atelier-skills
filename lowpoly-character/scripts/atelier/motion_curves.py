"""Plot evaluated joint samples without smoothing or retiming the four takes.

python -B motion_curves.py --input joints.json --out motion.png
Frame zero and the last (loop-closing) sample are both included.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plates import INK, MUTE, PAPER, RED, font, heading


CLIPS = {'Idle': '自然待机', 'Wave': '挥手问好', 'Peace': '手指比耶', 'Step': '提步致意'}
DIGITS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
NAMES = ('拇指', '食指', '中指', '无名指', '小指')
SIDES = ('#23787b', RED)
COLORS = ('#aa6d24', '#14827b', '#435ea6', '#ad4456', '#885799')
GOLD, RULE = '#a46b25', '#d4ced7'
WIDTH, HEIGHT, PITCH = 480, 196, 302
LEFT = (326, 895, 1464, 2033)


def measure(frames):
    """Axes: time, side (L then R), optional digit. Distances in standing units."""
    keys = ('Shoulder', 'Elbow', 'Wrist', 'Palm', *DIGITS)
    points = np.array([[[f['joints'][k+'.'+side] for k in keys] for side in 'LR']
                       for f in frames], dtype=float)
    ground = np.array([[f['ground'][side] for side in 'LR'] for f in frames], dtype=float)
    if points.shape != (len(frames), 2, len(keys), 3) or ground.shape != (len(frames), 2):
        raise ValueError('Expected XYZ joint samples and scalar ground heights')
    if not np.isfinite(points).all() or not np.isfinite(ground).all():
        raise ValueError('Non-finite motion sample')
    shoulder, elbow, wrist, palm = np.moveaxis(points[:, :, :4], 2, 0)
    upper, fore = elbow - shoulder, wrist - elbow
    cross = np.linalg.norm(np.cross(upper, fore), axis=-1)
    dot = (upper * fore).sum(axis=-1)
    if np.any((cross == 0) & (dot == 0)):
        raise ValueError('Cannot measure flexion of a zero-length arm segment')
    bend = np.degrees(np.arctan2(cross, dot))
    reach = np.linalg.norm(points[:, :, 4:] - palm[:, :, None], axis=-1)
    return wrist[:, :, 2], bend, ground, reach


def landmark(name, wrist, bend, ground, reach):
    """Feature frames come from the samples, not from the animation key list."""
    hand = reach[:, 0]
    label, values = {
        'Idle': ('腕高偏移最大', np.abs(wrist - wrist[0]).max(axis=1)),
        'Wave': ('右腕最高', wrist[:, 1]),
        'Peace': ('左手指距差最大', hand[:, 1:3].mean(axis=1) - hand[:, 3:].mean(axis=1)),
        'Step': ('左脚最高', ground[:, 0]),
        'Walk': ('单脚离地最高', ground.max(1)),
        'Run': ('双脚同时离地最高', ground.min(1)),
        'Turn': ('双腕高度差最大', np.abs(wrist[:,0]-wrist[:,1])),
    }[name]
    index = int(values.argmax()) if np.ptp(values) > 1e-6 else None
    return label, index, values.max()


def plot(page, x, y, data, mark, ticks, column):
    """Both sides use the same ruler, including the two five-finger lanes."""
    g = ImageDraw.Draw(page)
    low, high = data.min(), data.max()
    if column == 2:
        low, high = min(0, low), max(0, high)
    span = max(1., high - low)
    unit = max(.5, 10. ** (np.floor(np.log10(span)) - 1))
    lo = np.floor((low - .04 * span) / unit) * unit
    hi = np.ceil((high + .04 * span) / unit) * unit
    # Reserve vertical space for the ground label even when one foot dips
    # only slightly below zero in a take with a long step.
    if lo < 0 < hi:
        margin = np.ceil(.16 * (hi-lo) / unit) * unit
        lo, hi = min(lo, -margin), max(hi, margin)
    xx = np.linspace(0, WIDTH, len(data))
    aa = 3
    chart = Image.new('RGB', ((WIDTH+1)*aa, (HEIGHT+1)*aa), '#fffdfb')
    pen = ImageDraw.Draw(chart)
    for i in ticks:
        pen.line((aa*xx[i], 0, aa*xx[i], HEIGHT*aa), '#e2dde3', aa)
        g.text((x+xx[i], y+HEIGHT+19), str(i), font=font(17), fill=MUTE, anchor='mm')
    if mark is not None:
        pen.line((aa*xx[mark], 0, aa*xx[mark], HEIGHT*aa), '#ca9756', 2*aa)

    fingers = column == 3
    lanes = (data[:, 0], data[:, 1]) if fingers else (data,)
    for j, lane in enumerate(lanes):
        top, h = (109*j, 87) if fingers else (0, HEIGHT)
        if fingers:
            g.text((x-14, y+top+h/2), 'LR'[j], font=font(20), fill=SIDES[j], anchor='rm')
        for value in ((lo, hi) if fingers else (lo, 0 if lo < 0 < hi else (lo+hi)/2, hi)):
            yy = top + h*(hi-value)/(hi-lo)
            pen.line((0, aa*yy, WIDTH*aa, aa*yy), RULE if value == 0 else '#e4dfe4', aa)
            g.text((x-14, y+yy), f'{value:g}', font=font(17), fill=MUTE, anchor='rm')
        for k, color in enumerate(COLORS if fingers else SIDES):
            yy = top + h*(hi-lane[:, k])/(hi-lo)
            points = list(map(tuple, np.column_stack((xx, yy))*aa))
            if not fingers and k == 1:
                # A continuous hairline preserves single-frame excursions in the dashes.
                pen.line(points, color, aa)
                for start in range(0, len(points)-1, 4):
                    pen.line(points[start:start+3], color, 3*aa)
            else:
                pen.line(points, color, (2 if fingers else 3)*aa, joint='curve')
    page.paste(chart.resize((WIDTH+1, HEIGHT+1), Image.Resampling.LANCZOS), (x, y))

    delta = np.abs(np.diff(data, axis=0))
    i, side, *digit = np.unravel_index(delta.argmax(), delta.shape)
    label = 'LR'[side] + (NAMES[digit[0]] if digit else '')
    peak = delta.max()
    event = f'{label}   F{i} → F{i+1}' if peak else '无变化'
    g.text((x, y+HEIGHT+54), event, font=font(19), fill=MUTE, anchor='lm')
    if column == 2:
        g.text((x+WIDTH/2, y+HEIGHT+54), f'最低 {data.min():.3f}', font=font(18),
               fill=RED if data.min() < -.0005 else MUTE, anchor='mm')
    change = '< 0.001' if 0 < peak < .001 else f'{peak:.3g}'
    g.text((x+WIDTH, y+HEIGHT+54), 'Δ  ' + change + ('°' if column == 1 else ' 格'),
           font=font(20), fill=INK, anchor='rm')


def draw(report):
    fps, clips = report['fps'], report['clips']
    end = len(clips['Idle']) - 1
    names=CLIPS if 'Walk' not in clips else dict(CLIPS,Walk='走路',Run='跑步',Turn='转身')
    extra=PITCH*(len(names)-len(CLIPS))
    if fps <= 0 or end < 4 or any(len(clips[name]) != end+1 for name in names):
        raise ValueError('Expected a positive frame rate and equally sampled clips')
    ticks = np.rint(np.linspace(0, end, 5)).astype(int)
    page = Image.new('RGB', (2560, 1518+extra), PAPER)
    heading(page, '米多岚　／　逐帧动作曲线',
            f'{fps:g} fps　·　每段 {end/fps:.2f} 秒　·　F0 至 F{end}　·　1 格 = 2 毫米')
    g = ImageDraw.Draw(page)
    def text(x, y, label, size=20, color=INK, family='sans'):
        g.text((x, y), label, font=font(size, family), fill=color, anchor='lm')

    text(44, 148, 'L　左侧 · 实线', 21, SIDES[0])
    text(232, 148, 'R　右侧 · 虚线', 21, SIDES[1])
    text(438, 148, '金线　动作特征帧', 21, GOLD)
    text(685, 148, 'Δ　最大相邻帧差及对应帧号　／　各图纵轴独立，左右同尺', 20, MUTE)
    for i, label in enumerate(NAMES):
        text(1982+111*i, 148, '● '+label, 19, COLORS[i])
    text(44, 205, '动作与时刻', 26, INK, 'title')
    for x, label in zip(LEFT, ('腕部高度　Z · 格', '屈肘角　°', '脚底离地　格', '指尖至掌点　格')):
        text(x, 205, label, 26, INK, 'title')

    for row, (name, title) in enumerate(names.items()):
        y = 265 + row*PITCH
        values = measure(clips[name])
        label, mark, peak = landmark(name, *values)
        g.line((44, y-28, page.width-44, y-28), RULE, 2)
        text(44, y+18, f'{row+1:02}', 26, RED, 'number')
        text(95, y+18, title, 28, INK, 'title')
        text(44, y+62, name, 23, MUTE, 'number')
        if mark is not None:
            text(44, y+143, label, 21, MUTE)
            text(44, y+188, f'F{mark}   /   {mark/fps:.2f} s', 24, GOLD)
            text(44, y+231, f'{peak:.2f} 格', 22)
        else:
            text(44, y+143, '特征值恒定', 21, MUTE)
        for j, data in enumerate(values):
            plot(page, LEFT[j], y, data, mark, ticks, j)

    g.line((44, 1446+extra, page.width-44, 1446+extra), RULE, 2)
    text(44, 1482+extra, '横轴为帧号　／　肘伸直为 0°　／　指距取三维直线距离，左手指距差为食、中指均值减去无名、小指均值。', 20, MUTE)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    page = draw(json.loads(args.input.read_text(encoding='utf-8-sig')))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    page.save(args.out, format='PNG')


if __name__ == '__main__':
    main()
