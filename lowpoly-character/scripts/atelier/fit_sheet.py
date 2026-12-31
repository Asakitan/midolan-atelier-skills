"""Measure the original Midolan turnaround against four neutral lens.camera(full=True) renders.

python -B fit_sheet.py --sheet input/sheet-midolan.jpg --render DIR --out DIR/midolan_v008_fit

One sheet pixel is one construction unit. No fitting to bounds, mirroring,
independent axis gains or pose adjustments. The PNG is a measuring plate;
the JSON retains signed outer edges and local ink measurements, not scores.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from plates import font


# Sheet pixel edges. The common ground is the lower edge of row 861.
# Front/back use the ankle pair centre. In profile the ankle centre is
# ~15 units behind the origin. Camera centre (0,34,416) projects to
# u = +34 looking left and -34 looking right. Never recenter on the hair.
VIEWS = {
    # name         label   axis   camera u   screen right
    'front':      ('正面',  272,       0,     '+X'),
    'side':       ('左向',  628,      34,     '+Y'),
    'back':       ('背面', 1086,       0,     '-X'),
    'right':      ('右向', 1532,     -34,     '-Y'),
}
FLOOR = 862
TOP = 416 + 890 // 2
LEVELS = (810, 760, 725, 688, 645, 600, 550, 500, 450, 400,
          350, 300, 255, 220, 170, 120, 70, 40, 12)


def reference_views(path):
    image = Image.open(path).convert('RGB')
    if image.size != (1774, 887):
        raise ValueError('Expected the original 1774 x 887 sheet-midolan.jpg')
    # Flood only from the grey margin. Thresholding the fill itself would
    # erase the pale hair; taking a hull would erase the gap between feet.
    # L=215 closes the faint right fringe outline without keying the L=237 paper.
    ink = (np.asarray(image.convert('L')) < 215).astype(np.uint8)
    cv2.floodFill(ink, None, (0, 0), 2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink != 2).astype(np.uint8))
    figures = np.flatnonzero(stats[:, cv2.CC_STAT_HEIGHT] > 800)
    figures = sorted((i for i in figures if i), key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    for name, i in zip(VIEWS, figures, strict=True):
        _, axis, centre, _ = VIEWS[name]
        x, y = axis + centre - 240, FLOOR - TOP
        cut = image.crop((x, y, x + 480, y + 890))
        cut.putalpha(Image.fromarray((labels == i).astype(np.uint8) * 255).crop((x, y, x + 480, y + 890)))
        yield name, cut


def render_view(path):
    im = Image.open(path)
    w, h = im.size
    if im.mode != 'RGBA' or (w, h) != (971, 1800) or im.getchannel('A').getextrema() != (0, 255):
        raise ValueError(f'{path}: expected a transparent full-frame 971 x 1800 lens render')
    # Ortho scale is vertical. Rounding to 971 x 1800 leaves a fractional
    # strip on both sides. Remove it without stretching either axis.
    pad = (w - h * 480 / 890) / 2
    return im.resize((480, 890), Image.Resampling.LANCZOS, box=(pad, 0, w - pad, h))


def edges(row, zero):
    x = np.flatnonzero(row)
    return [int(x[0]) - zero, int(x[-1]) + 1 - zero]


def scan(name, a, b):
    origin = 240 - VIEWS[name][2]
    for z in LEVELS:
        ref = edges(a[TOP - z], origin)
        got = edges(b[TOP - z], origin)
        left, right = [v - u for u, v in zip(ref, got)]
        yield dict(z=z, sheet=ref, render=got, delta_edges=[left, right], delta_width=right-left)


def landmarks(name, im, mask):
    """Local tone boundaries on this sheet and the clothed, neutral character.

    These are approximate visible edges, not joints. In particular the hand
    is against the dark skirt in side view, not at the silhouette extremum.
    """
    grey = np.asarray(im.convert('L'))
    pale = mask & (grey > 125)
    dark = mask & (grey < 95)

    def band(area, x0, x1, lo, hi, minimum):
        widths = area[TOP-hi:TOP-lo, 240+x0:240+x1].sum(axis=1)
        rows = np.flatnonzero(widths >= minimum)
        if not rows.size:
            raise ValueError(f'{name}: inspect missing band u={x0}..{x1}, z={lo}..{hi}')
        return hi - int(rows[0]), hi - int(rows[-1]) - 1

    if name in ('side', 'right'):
        # Wide white cuff narrows into the glove. Use separate profile
        # pixels on each side; the thresholds count lit pixels, not a box.
        x = (-140, -10) if name == 'side' else (10, 140)
        _, cuff = band(pale, *x, 280, 475, 42)
        _, tip = band(pale, *x, 280, 475, 3)
        foot = edges(mask[TOP-42:TOP].any(axis=0), 240)
        return {'袖口下沿': cuff, '指尖': tip, '露手长度': cuff - tip, '足长': foot[1] - foot[0]}

    _, hem = band(dark, -50, 50, 175, 320, 10)
    if name == 'back':
        _, tail = band(pale, -70, 70, hem + 10, 415, 3)
        return {'中央发尾': tail, '裙底': hem, '发裙间距': tail - hem}

    crown, _ = band(pale, -31, 31, 755, 840, 10)
    # Sum only substantial rows of eye ink. This includes the upper lash,
    # so the result is an optical band, not the rig's pupil centre or IPD.
    ink = dark[TOP-738:TOP-678, 200:280].copy()
    ink[:, 34:46] = False
    y, x = np.nonzero(ink & (ink.sum(axis=1, keepdims=True) >= 14))
    eye = round(738 - y.mean())
    separation = 2 * np.abs(x - 39.5).mean()
    chin, _ = band(mask & (grey < 175), -5, 5, eye - 60, eye - round(.58 * separation), 5)
    waist, _ = band(dark, -22, 22, 435, 600, 37)
    return {'发顶': crown, '眼墨中心': eye, '颏缘': chin, '腰封顶': waist,
            '裙底': hem, '含发头身': round(crown / (crown - chin), 2)}


PAPER, INK, MUTE = '#f7f5f1', '#31283d', '#665f72'
SHEET, MODEL = '#b44543', '#21658b'


def panel(page, index, name, source, render):
    """True-colour pair, then registered silhouette differences at the same scale."""
    a, b = (np.asarray(im.getchannel('A')) >= 128 for im in (source, render))
    ref, got = landmarks(name, source, a), landmarks(name, render, b)
    rows = list(scan(name, a, b))
    label, axis, centre, direction = VIEWS[name]
    g = ImageDraw.Draw(page)
    x, y = 28 + (index % 2) * 956, 125 + (index // 2) * 772
    g.text((x, y - 36), label, font=font(23), fill=INK)
    info = '    '.join(f'{k} {v}→{got[k]}' for k, v in ref.items())
    g.text((x + 67, y - 30), info, font=font(16), fill=INK)
    print(label, info)

    # Matched pixels are grey. Keep interior openings (legs, fingers, flyaways).
    diff = Image.new('RGB', source.size, '#fcfbf9')
    for tone, selected in [('#c6c3cc', a & b), (SHEET, a & ~b), (MODEL, b & ~a)]:
        diff.paste(tone, (0, 0, *diff.size), Image.fromarray(selected))
    for n, (image, caption) in enumerate(((source, '原设'), (render, '实渲'))):
        tile = Image.new('RGB', source.size, '#ededed')
        tile.paste(image, (0, 0), image)
        left = x + n * 294
        page.paste(tile.crop((48, 0, 432, 890)).resize((288, 668), Image.Resampling.LANCZOS), (left, y))
        g.text((left + 144, y + 684), caption, font=font(17), fill=MUTE, anchor='mm')
    left = x + 588
    page.paste(diff.crop((16, 0, 464, 890)).resize((336, 668), Image.Resampling.LANCZOS), (left, y))
    for row in rows:
        z, delta = row['z'], row['delta_width']
        top = y + round((TOP - z) * 668 / 890)
        g.text((left + 4, top), str(z), font=font(15), fill=MUTE, anchor='lm')
        g.text((left + 332, top), f'{delta:+}', font=font(15),
               fill=MODEL if delta > 0 else SHEET if delta < 0 else MUTE, anchor='rm')
        for tick in range(left + 39, left + 292, 7):
            g.point((tick, top), fill=MUTE)
    g.text((left + 168, y + 684), '高度 Z                 外轮廓宽差', font=font(17), fill=MUTE, anchor='mm')
    return dict(sheet_axis=axis, camera_u=centre, screen_right=direction,
                landmarks=dict(sheet=ref, render=got), sections=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sheet', type=Path, required=True, help='Original four-view drawing')
    parser.add_argument('--render', type=Path, required=True, help='folder of full-{front,side,back,right}.png')
    parser.add_argument('--out', type=Path, required=True, help='output prefix, without .png or .json')
    args = parser.parse_args()
    page = Image.new('RGB', (1936, 1620), PAPER)
    g = ImageDraw.Draw(page)
    g.text((27, 18), '米多岚　／　四面比例尺', font=font(31, 'title'), fill=INK)
    g.text((441, 30), '原设 → 实渲　·　足线对齐　·　1 设定像素 = 1 单位　·　局部明暗边界为估读，含发头身以发顶至颏缘为一头', font=font(18), fill=MUTE)
    g.text((1450, 30), '■ 仅原设', font=font(18), fill=SHEET)
    g.text((1567, 30), '■ 仅实渲', font=font(18), fill=MODEL)
    g.text((1683, 30), '宽差 = 实渲 − 原设', font=font(18), fill=INK)
    g.line((28, 69, 1908, 69), fill='#cfc8d1')
    report = dict(sheet=str(args.sheet), render=str(args.render), floor_y=FLOOR,
                  units='1 sheet pixel; z up; u screen-right from the projected world axis',
                  sections='[left, right) at z; deltas = render minus sheet; includes ink and intervening gaps',
                  landmarks='Local visible tone boundaries, not joints. 含发头身 = 发顶 / (发顶 - 颏缘).',
                  views={})
    for i, (name, source) in enumerate(reference_views(args.sheet)):
        render = render_view(args.render / f'full-{name}.png')
        report['views'][name] = panel(page, i, name, source, render)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    page.save(args.out.with_suffix('.png'))
    args.out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
