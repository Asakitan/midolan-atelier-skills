"""Pair the locked GLB face with its held points. No new pose or identity fit.

Optional --pictures FILE maps the view labels to local images for private
inspection only. Otherwise the first column is a numerical tracing alone.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from style_views import HERE, LABEL, capture, read
from style_pair import rotation

LABELS = {'G': ('P1', 'P2', 'P4', 'E'), 'R': ('Rf', 'Ra', 'Rb')}
ACCENT, GOLD, COLD = '#b23354', '#cd6b1d', '#007570'


def frame(record, score, unit):
    """Integer source-pixel edges for a square crop; no anisotropic resize."""
    pupils = [record['marks']['pupil.'+s] for s in 'RL']
    midpoint = np.mean([m[0] for m in pupils if m], 0)
    D = score['D_px']
    count = int(np.ceil(3.00*D))
    origin = np.rint(midpoint + [0., .12*D] - (count-1)*.5).astype(int)
    if np.any(origin < 0) or np.any(origin + count > record['size']):
        raise ValueError('Clipped held illustration')
    cam = score['pose']
    if cam['distance'] is not None or not cam['scale'] > 0.:
        raise ValueError('Expected a calibrated orthographic gate')
    view = [cam[tag] for tag in ('yaw', 'pitch', 'roll')]
    s = cam['scale']
    xy = (origin + (count-1)*.5 - cam['principal'])*[1., -1.]/s
    center = rotation(*view).T @ np.r_[xy, 0.]
    return dict(angles=view, center=(center*unit).tolist(), span=count/s*unit, size=[864, 864],
                art_top_left=origin.tolist(), art_extent=count)


def board(key, out, cards, pictures):
    w, h = 486, 548
    img = Image.new('RGB', (3*w+96, h*len(cards)+198), '#f6f5f2')
    d = ImageDraw.Draw(img)
    def text(x, y, msg, scale=18, color='#262738'):
        d.text((x, y), msg, font=ImageFont.load_default(size=scale), fill=color)
    text(32, 20, LABEL[key]+'    /    LOCKED ART CHECK', 28)
    text(32, 76, 'REFERENCE + MARKS' if pictures else 'RECORDED MARKS', 19)
    text(46+w, 76, 'ACTUAL GLB', 19)
    text(60+2*w, 76, 'FACE + RECORDED ARCS', 19)
    for row, (name, (ref, score, gate)) in enumerate(cards.items()):
        corner = np.array(gate['art_top_left'])
        n = gate['art_extent']
        def point(xy):
            return tuple((np.array(xy)-corner+.5)*w/n-.5)
        base = 116+h*row
        for col, mode in enumerate(('paper', 'face', 'bare')):
            surface = Image.new('RGB', (w, w), '#e5e7ec')
            if mode == 'paper':
                if pictures:
                    with Image.open(pictures[name]) as source:
                        if list(source.size) != ref['size']:
                            raise ValueError('Use native image coordinates for '+name)
                        piece = source.crop((*corner, *(corner+n))).convert('RGBA')
                    tile = piece.resize((w,w), Image.Resampling.NEAREST)
                    surface.paste(tile, (0, 0), tile)
            else:
                with Image.open(out / key / (name+'-'+mode+'.png')) as source:
                    tile = source.convert('RGBA').resize((w,w), Image.Resampling.LANCZOS)
                surface.paste(tile, (0, 0), tile)
            if mode != 'face':
                ink = ImageDraw.Draw(surface)
                for part, arc in ref['arcs'].items():
                    held = score['skin']['arcs'].get(part, {}).get('held_indices', [])
                    for i in held:
                        x, y = point(arc[i])
                        ink.ellipse((x-2, y-2, x+2, y+2), fill=COLD)
                for side, tape in ref['iris'].items():
                    for i, chord in enumerate(tape):
                        if not chord:
                            continue
                        prediction = score['rows'][side][i]
                        ink.line([point(u) for u in chord], ACCENT if prediction else GOLD, 2)
                for landmark, result in score['markers'].items():
                    a, b = point(ref['marks'][landmark][0]), point(result['prediction'])
                    if mode == 'bare':
                        ink.line((a, b), fill=GOLD, width=2)
                    x, y = a
                    ink.ellipse((x-3, y-3, x+3, y+3), fill=ACCENT)
            img.paste(surface, (32+col*(w+14), base))
        scale = score['D_px']
        status = ' / '.join(score['failures'])
        text(32, base+w+14, '%s    yaw %+.2f°   |   D %.2f px    arc P95 %.4f D    pigment RMS %.4f D' % (
            name, gate['angles'][0], scale, score['skin']['P95_px']/scale, score['iris_rms_px']/scale))
        text(1040, base+w+14, 'FAIL    '+status if status else 'WITHIN THESE TESTS', 18,
             ACCENT if status else COLD)
    text(32, img.height-63, 'Teal: observed jaw samples. Rose: measured iris spans and held marks. Orange: missed row or residual to the predicted point.', 17)
    text(32, img.height-34, 'One registration per row, not fitted again. Hair removed only in column 3; baked shadow remains. Missing rows are failures even with a low RMS.', 16)
    img.save(out/(key+'-checks.png'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('gentian', type=Path)
    cli.add_argument('reen', type=Path)
    cli.add_argument('--pictures', type=Path, help='Private JSON: P1,P2,P4,E,Rf,Ra,Rb -> local paths')
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    spec = read(HERE.parents[1]/'anime-character-drawing/examples/style-rulers.json')
    pictures = read(args.pictures) if args.pictures else {}
    cards, schedules, paths = {}, {}, {}
    for k, subject, folder in [('G', 'Gentian', args.gentian), ('R', 'Reen', args.reen)]:
        refs = read(HERE/subject.lower()/'verification.json')
        measurements = read(folder/'held.json')['results']
        paths[k] = folder/(subject+'.glb')
        cards[k], schedules[k] = {}, []
        for name in LABELS[k]:
            rec, score = refs[name], measurements[name]
            if rec['id'] != score['id'] or name != rec['id']:
                raise ValueError('Observation and shot IDs disagree')
            gate = frame(rec, score, spec[k]['unit_m'])
            cards[k][name] = (rec, score, gate)
            for mode in ('face', 'bare'):
                schedules[k].append(dict(**gate, name=name+'-'+mode, mode=mode))
    capture(paths, spec, args.out, schedules=schedules)
    for k in cards:
        board(k, args.out, cards[k], pictures)


if __name__ == '__main__':
    main()
