"""Compare two registered Kite passes, one native-size PNG per named view.

python -B ridgeplates.py A_FOLDER B_FOLDER --out NEW_FOLDER
Each folder contains views.json and planes/{name}-{clay,ink,beauty}.png.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

from folio import read, label, PAPER, INK, TEAL, RED, GRAY


STAGES = ('clay', 'ink', 'beauty')


def gates(root):
    rows = read(root / 'views.json')
    if not rows:
        raise ValueError('Empty camera list: ' + str(root))
    result, seen = {}, set()
    for row in rows:
        k = row['name']
        if not k or k.casefold() in seen or any(c in k for c in '/\\:#'):
            raise ValueError('Invalid or repeated view name: ' + k)
        seen.add(k.casefold())
        v = {key: row[key] for key in ('size', 'anchor', 'span', 'yaw', 'pitch', 'roll', 't')}
        v.update(clip=row.get('clip', 0), eyes_neutral=row.get('eyes_neutral', False))
        if (len(v['size']) != 2 or not all(type(n) is int and n > 0 for n in v['size'])
                or len(v['anchor']) != 3 or v['span'] <= 0 or v['clip'] != 0 or v['t'] < 0
                or not np.isfinite([*v['anchor'], v['span'], v['yaw'], v['pitch'], v['roll'], v['t']]).all()):
            raise ValueError('Invalid stage gate: ' + k)
        result[k] = v
    return result


def capture(root, k, v):
    """PNG stamps corroborate frame and provenance, not the camera matrix."""
    images, stamps = [], set()
    for stage in STAGES:
        path = root / 'planes' / f'{k}-{stage}.png'
        with Image.open(path) as p:
            if p.format != 'PNG' or p.mode != 'RGBA' or list(p.size) != v['size']:
                raise ValueError(f'Wrong gate size or mode: {path}')
            if int(p.info.get('Frame', -1)) != int(v['t'] * 24):
                raise ValueError(f'Missing or inconsistent Blender frame: {path}')
            stamps.add(tuple(p.info.get(q) for q in ('File', 'Scene', 'Camera')))
            if p.getchannel('A').getbbox() is None:
                raise ValueError(f'Empty pass: {path}')
            if stage != 'beauty':
                r = p.getchannel('R')
                if any(ImageChops.difference(r, p.getchannel(c)).getextrema()[1] > 1 for c in 'GB'):
                    raise ValueError(f'Unexpected colour on {stage}: {path}')
            images.append(p.copy())
    if len(stamps) != 1:
        raise ValueError(f'Mixed Blender sources: {root} / {k}')
    if ImageChops.difference(images[1].getchannel('A'), images[2].getchannel('A')).getbbox():
        raise ValueError(f'Ink and cel silhouettes disagree: {root} / {k}')
    return images


def edge(alpha):
    """First half-coverage crossing per row. Exclude clipped and empty rows."""
    inside = alpha >= 128
    x = inside.argmax(axis=1)
    y = np.flatnonzero(inside.any(axis=1) & (x > 0))
    lo = alpha[y, x[y]-1].astype(float)
    hi = alpha[y, x[y]]
    result = np.full(len(x), np.nan)
    result[y] = x[y]-1 + (127.5-lo)/(hi-lo)
    return result


def coverage(a, b):
    """Colour only actual changed alpha pixels; do not dilate thin changes."""
    left, right = [np.asarray(im.getchannel('A'), dtype=np.int16) for im in (a, b)]
    delta = right - left
    image = Image.new('RGB', a.size, '#FDFCF9')
    relief = ImageOps.colorize(a.getchannel('R'), '#909BAF', '#E4E9EF')
    image.paste(relief, mask=a.getchannel('A'))
    labels = []
    for sign, color, tag in ((-1, RED, 'LOSS'), (1, TEAL, 'GAIN')):
        changed = sign*delta > 0
        image.paste(color, (0, 0, *a.size), Image.fromarray(changed))
        labels.append(f'{tag}   {sign*delta[changed].sum()/255:.2f} px^2')
    # Both distances measured from their own image edge: positive = outward.
    sides = (edge(left)-edge(right), edge(left[:, ::-1])-edge(right[:, ::-1]))
    return image, labels, sides


def profile(width, sides, font):
    """The y axis is the native raster row; x is a labelled displacement plot."""
    h = len(sides[0])
    chart = Image.new('RGB', (width, h), '#FCFBF8')
    d = ImageDraw.Draw(chart)
    magnitudes = np.abs(np.nan_to_num(sides))
    limit = max(1, int(np.ceil(magnitudes.max())))
    for y in range(100, h-10, max(100, h//600*100)):
        d.line((0, y, width-1, y), '#DDE0E6')
        label(d, width//2, y, str(y), font, GRAY, 'mm')
    peaks = []
    for center, tag, dist in zip((width//4, 3*width//4), ('L', 'R'), sides):
        radius = width // 6
        for x in (center-radius, center, center+radius):
            d.line((x, 0, x, h-1), '#D3D5DA', 2 if x == center else 1)
        valid = np.flatnonzero(np.isfinite(dist))
        for y in valid:
            dx = dist[y]
            d.line((center, y, center + round(radius*dx/limit), y),
                   TEAL if dx > 0 else RED if dx < 0 else INK)
        note = f'{tag}   {len(valid)}/{h} rows'
        if len(valid):
            i = valid[np.argmax(np.abs(dist[valid]))]
            note += f'    peak {dist[i]:+.2f} px' + (f' at y={i}' if dist[i] else '')
        peaks.append(note)
    return chart, limit, peaks


def plate(name, v, a, b, dest):
    w, h = v['size']
    cell = max(w, 480)
    u = cell/800
    pad, gap = round(42*u), round(20*u)
    width = 2*pad + 4*cell + 3*gap
    x = [pad+i*(cell+gap) for i in range(4)]
    y = [round(188*u), round(278*u)+h]
    board = Image.new('RGB', (width, y[1]+h+round(128*u)), PAPER)
    d = ImageDraw.Draw(board)
    def text(px, py, s, n=25, color=INK, align='la'):
        label(d, px, round(py), s, round(n*u), color, align)
    text(pad, 24*u, 'KITE    /    RIDGE STUDY    /    ' + name, 45)
    anchor = '    '.join(f'{q*1000:+.2f}' for q in v['anchor'])
    text(width//2, 39*u, 'ANCHOR   /   ' + anchor + ' mm', 24, GRAY, 'ma')
    pose = '    /    '.join(f"{key.upper()}  {v[key]:+.2f}" for key in ('yaw', 'pitch', 'roll'))
    text(width-pad, 37*u, pose + f"    /    F{v['t']*24:g}", 29, INK, 'ra')
    d.line((pad, round(97*u), width-pad, round(97*u)), INK, 2)
    overlay, labels, sides = coverage(a[0], b[0])
    chart, limit, peaks = profile(cell, sides, round(18*u))
    for row, (panels, tag, color) in enumerate(((a, 'A', RED), (b, 'B', TEAL))):
        top = y[row]
        for col, title in enumerate(('BARE CLAY', 'INK', 'CEL')):
            start = x[col]
            text(start, top-62*u, tag, 36, color)
            text(start+50*u, top-55*u, '/    '+title, 27)
            d.rectangle((start, top, start+cell-1, top+h-1), '#E9E8EA')
            p = panels[col]
            board.paste(p, (start+(cell-w)//2, top), p)
    right = width-pad
    text(x[3], y[0]-55*u, 'CLAY ALPHA', 27)
    text(x[3]+237*u, y[0]-53*u, labels[0], 23, RED)
    text(right, y[0]-53*u, labels[1], 23, TEAL, 'ra')
    board.paste(overlay, (x[3]+(cell-w)//2, y[0]))
    for pos, title in ((.25, 'LEFT'), (.75, 'RIGHT')):
        for offset, tick in ((-1, f'-{limit}'), (0, title+' / 0'), (1, f'+{limit} px')):
            text(x[3]+pos*cell+offset*(cell//6), y[1]-53*u, tick, 24, INK, 'ma')
    board.paste(chart, (x[3], y[1]))
    end = y[1]+h
    text(x[0], end+25*u, f"NATIVE   /   {w} x {h} px     {v['span']*1000:.2f} mm span", 24)
    text(x[1], end+25*u, peaks[0], 24)
    text(x[2], end+25*u, peaks[1], 24)
    text(x[3], end+25*u, 'B vs A displacement, not reference error.', 25, TEAL)
    text(x[0], end+70*u, 'Signed coverage change shown at full contrast. Row plot: outermost 50% alpha crossings, positive outward. Empty or clipped edges omitted. Rows start at 0.', 22, GRAY)
    board.save(dest / (name+'.png'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('a', type=Path)
    cli.add_argument('b', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    a, b = gates(args.a), gates(args.b)
    if a.keys() != b.keys():
        cli.error('Different shot lists: ' + ', '.join(sorted(a.keys() ^ b.keys())))
    for k, v in a.items():
        mismatch = [q for q in v if b[k][q] != v[q]]
        if mismatch:
            cli.error('Gate mismatch in ' + k + ': ' + ', '.join(mismatch))
    args.out.mkdir(parents=True, exist_ok=False)
    for k, v in a.items():
        plate(k, v, capture(args.a, k, v), capture(args.b, k, v), args.out)


if __name__ == '__main__':
    main()
