"""Cut a turnaround sheet into keyed views and print silhouette measurements.

python sheet.py SHEET.png --out DIR --views front,left,back,right [--prefix body.] [--axis front=286,left=640]

Writes DIR/<prefix><view>.png (cut-out RGBA), DIR/<prefix><view>.fill.png (ink-free colour bled
outwards, for opaque faces), DIR/<prefix><view>.grid.jpg (2x, labelled in world units) and DIR/views.json.
World units are sheet pixels: x right in the front view, y towards the back, z up from the foot line.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def key(rgb, tol, hole):
    border = np.concatenate([rgb[:6].reshape(-1, 3), rgb[-6:].reshape(-1, 3), rgb[:, :6].reshape(-1, 3), rgb[:, -6:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    flat = np.abs(rgb.astype(int) - bg).max(axis=2)
    near = flat <= tol
    lab, _ = ndimage.label(near)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    out = np.isin(lab, edge[edge > 0])
    sizes = np.bincount(lab.ravel())
    for i in np.nonzero(sizes >= hole)[0]:
        if i and i not in edge and flat[lab == i].mean() <= 2.5:
            out |= lab == i
    return ~out, bg


def bleed(rgb, solid, ink):
    core = ndimage.binary_erosion(solid, iterations=ink)
    idx = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    return rgb[idx[0], idx[1]]


def grid(cut, name, mid, foot, scale=2, step=20):
    a = cut[..., 3:].astype(float) / 255
    im = (cut[..., :3] * a + np.array([120, 160, 110.]) * (1 - a)).astype(np.uint8)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    sign = -1 if name in ('back', 'right') else 1
    over = im.copy()
    marks = []
    for u in range(-600, 601, step):
        c = int(round((mid + sign * u) * scale))
        if 0 <= c < im.shape[1]:
            cv2.line(over, (c, 0), (c, im.shape[0]), (0, 0, 255) if u % 100 == 0 else (200, 120, 0), 1)
            marks += [(str(u), (c + 2, r)) for r in range(12, im.shape[0], 320)] if u % 40 == 0 else []
    for z in range(0, 2001, step):
        r = int(round((foot - z) * scale))
        if 0 <= r < im.shape[0]:
            cv2.line(over, (0, r), (im.shape[1], r), (0, 0, 255) if z % 100 == 0 else (200, 120, 0), 1)
            marks += [(str(z), (c, r - 2)) for c in (2, im.shape[1] // 2, im.shape[1] - 34)] if z % 40 == 0 else []
    im = cv2.addWeighted(over, 0.45, im, 0.55, 0)
    for text, at in marks:
        cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sheet')
    ap.add_argument('--out', required=True)
    ap.add_argument('--views', default='front,left,back,right')
    ap.add_argument('--prefix', default='')
    ap.add_argument('--axis', default='', help='view=column in sheet pixels, comma separated')
    ap.add_argument('--foot', type=float, help='row of the foot line in sheet pixels')
    ap.add_argument('--tol', type=int, default=7)
    ap.add_argument('--hole', type=int, default=260, help='smallest enclosed background gap, in pixels')
    ap.add_argument('--ink', type=int, default=4, help='outline width stripped before bleeding')
    ap.add_argument('--step', type=int, default=25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rgb = cv2.imdecode(np.fromfile(a.sheet, np.uint8), cv2.IMREAD_COLOR)
    solid, bg = key(rgb, a.tol, a.hole)
    lab, _ = ndimage.label(ndimage.binary_dilation(solid, iterations=3))
    boxes = [(s[1].start, s[1].stop, s[0].start, s[0].stop) for s in ndimage.find_objects(lab)]
    boxes = sorted(b for b in boxes if (b[3] - b[2]) > rgb.shape[0] * 0.4)
    names = a.views.split(',')
    if len(boxes) != len(names):
        raise SystemExit(f'found {len(boxes)} figures {boxes}, expected {len(names)}')
    axis = dict(p.split('=') for p in a.axis.split(',') if p)
    figures = np.zeros_like(solid)
    for x0, x1, y0, y1 in boxes:
        figures[y0:y1, x0:x1] = solid[y0:y1, x0:x1]
    foot = a.foot if a.foot is not None else float(np.nonzero(figures.any(axis=1))[0].max() + 1)
    path = out / 'views.json'
    meta = json.loads(path.read_text('utf-8')) if path.exists() else {}
    for name, (x0, x1, y0, y1) in zip(names, boxes):
        x0, y0 = max(0, x0 - 24), max(0, y0 - 24)
        x1, y1 = min(rgb.shape[1], x1 + 24), min(rgb.shape[0], y1 + 24)
        crop, mask = rgb[y0:y1, x0:x1], figures[y0:y1, x0:x1]
        soft = cv2.GaussianBlur(mask.astype(np.float32) * 255, (0, 0), 0.7)
        cut = np.dstack([bleed(crop, mask, 1), soft.astype(np.uint8)])
        label = a.prefix + name
        cv2.imencode('.png', cut)[1].tofile(out / f'{label}.png')
        cv2.imencode('.png', bleed(crop, mask, a.ink))[1].tofile(out / f'{label}.fill.png')
        cols = np.nonzero(mask[int(mask.shape[0] * 0.8):].any(axis=0))[0]
        mid = float(axis.get(name, x0 + (cols.min() + cols.max() + 1) / 2))
        cv2.imencode('.jpg', grid(cut, name, mid - x0, foot - y0))[1].tofile(out / f'{label}.grid.jpg')
        meta[label] = {'view': name, 'axis': mid - x0, 'foot': foot - y0, 'size': [int(x1 - x0), int(y1 - y0)]}
        top = foot - y0 - np.nonzero(mask.any(axis=1))[0].min()
        print(f'\n{label}: sheet columns {x0}-{x1}, axis {mid:.1f}, foot {foot:.0f}, height {top:.0f}')
        sign = -1 if name in ('back', 'right') else 1
        for z in range(int(top) // a.step * a.step, -1, -a.step):
            row = min(int(round(foot - y0 - z)), mask.shape[0] - 1)
            edges = np.flatnonzero(np.diff(np.r_[0, mask[row].astype(int), 0]))
            spans = [sorted((sign * (s + x0 - mid), sign * (e + x0 - mid))) for s, e in zip(edges[::2], edges[1::2]) if e - s > 3]
            if spans:
                print(f'  z {z:4d}  ' + '  '.join(f'{s:.0f}..{e:.0f}' for s, e in sorted(spans)))
    path.write_text(json.dumps(meta, indent=1), 'utf-8')
    print(f'\nbackground {bg[::-1].astype(int).tolist()}, {len(names)} views -> {out}')


main()
