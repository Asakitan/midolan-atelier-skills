"""Put orthographic renders next to the reference views and measure the silhouette gap.

python compare.py VIEWS_DIR RENDER_DIR OUT.jpg [--prefix body.] [--tag body_] [--views front,left] [--zoom u0,u1,z0,z1]

Overlay: grey = both, red = reference only (model too small), blue = model only (model too large).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

U, Z, PX = (-240, 240), (-20, 860), 2


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('refs')
    ap.add_argument('renders')
    ap.add_argument('out')
    ap.add_argument('--prefix', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--views', default='front,left,back')
    ap.add_argument('--zoom', help='u0,u1,z0,z1 in world units')
    a = ap.parse_args()
    meta = json.loads((Path(a.refs) / 'views.json').read_text('utf-8'))
    rows = []
    for view in a.views.split(','):
        info = meta[a.prefix + view]
        ref = read(Path(a.refs) / f'{a.prefix}{view}.png')
        shift = np.float32([[PX, 0, (-U[0] - info['axis']) * PX], [0, PX, (Z[1] - info['foot']) * PX]])
        size = ((U[1] - U[0]) * PX, (Z[1] - Z[0]) * PX)
        ref = cv2.warpAffine(ref, shift, size, flags=cv2.INTER_CUBIC)
        got = read(Path(a.renders) / f'{a.tag}{view}.png')
        r, g = ref[..., 3] > 127, got[..., 3] > 127
        mix = np.full((*r.shape, 3), 255, np.uint8)
        mix[r & g] = (200, 200, 200)
        mix[r & ~g] = (60, 60, 230)
        mix[g & ~r] = (230, 120, 40)
        print(f'{view:6s} overlap {(r & g).sum() / max(1, (r | g).sum()):.3f}  missing {(r & ~g).sum() / r.sum():.3f}  extra {(g & ~r).sum() / r.sum():.3f}')
        panels = []
        for im in (ref, got):
            k = im[..., 3:].astype(float) / 255
            panels.append((im[..., :3] * k + 255 * (1 - k)).astype(np.uint8))
        rows.append(panels + [mix])
    if a.zoom:
        u0, u1, z0, z1 = map(float, a.zoom.split(','))
        box = slice(int((Z[1] - z1) * PX), int((Z[1] - z0) * PX)), slice(int((u0 - U[0]) * PX), int((u1 - U[0]) * PX))
        rows = [[p[box] for p in row] for row in rows]
    sheet = np.hstack([np.hstack(row) for row in rows])
    k = min(1, 2600 / sheet.shape[1])
    sheet = cv2.resize(sheet, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', sheet, [1, 92])[1].tofile(a.out)


main()
