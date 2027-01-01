"""Compare existing paired native RGBA renders, without scaling or camera fits.

Input: view manifest (as in viewer.mjs), native render directory and film.py
directory. Supply the actual ruler length in metres and the predeclared limits.
This checks rendering consistency, not correspondence with a drawing.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts'))
from charfit.outline import compare_masks


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def gate_pair(native, web, v, ruler_m, limits):
    name = v['name']
    if not name or any(c in name for c in '/\\:#'):
        raise ValueError('Invalid shot label')
    images = []
    for folder in (native, web):
        with Image.open(folder/(name+'.png')) as im:
            if list(im.size) != v['size'] or im.mode != 'RGBA':
                raise ValueError('Expected unscaled RGBA windows: '+name)
            images.append(np.array(im))
    a, b = images
    valid = (a[:, :, 3] >= 253) & (b[:, :, 3] >= 253)
    if not valid.any():
        raise ValueError('No opaque common interior: '+name)
    errors = np.abs(a[valid, :3].astype(float)-b[valid, :3])
    mean = float(errors.mean())
    fail = ['colour'] if mean > limits['rgb8'] else []
    ruler_px = ruler_m*max(v['size'])/v['span']
    masks = [img[:, :, 3] >= 128 for img in images]
    edge = None
    if not all(m.all() for m in masks):
        edge = compare_masks(*masks, ruler_px=ruler_px)
        if edge['iou'] < limits['iou']:
            fail.append('silhouette')
        if max(edge[k]['p95_px'] for k in ('reference_to_candidate','candidate_to_reference')) > limits['px']:
            fail.append('boundary')
    return dict(ruler_px=ruler_px, common_rgb_px=int(valid.sum()), mean_abs_rgb8=mean,
                p95_abs_rgb8=float(np.percentile(errors, 95)), silhouette=edge, failures=fail)


def compare(views, native, web, ruler_m, **limits):
    data = read(web/'film.json')
    if (data['errors'] or data['requests'] or not data['closed'] or not views
            or list(data['states']) != [v['name'] for v in views]):
        raise ValueError('Expected a matching and closed film report')
    if not (np.isfinite([ruler_m, *limits.values()]).all() and ruler_m > 0. and
            0. < limits['iou'] <= 1. and limits['px'] >= 0. and 0. <= limits['rgb8'] <= 255.):
        raise ValueError('Use a positive ruler and declared limits')
    shots = {}
    for v in views:
        actual = data['states'][v['name']]
        if v.get('eyes_neutral') or any(not np.allclose(v[k], actual[k], atol=1.e-6, rtol=0.)
                for k in ('anchor','size','span','yaw','pitch','roll','clip','t')):
            raise ValueError('Camera or pose mismatch: '+v['name'])
        shots[v['name']] = gate_pair(native, web, v, ruler_m, limits)
    return dict(schema='registered-film/1', ruler_m=ruler_m, limits=limits,
                scope='Native illustration vs viewer. RGB8 inside alpha >=253, edges at alpha >=128. '
                      'Null edge means both crops were opaque throughout. No 2D art comparison.',
                shots=shots, failed=[k for k, r in shots.items() if r['failures']])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('views','native','web'):
        cli.add_argument(name, type=Path)
    for item in ('ruler-m','iou','px','rgb8'):
        cli.add_argument('--'+item, type=float, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    report = compare(read(args.views),args.native,args.web,args.ruler_m,iou=args.iou,px=args.px,rgb8=args.rgb8)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write('\n')
    print(len(report['shots']), 'paired film windows; findings:', report['failed'])
    raise SystemExit(int(bool(report['failed'])))
