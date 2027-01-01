"""Compare a locked frontal opening, then check the delivered profile evidence.

This is a measurement diagram, not a portrait generator. All inputs are compact
model readings. The historical, clipped aperture is kept as a counterexample.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from charfit.camera import Camera
from charfit.sheetplate import sheet, BLUE, CORAL, EM, FROST, GRID, INK
from charfit.sight import Sight


def intervals(runs, bounds):
    """Closed intervals of pixel centres; span is not a count of lit pixels."""
    a, b = bounds
    if any(x > y for x, y in runs) or any(x[1] >= y[0] for x, y in zip(runs, runs[1:])):
        raise ValueError('Use ordered, disjoint runs of pixel centres')
    kept = [(max(x, a), min(y, b)) for x, y in runs if x <= b and y >= a]
    if not kept:
        raise ValueError('No measurement in the sampling window')
    lo, hi = kept[0][0], kept[-1][1]
    return dict(bounds_px=[lo, hi], span_px=hi-lo, touches_edge=lo == a or hi == b,
                lit_samples=sum(y-x+1 for x, y in kept), runs=len(kept))


def measure(data):
    gate = data['gate']
    cols = data['plates']
    target = np.asarray(cols['H01']['iris_xy_px'])
    rows = gate['y_px']
    i = rows.index(gate['eye_row_px'])
    study = {}
    D0 = Sight.between(*target).span
    for name in ('H01', 'R2', 'Z'):
        centers = np.asarray(cols[name]['iris_xy_px'])
        ruler = Sight.between(*centers)
        delta = np.linalg.norm(centers-target, axis=1)
        bands = []
        for j, (y, runs) in enumerate(zip(rows, cols[name]['runs_px'], strict=True)):
            slot = intervals(runs, gate['roi_px'])
            if slot['touches_edge']:
                raise ValueError(f'{name} row {y}: remeasure beyond the edge first')
            d = 0 if name == 'H01' else slot['span_px'] - study['H01']['rows'][j]['span_px']
            bands.append(dict(y_px=y, old_window=intervals(runs, gate['old_roi_px']),
                              change_px=d, change_D0=d/D0, **slot))
        row = bands[i]
        # X differences on the fixed horizontal scanline, not distances
        # to a canthus. The symbol on the iris is not the centre of the globe.
        margins = (centers[:, 0]-row['bounds_px'])*[1, -1]
        dx = max(abs(q['change_px']) for q in bands)
        ends = np.array([b['bounds_px'] for b in bands])
        if name == 'H01':
            reference_ends = ends
        shift = np.abs(ends-reference_ends).max()
        passed = (dx <= gate['max_span_error_px'] and shift <= gate['max_span_error_px']
                  and delta.max() < gate['max_center_error_px'])
        study[name] = dict(rows=bands, iris_distance_px=ruler.span, iris_shift_px=delta.tolist(),
                           eye_row_span_px=row['span_px'], margin_x_px=margins.tolist(),
                           margin_x_D=(margins/ruler.span).tolist(),
                           max_row_error_px=dx, max_edge_error_px=int(shift), within_front_gate=bool(passed))
    return study


def rails(data, yaw=0.):
    """Keep model depth and eyelid closure separate from the visible ink runs."""
    g, r = data['gate'], data['rail']
    width, height = g['size_px']
    cam = Camera(height/g['span_U'], ((width-1)/2, (height-1)/2), yaw=yaw)
    k = np.asarray(r['knots'])
    t = np.linspace(0., 1., 151)
    x = k[0, 0] + t * (k[-1, 0]-k[0, 0])
    heights = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)(x).T
    z0, z1, arch = r['z_in_out_bend']
    z = (1-t)*z0 + t*z1 + 4*arch*t*(1-t)
    local = np.array([[np.c_[s*x, y, z] for y in heights] for s in (-1, 1)])
    xyz = local*r['scale_to_U'] + r['origin_U']
    return cam.project(xyz-g['center_U'])


def plate(data, study, projected):
    gate = data['gate']
    page, line, text, _poly, dot = sheet((1750, 1150),
        'Z     /     GLM   +   What changed between the temple locks?',
        'One orthographic gate.   Horizontal bands: light skin or sclera.   Thin rails: model aperture guide.   Blue dots: fitted iris centres, not star glints.')
    colors = (BLUE, CORAL, EM)
    versions = ('H01', 'R2', 'Z')
    a, b = gate['roi_px']
    scale = 475./(b-a)
    y0 = gate['eye_row_px']
    for j, (name, color, label) in enumerate(zip(versions, colors, ('Selected', 'Wide study', 'Delivery'))):
        left = 40+565*j
        item = study[name]
        text(left, 140, f'{name}     /     {label}', 24, color)
        text(left+430, 141, f"{item['eye_row_span_px']} px", 23, color)
        line([(left, 185), (left+534, 185)], GRID)
        def paper(p):
            return (np.asarray(p)-[a, y0])*scale + [left+50, 290]
        for x in (a, b, (a+b)/2):
            line(paper([[x, y0-38], [x, y0+96]]), GRID, 1)
        for upper, lower, _ in projected:
            line(paper(upper), INK, 3)
            line(paper(lower), INK, 1)
        baseline = 0
        for k, y in enumerate(gate['y_px']):
            _, v = paper([a, y])
            # Stagger the labels, not the measured station positions.
            baseline = max(v, baseline+18)
            text(left, baseline-9, str(y), 15, INK)
            line([(left+31, baseline), (left+50, v)], FROST, 1)
            line(paper([[a, y], [b, y]]), GRID, 1)
            for x, z in data['plates'][name]['runs_px'][k]:
                line(paper([[x, y], [z, y]]), color, 5)
                if x == z:
                    dot(paper([x, y]), 2, color)
        for p in data['plates'][name]['iris_xy_px']:
            dot(paper(p), 6, BLUE)
        text(left, 482, 'Iris distance   %.2f px' % item['iris_distance_px'], 19)
        text(left, 518, 'Centre to outer light   %.2f  /  %.2f px' % tuple(item['margin_x_px']), 18, color)
    line([(38, 567), (1712, 567)], INK)
    text(40, 597, '01    /    Horizontal spans   [px]', 23)
    text(40, 649, 'row', 17)
    for j, label in enumerate(['H01', 'R2', 'Z', 'R2 - H01', 'Z - H01']):
        text(132+86*j, 649, label, 16, (BLUE, CORAL, EM, CORAL, EM)[j])
    for i, y in enumerate(gate['y_px']):
        v = 693 + 39*i
        line([(40,v-8), (561,v-8)], GRID, 1)
        text(40, v, str(y), 17)
        value = [study[k]['rows'][i]['span_px'] for k in versions]
        for j, n in enumerate(value+[value[1]-value[0],value[2]-value[0]]):
            text(132+86*j, v, str(n) if j < 3 or n == 0 else f'{n:+d}', 18, (BLUE, CORAL, EM, CORAL, EM)[j])
    text(619, 597, '02    /    Near eye   +   meeting line', 23)
    text(619, 640, 'Model rails before occlusion    /    fixed scale', 17, BLUE)
    for j, yaw in enumerate((0, -45, -90)):
        shape = rails(data, yaw)[1]  # anatomical L
        middle = shape[0, len(shape[0])//2, 0]
        # Translate each cut for display only. Same units in both axes.
        uv = (shape-[middle, y0])*1.76 + [937, 714+99*j]
        text(619, 708+99*j, (f'{yaw:+d}' if yaw else '0')+' deg', 19)
        line(uv[0], INK, 4); line(uv[1], BLUE, 2); line(uv[2], EM, 2)
        for v in (0,-1):
            line([uv[0,v], uv[2,v]], CORAL, 2)
            dot(uv[2,v], 4, EM)
    text(1174, 597, '03    /    Iris first hits   [pixels]', 23)
    text(1174, 647, 'R     /     subject right', 17, BLUE)
    text(1480, 647, 'L     /     subject left', 17, EM)
    views = data['visibility']['bind']
    peak = np.max(np.asarray(views)[:,1:])
    if peak <= 0:
        raise ValueError('No iris data in the open-eye views')
    weight = 162./peak
    for i, (yaw, br, r, bl, l) in enumerate(views):
        v = 693+31*i
        text(1174, v-9, f'{yaw:+d}' if yaw else '0', 17)
        for x, bare, live, col in [(1240, br, r, BLUE), (1480, bl, l, EM)]:
            line([(x,v),(x+162,v)], GRID, 1)
            for n, ink in ((bare,FROST),(live,col)):
                if n: line([(x,v),(x+weight*n,v)],ink,10)
            text(x+170, v-9, str(live), 16)
    line([(38, 989), (1712, 989)], INK)
    old = study['R2']['rows'][gate['y_px'].index(y0)]['old_window']
    flag = 'edge hit: lower bound' if old['touches_edge'] else 'inside crop'
    text(40, 1018, f"At y = {y0} the narrow crop reads {old['span_px']} px for R2   /   {flag}.   Check both ends before changing the face.", 21, CORAL)
    text(40, 1067, 'The lid guide is not a visibility mask. Pale bars show head-only cap area; solid bars include depth occlusion by the final assembly.', 18, BLUE)
    text(40, 1101, 'These same-design readings diagnose a revision. They are not held-out artwork, a skull diameter, or a general beauty score.', 18)
    return page


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--table', type=Path, default=HERE/'window.json',
                     help='Same locked camera and 3-stage layout as window.json')
    args = cli.parse_args()
    data = json.loads(args.table.read_text(encoding='utf-8-sig'))
    result = measure(data)
    projected = rails(data)
    shift = projected[:, 2, [0,-1], 1]-projected[:, 0, [0,-1], 1]
    book = dict(id=data['id'], source='registered model readings; not independent original drawings',
                gate=data['gate'], images=result, corners_down_on_closure_px=shift.tolist(),
                recorded_first_hits=data['visibility'])
    paper = plate(data, result, projected)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'study.json').write_text(json.dumps(book, indent=2, allow_nan=False)+'\n', encoding='utf8')
    paper.save(args.out/'window.png')
    for key, entry in result.items():
        print(key, 'eye row:', entry['eye_row_span_px'], 'px; within frontal limits:', entry['within_front_gate'])


if __name__ == '__main__':
    main()
