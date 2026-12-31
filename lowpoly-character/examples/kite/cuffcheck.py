"""Kite sleeve and glove readings at frozen drawing cameras.

python -B cuffcheck.py PLAN STAND.glb I00.glb I04.glb --out NEW
Inspect summary.json and measures.json together. These are descriptive
cross-costume differences, not an independent anthropometric test.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from foldcheck import HAND, PAIR, SAMPLES, SLEEVE, View, read, ring, rounded
from charbuild.surfaces import first_hit
from charbuild.visibility import front_map


# Frozen production registrations; nothing here comes from matching cuffs.
# (native u, native row, px/B, heading). Standing origins are X=Z=v=0.
# The two key origins are neck entries; headings come from pose_marks.
CAMERAS = {
    'F': (271.50, 0., 1., 0.),
    'SL': (634.00, 0., 1., -90.),
    'B': (0., 0., 1., 180.),  # only local B coordinates, no observed window
    'SR': (1525.56, 0., 1., 90.),
    'I00': (436.5, 407., .9423527528343351, None),
    'I04': (496.5, 347., 1.6380201132278673, None),
}


def visible(view, probes):
    """Probes already lie on triangles, including tangent edges and poles.

    A probe is hidden only if a nearer surface cuts its ray. Restrict
    triangles by the bounding rectangle of these rays, never by owner.
    """
    tri, xy = view.p[view.f, :2], probes[:, :2]
    keep = ((tri.max(1) >= xy.min(0)-1e-5) & (tri.min(1) <= xy.max(0)+1e-5)).all(1)
    top = view.p[:, 2].max()+5.
    rays = np.column_stack((xy, np.full(len(xy), top)))
    d, idx, _ = first_hit(rays, np.tile([0., 0., -1.], (len(rays), 1)), view.p, view.f[keep])
    return ~((idx >= 0) & (top-d > probes[:, 2]+1.e-4))


def edge_samples(view, side, lip):
    """Follow material interfaces of the exported shell, not vertex order."""
    p, f, m = view.mesh[SLEEVE+side]
    if lip:
        loop = ring(p, f, m, 'linen', 'sock_fold')
    else:
        # The visible dark-to-pale change is BELOW the dark binding seam.
        tags = np.where(np.isin(m, ('white', 'linen')), 'pale', m)
        loop = ring(p, f, tags, 'jacket', 'pale')
    nodes = set(map(tuple, loop))
    xyz, index, weld = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    take = np.array([tuple(row) in nodes for row in xyz])
    face = weld[f]
    edges = np.column_stack((face.ravel(), np.roll(face, 1, axis=1).ravel()))
    e = np.unique(np.sort(edges[take[edges].all(1)], axis=1), axis=0)
    if len(e) != len(loop):
        raise ValueError('Ambiguous cuff interface on '+side)
    seg = p[index[e]]
    n = np.maximum(1, np.ceil(np.linalg.norm(seg[:, 1, :2]-seg[:, 0, :2], axis=1)*SAMPLES).astype(int))
    return np.unique(np.vstack([np.linspace(a, b, count+1)
                                for (a, b), count in zip(seg, n)]), axis=0)


def caps(view, side):
    """Only the neutral Kite glove uses this five-pole observation rule."""
    p, f, _ = view.mesh[HAND+side]
    _, index, weld = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    poles = p[index[np.bincount(weld[f].ravel()) == 12]]
    if len(poles) != 5:
        raise ValueError('Expected five welded twelve-face glove caps')
    return poles[np.argsort(poles[:, 0])]


class Window:
    """Native pixel and quarter-pixel rays; inclusive reference crop."""
    def __init__(self, view, frame, origin, scale):
        self.origin, self.scale = origin, scale
        self.ids = view.ids
        self.box = np.asarray(frame['window_px'])
        x, y, x1, y1 = self.box
        size = (SAMPLES*(x1-x)+1, SAMPLES*(y1-y)+1)
        self.owner, _ = front_map(view.points, view.f, view.tags, size, SAMPLES*scale,
                                  (origin-self.box[:2])*SAMPLES)

    def locate(self, p):
        uv = self.origin+p[:, :2]*self.scale
        inside = ((self.box[:2] <= uv) & (uv <= self.box[2:])).all(1)
        return uv[inside]

    def section(self, name, v):
        """First and last geometric hits at the reference row."""
        u = np.flatnonzero(self.owner[(v-self.box[1])*SAMPLES] == self.ids[name])
        return self.box[0]+u[[0, -1]]/SAMPLES if len(u) else None

    def runs(self, names, v, limits):
        """Integer samples inside the specified half-open native mask."""
        x, y = self.box[:2]
        left, right = limits
        row = self.owner[(v-y)*SAMPLES, (left-x)*SAMPLES:(right-x)*SAMPLES:SAMPLES]
        hit = np.isin(row, [self.ids[k] for k in names])
        breaks = np.flatnonzero(np.diff(np.r_[False, hit, False])).reshape(-1, 2)
        return (breaks+[left, left-1]).tolist()

    def gap(self, limits):
        """Smallest non-cuff run separating two visible cuffs on one row."""
        u, w = (np.asarray(limits)-self.box[0])*SAMPLES
        a = self.owner[:, u:w]
        j, i = np.nonzero(np.isin(a, [self.ids['cuff.R'], self.ids['cuff.L']]))
        across = (np.diff(j) == 0) & (np.diff(a[j, i]) != 0)
        return (np.diff(i)[across].min()-1)/SAMPLES if across.any() else None


def reading(observed, projected, error=None):
    row = dict(observed=observed, projected=projected)
    if error is not None:
        row['readout_px'] = error
    if observed is None or projected is None:
        row['delta'] = None
    else:
        row['delta'] = np.asarray(projected)-np.asarray(observed)
        if np.ndim(row['delta']) == 0:
            row['delta'] = float(row['delta'])
    return row


def trace(points, ref, name):
    src = np.asarray(ref[name])
    ends, angle, closest, dist = None, None, None, None
    if len(points):
        ends = points[[points[:, 0].argmin(), points[:, 0].argmax()]]
        dx, dy = ends[1]-ends[0]
        if dx > 0:
            angle = np.degrees(np.arctan2(dy, dx))
        # No correspondences in cloth material space. Keep every marked
        # source point, even beyond a shortened or partly occluded arc.
        k = np.linalg.norm(src[:, None]-points, axis=2).argmin(1)
        closest = points[k]
        dist = np.linalg.norm(src-closest, axis=1)
    return dict(centreline_px=reading(src, closest, ref['edge_unc_px']),
                nearest_distances_px=dist, visible_samples=len(points),
                rms_px=np.sqrt(np.mean(dist**2)) if dist is not None else None,
                ends_px=reading(src[[0, -1]], ends, ref['edge_unc_px']),
                angle_deg=reading(ref[name+'_angle_deg'], angle))


def hand_rows(win, side, ref, points, short):
    """Compare visible terminal groups in u order, never a mirrored hand."""
    got = points if len(points) == len(ref['tips']) else None
    tip = points[points[:, 1].argmax()] if len(points) else None
    passage = win.section(HAND+side, ref['passage'][0][1])
    width = drop = lean = position = None
    if passage is not None:
        width = np.ptp(passage)
        position = np.column_stack((passage, [ref['passage'][0][1]]*2))
        if tip is not None:
            dx, drop = tip-position.mean(0)
            lean = np.degrees(np.arctan2(dx, drop))
    scans = []
    for v, bright in ref['scans']:
        hits = win.runs([HAND+side], v, ref['scan_u_half_open'])
        scans.append(dict(v=v, bright_runs=bright, visible_glove_runs=hits,
                          count_difference=len(hits)-len(bright)))
    e = ref['tip_unc_px']
    return dict(tip_px=reading(ref['tip'], tip, e), visible_caps_px=points,
                ordered_tips_px=reading(ref['tips'], got, e),
                short_candidate_px=reading(ref['thumb'], short, e),
                passage_px=reading(ref['passage'], position),
                width_px=reading(ref['width_px'], width, ref['width_unc_px']),
                drop_px=reading(ref['drop_px'], drop, ref['drop_unc_px']),
                lean_deg=reading(ref['lean_deg'], lean),
                scan_u_half_open=ref['scan_u_half_open'], light_not_geometry=scans)


def side_rows(view, win, side, ref):
    loops = [edge_samples(view, side, lip) for lip in (False, True)]
    if ref['hand'] is not None:
        loops.append(caps(view, side))
    rays = visible(view, np.vstack(loops))
    clear = np.split(rays, np.cumsum(list(map(len, loops)))[:-1])
    seen = [win.locate(p[ok]) for p, ok in zip(loops, clear)]
    join, lip = seen[:2]
    hand = None
    if ref['hand'] is not None:
        i = loops[2][:, 1].argmin()
        short = win.locate(loops[2][[i]]) if clear[2][i] else []
        hand = hand_rows(win, side, ref['hand'], seen[2], short[0] if len(short) else None)
    rows = []
    for v, left, right in ref['forearm']:
        span = win.section('arm.'+side, v)
        rows.append(dict(v=v, ends_px=reading([left, right], span, ref['edge_unc_px']),
                         width_px=reading(right-left, np.ptp(span) if span is not None else None)))
    return dict(join=trace(join, ref, 'join'), lip=trace(lip, ref, 'lip'), forearm=rows,
                lip_low_v=reading(ref['lip_low_v'], lip[:, 1].max() if len(lip) else None,
                                  ref['edge_unc_px']), hand=hand)


def pair_rows(win, ref, data):
    bounds = ref['mask_u_half_open']
    ends = [data[s]['join']['ends_px']['projected'] for s in ('R', 'L')]
    dx = None
    if all(e is not None for e in ends):
        dx = ends[1][:, 0].mean()-ends[0][:, 0].mean()
    spans, cuts = [], []
    cuffs = ['cuff.R', 'cuff.L']
    for v, left, right in ref['white_rows']:
        groups = win.runs(cuffs, v, bounds)
        fringe = [groups[0][0], groups[-1][1]] if groups else None
        if fringe is not None:
            spans.append(fringe[1]-fringe[0])
        cuts.append(dict(v=v, bright_vs_cuff_px=reading([left, right], fringe, ref['edge_unc_px']),
                         cuff_runs=groups, glove_runs=win.runs([HAND+'L', HAND+'R'], v, bounds)))
    return dict(mask_u_half_open=bounds, white_rows=cuts, join_dx_px=reading(ref['join_dx_px'], dx),
                span_px=reading(ref['span_px'], max(spans) if spans else None, ref['span_unc_px']),
                gap_proxy_px=reading(ref['gap_px'], win.gap(bounds)))


def inspect_view(plan, path, key, pose, source):
    u, row, scale, yaw = CAMERAS[key]
    grid = pose['grid'].copy()
    if yaw is None:
        yaw = pose['poses'][key]['yaw_deg']
        row -= scale*grid['neck_xvz'][1]
    else:
        grid['neck_xvz'] = [0., 0., 0.]
    view = View(plan, path, yaw, grid, None)
    info = dict(model=path.name, yaw_deg=yaw, triangles=len(view.f), visible_B2={})
    for term in ('arm.', 'cuff.', HAND):
        for s in 'RL':
            name = term+s
            info['visible_B2'][name] = np.count_nonzero(view.owners == view.ids[name])/SAMPLES**2
    if key == 'B':
        info['unmatched'] = 'Back drawing: locks conceal hands and cuffs. Model areas only.'
        return info, None

    ref = source['views'][key]
    win = Window(view, ref, np.array([u, row]), scale)
    info.update(window_px=ref['window_px'], size_px=ref['size_px'], sides={},
                origin_at_v0_px=[u, row], px_per_B=scale)
    detail = dict(sides={}, pair=None)
    for s, side in ref['sides'].items():
        d = side_rows(view, win, s, side)
        detail['sides'][s] = d
        result = {}
        for label in ('join', 'lip'):
            result[label+'_rms_px'] = d[label]['rms_px']
            result[label+'_angle_delta_deg'] = d[label]['angle_deg']['delta']
        result['lip_low_delta_px'] = d['lip_low_v']['delta']
        widths = [r['width_px']['delta'] for r in d['forearm']]
        valid = [abs(w) for w in widths if w is not None]
        result.update(forearm_rows=len(widths), missing_rows=len(widths)-len(valid),
                      forearm_width_mae_px=np.mean(valid) if valid else None)
        hand = d['hand']
        if hand is None:
            result['hand'] = 'No unambiguous reference hand. No glove fit score.'
        else:
            result['hand'] = dict(visible_caps=len(hand['visible_caps_px']),
                                  marked_groups=len(hand['ordered_tips_px']['observed']),
                                  tip_delta_px=hand['tip_px']['delta'],
                                  width_delta_px=hand['width_px']['delta'],
                                  drop_delta_px=hand['drop_px']['delta'])
        info['sides'][s] = result
    if ref['pair'] is not None:
        pair = pair_rows(win, ref['pair'], detail['sides'])
        detail['pair'] = pair
        info['pair'] = {k: pair[k] for k in ('join_dx_px', 'span_px', 'gap_proxy_px')}
        info['pair']['missing_white_rows'] = sum(
            z['bright_vs_cuff_px']['projected'] is None for z in pair['white_rows'])
    return info, detail


NOTES = [
    'Static GLB default worlds. Opaque triangles minus Stroke.* and corneas. No model builder or fit.',
    'Standing F: x=X, SL: x=-Z, SR: x=Z. Key yaw and pivot follow pose_marks. B only tests visibility.',
    'L is character left. Compare the near profile only. Key sleeve sides follow the source joins, not hand order.',
    'Native integer centres. Right minus left; delta = projected minus observed. Readout is not a pass band.',
    'Whole-view areas use 4 rays per B per axis. Window cuts use 4 rays per native px along each axis.',
    'Join: jacket-to-pale material edge below the binding. Lip: outer linen-to-return fold edge.',
    'Sample each edge at <=0.25 B projected spacing; reject any ray hitting a closer surface by over 0.0001 B.',
    'Trace RMS is one-way nearest visible sample distance at all supplied points. Endpoint chords use visible x extrema.',
    'Tip = lowest visible twelve-face finger cap. Pair tips by x only at equal count. Short cap is not an anatomical ID.',
    'Passage and sleeve spans are outermost hits at the given row. They may include internal holes or end in occlusion.',
    'Integer masks compare label support, NOT ink or brightness. Bright runs do not prove finger gaps. Do not pool them.',
    'Pair span uses only listed rows with a cuff hit. Glove runs are separate. Gap proxy is a minimum horizontal run, not contact.',
    'Null means missing or non-comparable, not a zero miss. Opposite profiles and overlapping cuts are not independent.'
]


def measure(plan, stand, i00, i04):
    root = PAIR/'anime-character-drawing/examples'
    source, pose = read(root/'cuff_readings.json'), read(root/'pose_marks.json')
    if (plan.get('id') != 'Kite' or plan.get('schema') != 'charfit.plan/1'
            or source.get('schema') != 'kite.cuff-readings/1' or pose.get('schema') != 'kite-poses/1'):
        raise ValueError('Expected calibrated Kite plan, cuff readings and pose marks')
    summary = dict(schema='kite.cuffcheck/1', notes=NOTES, views={})
    rows = {}
    for key in CAMERAS:
        path = {'I00': i00, 'I04': i04}.get(key, stand)
        summary['views'][key], rows[key] = inspect_view(plan, path, key, pose, source)
    files = rounded(dict(summary=summary, measures=rows))
    for key, info in summary['views'].items():
        if key != 'B':
            for field in ('px_per_B', 'yaw_deg', 'origin_at_v0_px'):
                files['summary']['views'][key][field] = info[field]
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('plan', 'stand', 'i00', 'i04'):
        cli.add_argument(arg, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('--out must be a new directory')
    files = measure(read(args.plan), args.stand, args.i00, args.i04)
    text = {k: json.dumps(v, indent=2, allow_nan=False)+'\n' for k, v in files.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for key, value in text.items():
        (args.out/(key+'.json')).write_text(value, encoding='utf8', newline='\n')
    print(f'Four standing cameras and two static keys; inspect {args.out}/summary.json and measures.json')


if __name__ == '__main__':
    main()
