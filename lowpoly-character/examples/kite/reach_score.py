"""Read an exported raised-arm key through the locked drawing camera.

python -B reach_score.py PLAN.json L061.glb --out NEW_DIRECTORY
No posing, image matching, or registration fit. Default GLB state only.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bodycheck import PAIR, SIDES, HAND, SLEEVE, LEG, STAY, read, rounded
from foldcheck import View, ring, widest, comparison
from charbuild.visibility import front_map, section
from charbuild.motion import ortho_reach


EXAMPLE = PAIR/'anime-character-drawing/examples'
GRID = dict(neck_xvz=[0., 178., 11.], eye_v=135.)


class Chart:
    def __init__(self, controls):
        self.size = np.asarray(controls['size_px'])
        self.scale = controls['px_per_B']
        self.shift = np.asarray(controls['origin_px'])-self.scale*np.array([0., 178.])

    def px(self, xv):
        return None if xv is None else np.asarray(xv)*self.scale+self.shift

    def grid(self, uv):
        return (np.asarray(uv)-self.shift)/self.scale


def window(chart, points):
    """Align local 4x ray tiles to the supplied full-frame pixel centres."""
    lo, hi = chart.px(np.stack((points[:, :2].min(0), points[:, :2].max(0))))
    lo = np.maximum(0, np.floor(lo).astype(int)-1)
    hi = np.minimum(chart.size, np.ceil(hi).astype(int)+2)
    size = tuple(map(int, 4*(hi-lo)))
    return lo, (size, 4*chart.scale, 4*(chart.shift-lo)+1.5)


def covered(mask):
    h, w = mask.shape
    return mask.reshape(h//4, 4, w//4, 4).sum((1, 3)) >= 8


def angle(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


def chord(loop):
    """Longest projected rim chord; do not assume a hanging cuff."""
    uv = loop[:, :2]
    d = np.linalg.norm(uv[:, None]-uv[None, :], axis=-1)
    ends = uv[list(np.unravel_index(d.argmax(), d.shape))]
    return ends[np.argsort(ends[:, 1])]


def glove(view, side, chart):
    """Use topology to separate true cap neighbourhoods from knuckle edges."""
    name = HAND+side
    p, f, materials = view.mesh[name]
    pts, weld = np.unique(p.round(6), axis=0, return_inverse=True)
    t = weld[f]
    # This sewn glove uses a 36-edge opening and five 12-edge distal fans.
    degree = np.bincount(t.ravel(), minlength=len(pts))
    sock = np.bincount(t[materials == 'sock'].ravel(), minlength=len(pts))
    fingers = np.flatnonzero((degree == 12) & (sock == 12))
    base = np.flatnonzero(degree == 36)
    if len(fingers) != 5 or len(base) != 1:
        raise ValueError(f'Recheck the cap topology on {name}')
    root = pts[base[0]]
    axis = pts[fingers]-root
    ray = axis[np.linalg.norm(axis, axis=1).argmax(), :2]

    # The terminal fan alone is subpixel. Grow three edge rings around
    # the end pole to include the rounded pad, not the entire finger.
    tags = view.tags.copy()
    selected = tags == view.ids[name]
    first = len(view.names)
    ids = np.full(len(f), first)
    for index, pole in enumerate(fingers, 1):
        pad = np.array([pole])
        for _ in range(3):
            pad = np.unique(t[np.isin(t, pad).any(1)])
        ids[np.isin(t, pad).any(1)] = first+index
    tags[selected] = ids
    lo, tile = window(chart, p)
    all_hits = front_map(view.points, view.f, tags, *tile)[0]
    solo = front_map(p*[1., -1., 1.], f, ids, *tile)[0]
    area = 1./(4*chart.scale)**2
    visible = all_hits >= first

    def outer(samples):
        mask = covered(samples)
        x = np.flatnonzero(mask.any(0))
        if not len(x):
            return None
        i = x[-1] if side == 'L' else x[0]
        v = np.flatnonzero(mask[:, i])
        return lo+[i, (v[0]+v[-1])*.5]

    patches = []
    for label in range(first+1, first+6):
        m = all_hits == label
        tip = outer(m)
        if tip is not None:
            patches.append(dict(tip_px=tip, visible_B2=m.sum()*area))
    occluders, counts = np.unique(all_hits[(solo > 0) & ~visible], return_counts=True)
    hidden = {view.names[k]: cnt*area for k, cnt in zip(occluders, counts)}
    return dict(opening_proxy_B=root[:2], cap_local_B=root, opening_ray=view.owner_at(root[:2]),
                hand_direction=ray/np.linalg.norm(ray), outer_glove_px=outer(visible),
                outer_distal_px=outer(all_hits > first), visible_B2=visible.sum()*area,
                isolated_B2=np.count_nonzero(solo)*area, occluded_by_B2=hidden,
                terminal_patches=sorted(patches, key=lambda m:m['tip_px'][1]))


def readback(view, marks, chart):
    """Record all controls and measured geometry before opening the reserve."""
    width, peak = widest(view.mask('skirt'), view.zero)
    fit = dict(hem_span=comparison(marks['hem_span'], width))
    observations = dict(hem_peak=peak, low_skirt_row_B=view.landmark(view.mask('skirt'), True), sides={})
    for s in SIDES:
        sleeve = view.mesh[SLEEVE+s]
        seam = chord(ring(*sleeve, 'collar', 'midnight'))
        lip = chord(ring(*sleeve, 'linen', 'sock_fold'))
        hand = glove(view, s, chart)
        fit['seam.'+s] = comparison(marks['seam'][s], seam.mean(0))
        x, v = marks['ankles'][s]
        line, _ = section(*view.mesh[LEG+s][:2], [0., 1., 0.], v)
        ankle = (line[..., 0].min()+line[..., 0].max())*.5 if len(line) else None
        fit['ankle.'+s] = dict(comparison(x, ankle), probe_v_B=v)
        target, actual = marks['hand_dir'][s], hand['hand_direction']
        fit['hand_dir.'+s] = dict(observed=target, projected=actual,
                                 delta_deg=(angle(actual)-angle(target)+180.)%360.-180.)
        observations['sides'][s] = dict(seam_B=seam, lip_B=lip,
            lip_rays=[view.owner_at(p) for p in lip],
            foot_bottom_v_B=view.mesh[LEG+s][0][:, 1].max(), hand=hand)
    return fit, observations


def residual(chart, observed, measured, uncertainty):
    row = dict(observed_px=observed, projected_px=measured, readout_px=uncertainty)
    if observed is None or measured is None:
        row['unscored'] = 'hidden, unresolved or not comparable'
    else:
        delta = np.asarray(measured)-np.asarray(observed)
        row.update(delta_px=delta.tolist(), delta_B=(delta/chart.scale).tolist())
        if delta.shape == (2,):
            row['distance_px'] = np.linalg.norm(delta)
    return row


def hands(chart, facts, reserved):
    out = {}
    for side in SIDES:
        source = reserved[side]
        data = facts['sides'][side]
        hand = data['hand']
        tip = residual(chart, source['tip'], hand['outer_distal_px'], source['tip_unc_px'])
        tip['whole_glove_extreme_px'] = hand['outer_glove_px']
        tip['visible_fraction'] = (hand['visible_B2']/hand['isolated_B2']
                                   if hand['isolated_B2'] > 0 else None)
        observed = np.asarray(source['tips'])
        points = np.asarray([patch['tip_px'] for patch in hand['terminal_patches']])
        groups = dict(observed_px=observed, projected_px=points,
                      source_count=len(observed), visible_cap_count=len(points))
        if len(points) and len(observed):
            dist = np.linalg.norm(observed[:, None]-points[None, :], axis=2)
            groups.update(to_cap_px=dist.min(1), to_source_px=dist.min(0))
            if len(observed) == len(points):
                groups['vertical_rank_delta_px'] = points-observed
        # Propagate the two endpoint reading boxes to a conservative bound
        # on chord length; an orientation is not a hidden wrist angle.
        lip = chart.px(data['lip_B'])
        axis = lip[1]-lip[0]
        tol = source['lip_unc_px']
        lip_test = residual(chart, source['lip'], lip, tol)
        lip_test.update(width=residual(chart, source['lip_width_px'], np.linalg.norm(axis),
                                      2.*np.sqrt(2.)*tol),
                        observed_angle_deg=source['lip_angle_deg'], projected_angle_deg=angle(axis),
                        axis_delta_deg=(angle(axis)-source['lip_angle_deg']+90.)%180.-90.,
                        first_hit_at_ends=data['lip_rays'])
        out[side] = dict(tip=tip, visible_groups=groups, lip=lip_test,
                         wrist=residual(chart, source['wrist'], None, None),
                         thumb=residual(chart, source['thumb'], None, None),
                         source_limits=source['observability'])
    return out


def lower(view, chart, reserved):
    # Source rows are probes only, never solved coordinates. Keep a single
    # first-hit layer for both legs so the hidden one cannot shine through.
    area = np.vstack([view.mesh[n][0] for n in (STAY, LEG+'L', LEG+'R')])
    lo, tile = window(chart, area)
    hits = front_map(view.points, view.f, view.tags, *tile)[0]
    skirt = covered(hits == view.ids['skirt'])
    hem = reserved['hem']
    u = lo[0]+np.arange(skirt.shape[1])
    a, b = hem['central_window_u']
    cols = np.flatnonzero((u >= a) & (u <= b))
    rows = np.flatnonzero(skirt[:, cols].any(1))
    low = None
    if len(rows):
        j = rows[-1]
        x = cols[skirt[j, cols]]
        run = max(np.split(x, np.flatnonzero(np.diff(x) > 1)+1), key=len)
        low = lo+[(run[0]+run[-1])*.5, j]
    edge = dict(central_window_u=[a,b],
                silhouette=residual(chart, hem['centre'], low, hem['unc_px']))
    for key in ('shell', 'notch_shell'):
        x, y = hem[key]
        col = round(x-lo[0])
        v = np.flatnonzero(skirt[:, col]) if 0 <= col < len(u) else []
        edge[key] = dict(residual(chart, y, lo[1]+v[-1] if len(v) else None, hem['unc_px']),
                         probe_u_px=x)
    edge['unpaired_notch_px'] = hem['notch']
    legs = []
    for s in SIDES:
        leg = covered(hits == view.ids[LEG+s])
        for row in reserved['legs']:
            y, tol = row['v'], row['unc_px']
            j = round(y-lo[1])
            v = chart.grid([0., y])[1]
            q = u[leg[j]] if 0 <= j < len(leg) else np.array([])
            runs = [t[[0,-1]] for t in np.split(q, np.flatnonzero(np.diff(q)>1)+1) if len(t)]
            rec = dict(side=s, probe_v_px=y, probe_v_B=v, observed_px=row[s],
                       visible_runs_px=runs, edge_readout_px=tol)
            if len(runs) == 1:
                actual = runs[0]
                rec['edges_delta_px'] = actual-row[s]
                rec['centre'] = residual(chart, np.mean(row[s]), actual.mean(), tol)
                rec['width'] = residual(chart, np.ptp(row[s]), np.ptp(actual), 2.*tol)
            else:
                rec['unscored'] = 'no unique visible interval'
            legs.append(rec)
    return edge, legs


def reach_bounds(plan, sheet, view, facts, chart, source):
    """The hand is the actual exported, *already spread* rigid end effector.

    Verify pairing against the joint sheet; joint centres are construction
    data, not anatomy recovered from visible sleeve pixels.
    """
    if sheet['plan']['figure'] != plan['design']['figure']:
        raise ValueError('Use joint records from the same figure')
    joint = sheet['plan']['figure']['joint']
    rest = np.asarray([joint[k] for k in ('shoulder','elbow','wrist')], float)
    lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    stations = sheet['records']['L061']['arms']['stations']
    results = {}
    for side in SIDES:
        a, b, _, wrist, _ = np.asarray(stations[side])
        radius = np.linalg.norm(view.mesh[HAND+side][0]+[0,0,11.]-wrist, axis=1).max()
        cap = facts['sides'][side]['hand']['cap_local_B']+[0.,0.,11.]
        if (not np.allclose(a, rest[0]*[1 if side=='L' else -1,1,1]) or
                not np.allclose([np.linalg.norm(b-a),np.linalg.norm(wrist-b)], lengths) or
                np.linalg.norm(cap-wrist)>5.):
            raise ValueError('Check the chain, cap and GLB belong to the same frontal key')
        tip = source[side]
        bound = ortho_reach(chart.px(a[:2]), tip['tip'], [*lengths,radius],
                            px_per_unit=chart.scale, tolerance_px=tip['tip_unc_px'])
        results[side] = dict(bound, upper_forearm_B=lengths, glove_radius_B=radius,
                             shoulder_px=chart.px(a[:2]), shoulder_fixed=True)
    return results


def measure(plan, glb, sheet=None):
    marks = read(EXAMPLE/'reach_control.json')
    if plan.get('id') != 'Kite' or marks['schema'] != 'kite.reach/1':
        raise ValueError('Expected calibrated Kite plan and reach controls')
    chart = Chart(marks)
    view = View(plan, glb, marks['yaw_deg'], GRID, None)
    fit, facts = readback(view, marks, chart)
    # Freeze the export and the projection before opening the reserved marks.
    reserve = read(EXAMPLE/'reach_reserve.json')
    if (reserve['schema'] != 'kite.reach-reserve/1' or reserve['size_px'] != marks['size_px']
            or marks['id'] != reserve['id']):
        raise ValueError('Reserve is not registered to this key')
    hem, legs = lower(view, chart, reserve)
    held = dict(hands=hands(chart, facts, reserve['hands']), hem=hem, legs=legs,
                notes=[
                    'Projected minus observed. Native pixel centres; 4 by 4 first-hit samples, at least half covered.',
                    'Glove terminal pads include three adjacent strips. Source groups are not digit IDs.',
                    'Set distances are nearest-neighbour diagnostics only. Rank deltas require equal counts.',
                    'A projected free-rim chord is a cloth proxy, including turns obscured by a fold. Angles are axial.',
                    'The visible skirt envelope includes the lower trim. Kite has no separate scalloped underskirt;',
                    'shell probes use the same single edge at the fixed columns, not extra independent measurements.',
                    'Drawing readout is not a fit threshold. No inferred thumb, wrist hinge or hand depth.'
                ])
    if sheet is not None:
        if marks['yaw_deg'] != 0.:
            raise ValueError('This registration assumes a frontal body')
        held['reach_bound'] = reach_bounds(plan,sheet,view,facts,chart,reserve['hands'])
        held['notes'].append('Positive margin: beyond fixed shoulder/scale/links and this rigid hand, even allowing the tip pixel box.')
    controls = dict(measures=fit, notes=[
        'Only pose conditions, not reserve evidence. The ankle control specifies a section row and target X.',
        'Direction is from the buried glove base to its farthest distal pole in 3D, then projected; no length fit.'
    ])
    camera = dict(schema='kite.reach-score/1', model=glb.name, key=marks['id'],
                  origin_px=marks['origin_px'], size_px=marks['size_px'], px_per_B=chart.scale,
                  yaw_deg=marks['yaw_deg'], neck_B=GRID['neck_xvz'], metres_per_B=view.unit,
                  sample='default world; opaque surfaces without strokes or corneas', triangles=len(view.f))
    return {k:dict(camera, **rounded(record)) for k, record in
            [('conditions',controls), ('geometry',facts), ('held',held)]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--joints', type=Path, help='Frozen reach.py joints.json for the fixed-chain bound')
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('--out must be a new directory')
    reports = measure(read(args.plan), args.glb, read(args.joints) if args.joints else None)
    data = {k:json.dumps(r, indent=2, allow_nan=False)+'\n' for k,r in reports.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for key, text in data.items():
        (args.out/(key+'.json')).write_text(text, encoding='utf8', newline='\n')
    print(f"{args.glb.name}: {reports['geometry']['triangles']} triangles; see {args.out}")


if __name__ == '__main__':
    main()
