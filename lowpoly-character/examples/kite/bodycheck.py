"""Measure the delivered Kite standing maquette, not its drafting rails.

python -B bodycheck.py PLAN.json Kite.glb --out NEW_DIRECTORY
NumPy and Numba, no Blender. Read summary.json together with rows.json.
A successful readback is not a claim that every drawn interval was met.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

PAIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PAIR/'lowpoly-character/scripts'))
from charbuild.delivery import read_scene
from charbuild.visibility import front_map, section


SIDES = ('L', 'R')
SAMPLES = 4                         # nearest-surface rays per drawing division
STAY = 'FlightSkirt'
COAT = 'Flight jacket'
SLEEVE = 'Flight sleeve.'
HAND = 'Glove.'
LEG = 'Leg.'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rounded(x, key=''):
    """Report comparisons at drawing resolution, not GLB float precision."""
    if isinstance(x, dict):
        return {k: rounded(v, str(k)) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v, key) for v in x]
    if isinstance(x, (float, np.floating)):
        digits = 9 if key == 'metres_per_B' else 4 if key.endswith('_D') or 'ratio' in key else 2
        return round(float(x), digits) or 0.
    if isinstance(x, np.generic):
        return x.item()
    return x


def box(p):
    lo, hi = p.min(0), p.max(0)
    return dict(min_B=lo, max_B=hi, size_B=hi-lo, midpoint_B=(lo+hi)*.5)


def rim_centre(p, f):
    """Mean of this rig's uniformly sampled circular cornea boundary."""
    pts, weld = np.unique(p, axis=0, return_inverse=True)
    faces = weld[f]
    e = np.column_stack((faces.ravel(), np.roll(faces, 1, axis=1).ravel()))
    edge, count = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    rim = pts[np.unique(edge[count == 1])]
    if len(rim) < 3:
        raise ValueError('Expected an open corneal cap')
    return rim.mean(0)


def binding(p, faces, tags):
    """The full seam is a cycle. A neighbouring colour panel is only an arc."""
    pts, weld = np.unique(p, axis=0, return_inverse=True)

    def edges(colour):
        f = weld[faces[tags == colour]]
        e = np.column_stack((f.ravel(), np.roll(f, 1, axis=1).ravel()))
        return set(map(tuple, np.sort(e, axis=1)))

    graph = {}
    for a, b in edges('collar') & edges('midnight'):
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    rings = []
    left = set(graph)
    while left:
        todo = [left.pop()]
        component = set(todo)
        while todo:
            more = graph[todo.pop()]-component
            component.update(more)
            todo.extend(more)
        left -= component
        if all(len(graph[i]) == 2 for i in component):
            rings.append(pts[list(component)])
    if len(rings) != 1:
        raise ValueError('Expected one dark sleeve-to-cuff seam cycle')
    return rings[0]


def support(p, f, floor):
    """Report actual sole triangles on the fixed datum, not a re-grounded shoe."""
    eps = .01
    at = abs(p[:, 1]-floor) <= eps
    q = p[f[at[f].all(1)]]
    runs = []
    # Intervals describe separated longitudinal load zones, not pressure.
    for tri in sorted(q, key=lambda a: a[:, 2].min()):
        z = tri[:, 2]
        if not runs or z.min() > runs[-1][1]+eps:
            runs.append([z.min(), z.max()])
        else:
            runs[-1][1] = max(runs[-1][1], z.max())
    area = np.abs(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])[:, 1]).sum()*.5
    gap = floor-p[:, 1].max()
    return dict(gap_B=gap, plane_B=floor, tolerance_B=eps, area_B2=area,
                triangles=len(q), load_ranges_Z_B=runs,
                status='below' if gap < -eps else 'floating' if gap > eps else
                       'patch' if area > 0 else 'point_or_edge')


class Rest:
    """World vertices after glTF transforms, morph defaults and bind skinning."""
    def __init__(self, plan, path, ref):
        cal = plan['design']['calibration']
        self.D = float(ref['frame']['ruler'])
        self.metres = float(plan['meters_per_unit'])*cal['unit_per_grid']
        if self.metres <= 0 or not np.isclose(cal['unit_per_grid']*self.D, cal['unit_per_D']):
            raise ValueError('Conflicting drawing scales')
        eye = ref['frame']['eye']

        def grid(v):
            return v/self.metres*[1., -1., 1.]+[0., eye, 0.]

        scene = read_scene(path)
        world, parts = scene.sample()
        name = {i: node['name'] for i, (node, _, _) in scene.nodes.items()}
        self.joints = {name[i]: grid(world[i][:3, 3])
                       for skin in scene.report['skins'] for i in skin['joints']}
        self.mesh, self.tags, self.sections = {}, {}, {}
        palette = scene.source.doc['materials']
        for i, (p, f) in parts.items():
            key = name[i]
            if key.startswith('Stroke.'):
                continue
            if key in self.mesh:
                raise ValueError('Duplicate mesh label: '+key)
            self.mesh[key] = grid(p), f
            self.tags[key] = np.concatenate([
                np.full(len(t), palette[info['material']]['name'])
                for _, t, _, _, info in scene.parts[i]])
        self.hair = [k for k, tags in self.tags.items() if tags[0].startswith('Ink.')]
        self.first_hits()

    def first_hits(self):
        # Front and left-facing orthographic views. The rear shares the same
        # transverse envelope; reusing that span is NOT a second observation.
        pts, faces, owners = [], [], []
        self.ids = {}
        start = 0
        for k, (p, f) in self.mesh.items():
            if k.startswith('Cornea.'):
                continue
            self.ids[k] = len(pts)+1
            owners.append(np.full(len(f), self.ids[k], int))
            pts.append(p)
            faces.append(f+start)
            start += len(p)
        p, f, tag = np.vstack(pts), np.vstack(faces), np.concatenate(owners)
        p[:, 1] *= -1.
        h = 2+int(np.ceil(-p[:, 1].min()*SAMPLES))
        self.zero = 1+int(np.ceil(abs(p[:, (0, 2)]).max()*SAMPLES))
        size = (2*self.zero+1, h)

        def ids(q):
            return front_map(q, f, tag, size, SAMPLES, principal=(self.zero, 0))[0]

        self.front = ids(p)
        self.side = ids(p[:, [2, 1, 0]]*[-1., 1., 1.])

    def points(self, name, colours=None):
        p, f = self.mesh[name]
        if colours is None:
            return p
        ix = np.isin(self.tags[name], colours)
        return p[np.unique(f[ix])]

    def cut(self, name, v):
        if (name, v) in self.sections:
            return self.sections[name, v]
        lines, _ = section(*self.mesh[name], [0., 1., 0.], v)
        if not len(lines):
            raise ValueError(f'No {name} section at v={v}')
        self.sections[name, v] = box(lines.reshape(-1, 3))
        return self.sections[name, v]

    def pixels(self, image, names, v):
        return np.flatnonzero(np.isin(image[round(SAMPLES*v)], [self.ids[k] for k in names]))

    def visible(self, image, names, v):
        u = self.pixels(image, names, v)
        return (np.ptp(u)+1)/SAMPLES if len(u) else None

    def opening(self, v):
        near = [self.pixels(self.front, [SLEEVE+s, HAND+s], v) for s in SIDES]
        if not all(len(u) for u in near):
            return None
        return max(0., (near[0].min()-near[1].max()-1)/SAMPLES)


class Comparisons:
    def __init__(self, d):
        self.d = d
        self.rows = []

    def add(self, key, v, role, got, target=None, allowance=None, interval=None, source='diagnostic'):
        if allowance is not None:
            interval = [target-allowance, target+allowance]
        status, miss = 'unbanded', None
        if got is None:
            status = 'not_visible'
        elif interval is not None:
            low, high = interval
            if low is not None and got < low:
                status, miss = 'below', got-low
            elif high is not None and got > high:
                status, miss = 'above', got-high
            else:
                status, miss = 'inside', 0.
        delta = None if target is None or got is None else got-target
        norm = lambda a: None if a is None else a/self.d
        row = dict(metric=key, v_B=v, role=role, actual_B=got, actual_D=norm(got),
                   observed_B=target, observed_D=norm(target), interval_B=interval,
                   residual_B=delta, residual_D=norm(delta), outside_B=miss,
                   outside_D=norm(miss), band_source=source if interval else None, status=status)
        self.rows.append(row)
        return row

    def groups(self):
        groups = []
        for key, role in sorted(set((r['metric'], r['role']) for r in self.rows)):
            rows = [r for r in self.rows if (r['metric'], r['role']) == (key, role)]
            errors = [r['residual_B'] for r in rows if r['residual_B'] is not None]
            groups.append(dict(metric=key, role=role, n=len(rows), statuses=dict(Counter(
                r['status'] for r in rows)), mae_B=np.mean(np.abs(errors)) if errors else None,
                max_abs_B=max(map(abs, errors)) if errors else None))
        return groups


def garments(g, ev, log):
    outer = [COAT, STAY, SLEEVE+'L', SLEEVE+'R']
    extent = lambda v: g.visible(g.front, outer, v)
    # Keep the seam, the covered garment and its visible window separate.
    for v, front, back, window, span, left, right in ev['garment']:
        if window is not None:
            log.add('aperture', v, 'exposure', g.opening(v), window, 2.4)
        if span is not None:
            log.add('garment_outer', v, 'exposure', extent(v), span, 3.)
        if any(m is not None for m in (front, back, left, right)):
            width, _, depth = g.cut(STAY, v)['size_B']
            if front is not None:
                log.add('skirt_width', v, 'fit', width, front, 2.4)
            if back is not None:
                log.add('skirt_back', v, 'alternate_back', width, back, 2.4)
            if left is not None:
                log.add('dress_depth', v, 'profile', depth, left, 3.4)
            if right is not None:
                log.add('dress_depth', v, 'mirror', depth, right, 3.4)
    for v, low, high in ev['draped_depth_intervals']:
        log.add('skirt_depth', v, 'partial', g.cut(STAY, v)['size_B'][2],
                interval=[low, high], source='observed_bound')
    for v, target in ev['exposure']['clothed_outer']:
        log.add('sleeved_outline', v, 'exposure', extent(v), target, 3.)
    for v, target in ev['exposure']['inner_sleeves']:
        log.add('sleeve_window', v, 'exposure', g.opening(v), target, 2.6)
        log.add('jacket_coverage', v, 'fit_bound', g.cut(COAT, v)['size_B'][0],
                interval=[target, None], source='paper_lower_bound')
    for v, target in ev['exposure']['blouse_window']:
        log.add('shirt_insert', v, 'different_costume',
                g.visible(g.front, ['Shirt front'], v), target)
    for v, target in ev['blouse']:
        z = g.cut(COAT, v)['max_B'][2]
        r = log.add('chest_profile', v, 'fit', z, target, 1.4, source='rail_input')
        # A lapel, badge or the nearer sleeve can own this ray instead.
        u = g.pixels(g.side, [COAT], v)
        r['first_visible_Z_B'] = (g.zero-u.min())/SAMPLES if len(u) else None
    h = np.arange(230., 274.01, .5)
    front = np.array([g.cut(COAT, v)['max_B'][2] for v in h])
    sag = front-np.interp(h, h[[0, -1]], front[[0, -1]])
    waist = g.cut(STAY, 300)
    return dict(waist_v300=waist, chest_sag_B=sag.max(), sag_at_v_B=h[sag.argmax()],
                shoulder_clothed_B=extent(210), cuff_window_B=g.opening(390),
                blouse_insert_B=g.visible(g.front, ['Shirt front'], 240))


def sleeves(g, ev, log):
    result = {}
    for side in SIDES:
        name, glove = SLEEVE+side, HAND+side
        seam = binding(*g.mesh[name], g.tags[name])
        lip = g.points(name)[:, 1].max()
        gl = g.points(glove)
        tip = gl[gl[:, 1].argmax()]
        rows = np.flatnonzero((g.front == g.ids[glove]).any(axis=1))
        result[side] = dict(seam_center_B=seam.mean(0), seam_range=box(seam),
                            cuff=box(g.points(name, ['white', 'linen', 'sock_fold'])), arm_sections=[],
                            lip_v_B=lip, glove=box(gl), tip_B=tip,
                            beyond_lip_B=tip[1]-lip, drop_B=lip-seam[:, 1].mean(),
                            visible_v_B=rows[[0, -1]]/SAMPLES if len(rows) else None,
                            near_cuff={v: g.cut(name, v) for v in (420, 437, 450)},
                            palm={v: g.cut(glove, v) for v in (437, 465, 480)})
    for v, x, z0, z1 in ev['sleeve']:
        cuts = [g.cut(SLEEVE+s, v) for s in SIDES]
        for s, cut in zip(SIDES, cuts):
            result[s]['arm_sections'].append(dict(v_B=v, width_B=cut['size_B'][0],
                depth_B=cut['size_B'][2], visible_front_B=g.visible(g.front, [SLEEVE+s], v),
                visible_left_profile_B=g.visible(g.side, [SLEEVE+s], v)))
        for key, target, values in [
            ('outer_X', x, [cuts[0]['max_B'][0], -cuts[1]['min_B'][0]]),
            ('front_Z', z0, [c['max_B'][2] for c in cuts]),
            ('rear_Z', z1, [c['min_B'][2] for c in cuts])]:
            r = log.add('sleeve_'+key, v, 'section', np.mean(values), target, 1.7)
            r['LR_B'] = values
    return result


def legs(g, ev, floor, log):
    result = {}
    for side in SIDES:
        name = LEG+side
        shoe = g.points(name, ['boot', 'leather', 'midnight', 'deep', 'gold_edge', 'crease', 'accent'])
        result[side] = dict(footwear=box(shoe), support=support(*g.mesh[name], floor))
    for v, axis, front, z0, z1, rear, mirror in ev['shank']:
        # This is the exclusion mask in kite_calibrated.figure_fit. A held
        # row from the same sheet is not an independent character or pose.
        role = 'fit' if v < 815 and v % 5 != 0 else 'withheld'
        cuts = [g.cut(LEG+s, v) for s in SIDES]
        for key, target, field, dim, eps in [
            ('axis', axis, 'midpoint_B', 0, 1.), ('width', front, 'size_B', 0, 2.),
            ('front_Z', z0, 'max_B', 2, 1.15), ('rear_Z', z1, 'min_B', 2, 1.15),
            ('back_width', rear, 'size_B', 0, 2.), ('depth', mirror, 'size_B', 2, 2.3)]:
            values = [c[field][dim] for c in cuts]
            if key == 'axis':
                values[1] = -values[1]
            split = {'back_width':'alternate_back', 'depth':'mirror'}.get(key, role)
            r = log.add('shank_'+key, v, split, np.mean(values), target, eps)
            r['LR_B'] = values
            if v >= 815:
                r['region'] = 'boot_transition'
    return result


def landmarks(g, ev, arm):
    # The exported standing study is rigid below the head. A sleeve or leg
    # centre on a chosen plane is not an observed or exported joint centre.
    probe = {}
    for key, bounds in ev['joint_boxes'].items():
        r = dict(bounds_XvZ_B=bounds)
        if key == 'middle':
            r['feature'] = 'distal glove vertex, not a pivot'
            for s in SIDES:
                tip = arm[s]['tip_B']*np.array([1 if s == 'L' else -1, 1, 1])
                r[s] = dict(mirrored_tip_B=tip, in_box=bool(np.all(
                    (tip >= np.asarray(bounds)[:, 0]) & (tip <= np.asarray(bounds)[:, 1]))))
        else:
            v = np.mean(bounds[1])
            prefix = SLEEVE if key in ('shoulder','elbow') else HAND if key in ('wrist','mcp') else LEG
            r.update(feature='box-midplane cut, no joint estimate', part=prefix, probe_v_B=v)
            for s in SIDES:
                name = prefix+s
                p = g.points(name)
                r[s] = g.cut(name, v) if p[:, 1].min() < v < p[:, 1].max() else None
        probe[key] = r
    return dict(exported_joints_B=g.joints, probe_only=probe,
                unresolved_chains=ev['lengths'], not_observed_in_art=ev['unavailable'])


def inspect(plan, glb, ref):
    frame, ev = ref['frame'], ref['evidence']
    g = Rest(plan, glb, ref)
    log = Comparisons(g.D)
    cloth = garments(g, ev, log)
    arm = sleeves(g, ev, log)
    feet = legs(g, ev, frame['floor'], log)
    rims = {s: rim_centre(*g.mesh['Cornea.'+s]) for s in SIDES}
    ipd = np.linalg.norm(rims['L']-rims['R'])
    crown = min(g.points(k)[:, 1].min() for k in g.hair)
    hair = min(g.hair, key=lambda k:g.points(k)[:, 1].min())
    cap = g.points('Crown')[:, 1].min()
    skull, chin = np.percentile(g.points('Face')[:, 1], [0., 100.])
    floor = max(v['footwear']['max_B'][1] for v in feet.values())
    centre = g.front[:, g.zero]
    throat = np.flatnonzero(centre == g.ids['Neck'])
    collar = np.flatnonzero(np.isin(centre, [g.ids[k] for k in g.ids if k.startswith('Collar ')]))
    neck_v = .5*(ev['sheet_heights']['chin']+ev['sheet_heights']['collar'])
    top = g.points(STAY)[:, 1].min()
    bind = g.points(STAY, ['leather', 'gold_edge'])
    lower = bind[bind[:,1] < 360,1].max()
    hem = g.points(STAY)[:, 1].max()
    trim = np.vstack([g.points('Shoulder strap.'+s) for s in SIDES])
    mean = lambda key: np.mean([a[key] for a in arm.values()])
    heights = dict(crown=crown, chin=chin, collar=collar[0]/SAMPLES if len(collar) else None,
                   outer_shoulder=min(g.points(SLEEVE+s)[:, 1].min() for s in SIDES),
                   belt_top=top, belt_lower=lower, seam=np.mean([a['seam_center_B'][1] for a in arm.values()]),
                   lip=mean('lip_v_B'), tip=np.mean([a['tip_B'][1] for a in arm.values()]),
                   hem=hem, floor=floor)
    for key, value in heights.items():
        log.add('height_'+key, None, 'landmark', value, ev['sheet_heights'][key])
    shoe = np.mean([a['footwear']['size_B'] for a in feet.values()], axis=0)
    skirt = g.cut(STAY, 575)['size_B'][0]
    values = dict(hair_height=floor-crown, head_with_hair=chin-crown,
                  neck=g.cut('Neck', neck_v)['size_B'][0],
                  neck_window=len(throat)/SAMPLES if len(throat) else None,
                  shoulder_trim=np.ptp(trim[:, 0]), shoulder_clothed=cloth['shoulder_clothed_B'],
                  inner_sleeve_window=g.opening(240), blouse_white=cloth['blouse_insert_B'],
                  belt_height=lower-top, waist=cloth['waist_v300']['size_B'][0],
                  waist_depth=cloth['waist_v300']['size_B'][2], hip_visible=cloth['cuff_window_B'],
                  sleeve_drop=mean('drop_B'), hand_seen=mean('beyond_lip_B'),
                  foot_length=shoe[2], foot_width=shoe[0], chest_sag=cloth['chest_sag_B'],
                  front_hem=skirt, rear_hem=skirt)
    spans = {}
    for key, actual in values.items():
        target, eps, note = ev['spans'][key]
        role = {'rear_hem':'alternate_back', 'front_hem':'fit', 'chest_sag':'fit_derived',
                'blouse_white':'different_costume', 'shoulder_trim':'different_costume',
                'foot_length':'footwear_proxy', 'foot_width':'footwear_proxy'}.get(key,'landmark')
        row = log.add(key, None, role, actual, target, eps, source='supplied_span')
        spans[key] = dict(row, description=note)
    # A single unknown inset affects both lengths; do not move the crown
    # independently in the numerator and denominator of a head count.
    H, dH, _ = ev['spans']['hair_height']
    h, dh, _ = ev['spans']['head_with_hair']
    ratios = {}
    for key, actual, role, ends in [
        ('tip_head_ratio', (floor-crown)/(chin-crown), 'landmark', (0., 0.)),
        ('bare_proxy_ratio', (floor-skull)/(chin-skull), 'prior', frame['cranial_inset_prior'])]:
        lo, hi = ends
        span = [(H-dH-lo)/(h+dh-lo), (H+dH-hi)/(h-dh-hi)]
        # Dimensionless records deliberately do not enter the B/D residuals.
        ratios[key] = dict(actual_ratio=actual, role=role, bounds_ratio=span,
                          status='inside' if span[0] <= actual <= span[1] else 'outside')
    head = dict(hair_apex_part=hair, crest_v_B=crown, cap_v_B=cap, face_top_v_B=skull,
                chin_v_B=chin, exposed_centre_neck_v_B=throat[[0,-1]]/SAMPLES if len(throat) else None,
                neck_cut_v_B=neck_v, physical_height_to_cap_B=floor-cap,
                physical_height_to_face_top_B=floor-skull, cap_head_ratio=(floor-cap)/(chin-cap),
                ratios=ratios)
    log.add('face_inset', None, 'prior', skull-crown,
            interval=frame['cranial_inset_prior'], source='design_prior')
    summary = dict(schema='kite-bodycheck/1', model=glb.name, pose='default world, no clip',
                   meshes=len(g.mesh), nonstroke_triangles=sum(len(f) for _, f in g.mesh.values()),
                   units=dict(B_per_D=g.D, metres_per_B=g.metres, eye_v_B=frame['eye'],
                              corneal_rim_centres_B=rims, measured_D_in_B=ipd, ruler_ratio=ipd/g.D),
                   head=head, heights_v_B=heights, spans=spans, clothes=cloth, arms=arm, legs=feet,
                   landmarks=landmarks(g, ev, arm), methods=METHODS,
                   groups=log.groups(), rows=len(log.rows))
    return rounded(summary), rounded(log.rows)


METHODS = {
    'source': 'uniform.json evidence. No body rails, posed sheets, or model builders used as measured geometry.',
    'frame': 'One B = one drawing division. X right, v down from sheet top, Z anterior; L is positive X. D is the fixed reference distance, not a scale refit to the GLB.',
    'counts': 'Crest comparisons include the highest loose lock. Cap excludes flyaways. Bare proxy uses the face mesh and a common inset prior on both source heights, not an observed skull.',
    'projection': 'Section extrema of uninked triangles except exposure: nearest surface of the whole opaque assembly at four rays/B. Stroke.* and translucent corneas omitted from rays. Visible spans can bridge gaps.',
    'aperture': 'Front gap between the visible sleeves or gloves, not a measurement of the ribs or hips. First visible profile Z may differ from the jacket underneath.',
    'landmarks': 'Hair crest includes tips. Face top is a mesh proxy only; the source has no bare crown. Neck window counts visible central skin, shoulder height is the top of a sleeve.',
    'costume': 'The white insert alone is not the source blouse. Strap spread and external shoe envelope include clothing. Contact areas use triangles at the fixed floor, not inferred foot pressure.',
    'arm': 'The cuff seam is a closed material interface; its mean is distinct from both the low lip and the anatomical wrist. Hand seen is the overhang past the lowest lip. Null visible spans mean no first hit, never zero width.',
    'split': 'Fit rows follow kite_calibrated.figure_fit: shank v<815 except multiples of five. Withheld stations, including three boot transitions, were omitted from rail fitting, not independent of design. Rear is a separate drawing; opposite profile is a mirror check. Do not pool overlapping measures as independent trials.',
    'sides': 'LR_B reports both actual sides; rightward distances reflected only for comparable lateral measures. One profile cannot observe the hidden leg independently.',
    'intervals': 'Observed spans and drape bounds use the supplied bands. Other intervals are working comparisons in B, not confidence intervals. Unbanded rows are descriptive only. Residual = actual minus target; outside = signed distance beyond a band.',
    'limits': 'This is a rigid standing study. Missing limb axes, posed silhouettes, deformation, material appearance and physical fit are not certified by these sections.'
}


def issue_windows(plan, folder):
    """Re-use the same fixed orthographic gates as the head proof workflow."""
    from reproject import figure_windows, save
    folder.mkdir(parents=True, exist_ok=False)
    views = list(figure_windows(plan))
    save(folder/'registered.json', views)
    save(folder/'report.json', dict(schema='standing-gates/1',mesh=dict(windows=views)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--standing', type=Path, help='Also issue camera windows for a separate four-view plate')
    args = cli.parse_args()
    plan = read(args.plan)
    if plan.get('id') != 'Kite' or plan.get('schema') != 'charfit.plan/1':
        cli.error('Expected a measured Kite full-figure plan')
    if args.out.exists():
        cli.error('--out must be a new directory')
    ref = read(PAIR/'anime-character-drawing/examples/uniform.json')
    summary, rows = inspect(plan, args.glb, ref)
    files = {'summary.json':summary, 'rows.json':rows}
    data = {name:json.dumps(value, indent=2, allow_nan=False)+'\n' for name,value in files.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, text in data.items():
        (args.out/name).write_text(text, encoding='utf8', newline='\n')
    if args.standing:
        issue_windows(plan, args.standing)
    print(f"{args.glb.name}: {summary['nonstroke_triangles']} triangles, {len(rows)} comparisons; see {args.out}")


if __name__ == '__main__':
    main()
