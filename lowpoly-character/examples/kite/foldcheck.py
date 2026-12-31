"""Fixed-camera mark checks for one exported Kite pose. No pose fitting.

python -B foldcheck.py PLAN.json Kite.glb I00 --out NEW_DIRECTORY [--t SECONDS]
Use a separate GLB for each pose. See conditions.json, held.json and geometry.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bodycheck import PAIR, COAT, LEG, STAY, SLEEVE, HAND, SIDES, SAMPLES, read, rounded
from charbuild.delivery import read_scene
from charbuild.visibility import front_map, section


def ring(p, f, materials, first, second):
    """Largest closed material seam by 3D perimeter, not screen width.

    Weld split glTF corners. Reject the short, open colour-change strokes.
    At the turned lip the outer loop is longer than its inset lining.
    """
    xyz, weld = np.unique(p.round(6), axis=0, return_inverse=True)

    def edges(tag):
        q = weld[f[materials == tag]]
        return set(map(tuple, np.sort(np.column_stack((
            q.ravel(), np.roll(q, 1, axis=1).ravel())), axis=1)))

    graph = {}
    for i, j in edges(first) & edges(second):
        graph.setdefault(i, set()).add(j)
        graph.setdefault(j, set()).add(i)
    unseen, loops = set(graph), []
    while unseen:
        todo = [unseen.pop()]
        block = set(todo)
        while todo:
            more = graph[todo.pop()]-block
            todo.extend(more)
            block.update(more)
        unseen -= block
        if all(len(graph[i]) == 2 for i in block):
            length = sum(np.linalg.norm(xyz[i]-xyz[j]) for i in block for j in graph[i] if i < j)
            loops.append((length, xyz[list(block)]))
    if not loops:
        raise ValueError(f'No complete {first}/{second} cycle on this sleeve')
    return max(loops, key=lambda pair:pair[0])[1]


def labels(name, p, f, m):
    if name.startswith(SLEEVE):
        side = name[-1]
        return np.where(np.isin(m, ['linen', 'white', 'sock_fold']), 'cuff.'+side, 'arm.'+side)
    if name == STAY:
        # The hem can also carry gold piping; only the top rim is the stay.
        belt = np.isin(m, ['collar', 'leather', 'gold_edge']) & (p[f, 1].mean(1) < p[:, 1].min()+60.)
        return np.where(belt, 'belt', 'skirt')
    if m[0].startswith('Ink.'):
        name = 'hair'
    return np.full(len(f), name)


class View:
    """Screen X, v down, positive depth toward camera; no learned recentering."""
    def __init__(self, plan, glb, yaw, grid, seconds):
        scene = read_scene(glb)
        _, parts = scene.sample() if seconds is None else scene.sample(0, seconds)
        self.unit = plan['meters_per_unit']*plan['design']['calibration']['unit_per_grid']
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        ax, _, az = grid['neck_xvz']
        self.mesh = {}
        pt, tri, names = [], [], []
        start = 0
        materials = scene.source.doc['materials']
        for i, (raw, f) in parts.items():
            key = scene.nodes[i][0]['name']
            if key.startswith(('Stroke.', 'Cornea.')):
                continue
            x, y, z = (raw/self.unit).T
            p = np.column_stack((ax+c*(x-ax)+s*(z-az), grid['eye_v']-y, c*(z-az)-s*(x-ax)))
            m = np.concatenate([np.full(len(t), materials[info['material']]['name'])
                                for _, t, _, _, info in scene.parts[i]])
            self.mesh[key] = p, f, m
            names.append(labels(key, p, f, m))
            pt.append(p)
            tri.append(f+start)
            start += len(p)
        self.p = np.vstack(pt)
        self.f = np.vstack(tri)
        names, ids = np.unique(np.concatenate(names), return_inverse=True)
        self.ids = {n: i+1 for i,n in enumerate(names)}
        self.names = ['background', *names]
        self.tags = ids+1
        self.zero = int(np.ceil(abs(self.p[:, 0]).max()*SAMPLES))+2
        self.size = (2*self.zero+1, int(np.ceil(self.p[:, 1].max()*SAMPLES))+2)
        self.points = self.p*[1., -1., 1.]
        self.owners, _ = front_map(self.points, self.f, self.tags,
            self.size, SAMPLES, (self.zero, 0.))

    def mask(self, *names):
        return np.isin(self.owners, [self.ids[n] for n in names])

    def span(self, v, *names):
        q = self.owners[round(v*SAMPLES)]
        x = np.flatnonzero(np.isin(q, [self.ids[k] for k in names]))
        return (x[[0,-1]]-self.zero)/SAMPLES if len(x) else None

    def landmark(self, mask, bottom=False):
        rows = np.flatnonzero(mask.any(1))
        if not len(rows):
            return None
        j = rows[-1] if bottom else rows[0]
        x = np.flatnonzero(mask[j])
        return np.array([x.mean()-self.zero, j])/SAMPLES

    def narrow(self, side):
        # Select the low stocking waist independently of the control's v.
        v = np.arange(755, 816)
        cuts = [self.span(j, LEG+side) for j in v]
        if any(c is None for c in cuts):
            return None
        span = np.array(cuts)
        width = np.median(np.lib.stride_tricks.sliding_window_view(np.ptp(span, axis=1), 5), axis=1)
        tie = np.flatnonzero(width == width.min())+2
        i = tie[len(tie)//2]
        return [span[i].mean(), v[i]]

    def owner_at(self, p):
        x, y = np.rint(np.asarray(p)*SAMPLES).astype(int)
        x += self.zero
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return 'outside'
        return self.names[self.owners[y, x]]

    def overlap(self, first, second, at):
        """Compare actual surface depth only on coincident projection rays."""
        layers = []
        for group in (first, second):
            keep = np.isin(self.tags, [self.ids[k] for k in group])
            cut = self.f[keep]
            q = self.p[cut.ravel(), :2]*SAMPLES
            layers.append((cut, self.tags[keep], q.min(0), q.max(0)))
        a, b = layers
        lo = np.floor(np.maximum(a[2], b[2])).astype(int)
        hi = np.ceil(np.minimum(a[3], b[3])).astype(int)
        size = tuple(int(x) for x in hi-lo+1)
        result = dict(near=list(first), far=list(second), overlap_B2=0., near_first_B2=0.,
                      reversed_B2=0., samples=[])
        if min(size) <= 0:
            result['samples'] = [None]*len(at)
            return result
        z, w = (front_map(self.points, f, t, size, SAMPLES, -lo)[1] for f,t,_,_ in layers)
        both = np.isfinite(z) & np.isfinite(w)
        diff = z[both]-w[both]
        result.update(overlap_B2=len(diff)/SAMPLES**2, near_first_B2=np.sum(diff > .001)/SAMPLES**2,
                      reversed_B2=np.sum(diff < -.001)/SAMPLES**2)
        for x, v in at:
            i, j = np.rint(np.array([x, v])*SAMPLES).astype(int)-lo
            if 0 <= i < size[0] and 0 <= j < size[1] and both[j, i]:
                result['samples'].append(float(z[j, i]-w[j, i]))
            else:
                result['samples'].append(None)
        return result


def comparison(observed, actual, readout=None, *, proxy=None):
    """Readout tolerance describes drawing marks, not a pose pass threshold."""
    row = dict(observed_B=observed, projected_B=actual, readout_B=readout)
    if proxy:
        row['proxy'] = proxy
    if observed is None:
        row['missing'] = 'no source observation'
    elif actual is None:
        row['missing'] = 'not visible or not comparable'
    else:
        d = np.asarray(actual)-np.asarray(observed)
        row['delta_B'] = d.tolist()
        row['max_abs_B'] = np.max(np.abs(d))
    return row


def widest(mask, zero):
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return None, None
    left = mask[rows].argmax(1)
    right = mask.shape[1]-1-mask[rows, ::-1].argmax(1)
    j = np.argmax(right-left)
    return ((right[j]-left[j])/SAMPLES,
            dict(v_B=rows[j]/SAMPLES, ends_B=(np.array([left[j],right[j]])-zero)/SAMPLES))


def controls(view, mark):
    """No held observations enter the calculated controls or calibration."""
    tol = mark['confidence']['control_readout_B']
    peak, edge = widest(view.mask('skirt'), view.zero)
    result = dict(yaw_deg=mark['yaw_deg'], hem_span=comparison(mark['hem_span'], peak, tol['hem_span']))
    facts = dict(hem_peak=edge, full_skirt_extent_X_B=np.ptp(view.mesh[STAY][0][:, 0]), sides={})
    for s in SIDES:
        p, f, m = view.mesh[SLEEVE+s]
        seam = ring(p, f, m, 'collar', 'midnight')
        rim = ring(p, f, m, 'linen', 'sock_fold')
        midpoint = seam[:, :2].mean(0)
        ends = rim[[rim[:, 0].argmin(), rim[:, 0].argmax()], :2]
        result['seam.'+s] = comparison(mark['seam'][s], midpoint, tol['seam'],
                                      proxy='binding loop centre; not the wrist')
        # The supplied ankle v chooses a section. Do not count that same v
        # as a reproduced observation. Also locate the free width minimum.
        x, v = mark['ankles'][s]
        line, _ = section(*view.mesh[LEG+s][:2], [0., 1., 0.], v)
        mid = (line[..., 0].min()+line[..., 0].max())*.5 if len(line) else None
        ankle = comparison(x, mid, tol['ankles'], proxy='section midpoint X, not a bone')
        ankle.update(probe_v_B=v, visible_endpoints_B=view.span(v, LEG+s))
        result['ankle.'+s] = ankle
        glove = view.mask(HAND+s)
        facts['sides'][s] = dict(narrow_stocking_B=view.narrow(s), seam_center_B=midpoint, lip_ends_B=ends,
            lip_low_v_B=rim[:, 1].max(), lip_mid_B=ends.mean(0), seam_to_lip_B=ends.mean(0)-midpoint,
            seam_first_hit=view.owner_at(midpoint), lip_first_hits=[view.owner_at(pt) for pt in ends],
            cuff_low_visible_B=view.landmark(view.mask('cuff.'+s), True),
            sleeve_top_visible_B=view.landmark(view.mask('arm.'+s)),
            glove_visible_B2=glove.sum()/SAMPLES**2, glove_low_visible_B=view.landmark(glove, True),
            sole_v_B=view.mesh[LEG+s][0][:, 1].max())
    return result, facts


def intervals(observed, actual, tol):
    r = comparison(observed, actual, tol)
    if actual is not None and observed is not None:
        r.update(projected_width_B=np.ptp(actual), width_delta_B=np.ptp(actual)-np.ptp(observed),
                 centre_delta_B=np.mean(actual)-np.mean(observed))
    return r


def held_cuts(view, h, tol, facts):
    result = {}
    for v, pair in h['legs'].items():
        for s in SIDES:
            name = LEG+s
            observed = pair[s]
            visible = view.span(float(v), name)
            row = intervals(observed, visible, tol['legs'])
            seg, _ = section(*view.mesh[name][:2], [0., 1., 0.], float(v))
            row['physical_section_B'] = [seg[...,0].min(), seg[...,0].max()] if len(seg) else None
            result[f'leg.{v}.{s}'] = row
    upper = [COAT, 'Shoulder strap.L', 'Shoulder strap.R', 'belt', 'arm.L', 'arm.R']
    for i, (v, x0, x1) in enumerate(h['clothed_upper']):
        actual = view.span(v, *upper)
        row = intervals([x0, x1], actual, tol['clothed_upper'])
        row.update(v_B=v, visible_arm_spans_B={s:view.span(v, 'arm.'+s) for s in SIDES})
        result[f'upper.{i}'] = row
    for s in SIDES:
        shoulder = h['shoulder'][s]
        arm = view.span(shoulder[1], 'arm.'+s)
        result['shoulder_X.'+s] = comparison(shoulder[0], None if arm is None else arm[int(s=='L')],
            tol['shoulder'][s], proxy='exposed sleeve edge at source height; not a joint')
        result['shoulder_X.'+s]['probe_v_B'] = shoulder[1]
        result['lip.'+s] = comparison(h['lip'][s], facts['sides'][s]['lip_ends_B'], tol['lip'],
            proxy='screen tangents of free rim, not correspondence of gathered corners')
        result['emergence.'+s] = comparison(h['leg_emergence'][s], view.landmark(view.mask(LEG+s)),
            tol['leg_emergence'], proxy='first exposed leg row')
    low = view.landmark(view.mask('skirt'), True)
    result['hem_low_v'] = comparison(h['hem_bottom'][1], low[1] if low is not None else None,
                                    tol['hem_bottom'])
    result['hem_low_v'].update(source_point_B=h['hem_bottom'], projected_low_row_mean_B=low)
    return result


def transition(view, a, b, bottom):
    """A visible boundary crossing is not a physical contact."""
    x = view.mask(*a)
    y = view.mask(*b)
    cut = np.zeros_like(x)
    for axis in (0, 1):
        for offset in (-1, 1):
            cut |= x & np.roll(y, offset, axis=axis)
    return view.landmark(cut, bottom)


def held_waist(view, h, tol):
    out = {}
    for i, pair in h['studs'].items():
        for s in SIDES:
            name = 'WaistStud.'+i+'.'+s
            p = view.mesh[name][0]
            mid = (p.max(0)+p.min(0))[:2]*.5
            owner = view.owner_at(mid)
            row = comparison(None if pair is None else pair[s], mid if owner == name else None, tol['studs'])
            row.update(full_disc_mid_B=mid, owner_at_mid=owner)
            out['stud.'+i+'.'+s] = row
    belt = view.mask('belt')
    lo, hi = view.landmark(belt), view.landmark(belt, True)
    out['belt_top'] = comparison(h['belt_top'], lo, tol['belt'], proxy='top visible binding row')
    out['belt_bottom_center'] = comparison(h['belt_bottom_center'], hi, tol['belt'],
                                          proxy='lowest visible binding row; may be cut by a sleeve')
    for s in SIDES:
        corner = None
        if lo is not None:
            end = round((lo[1]+.25*(hi[1]-lo[1]))*SAMPLES)
            x = np.flatnonzero(belt[:end+1].any(0))[0 if s == 'R' else -1]
            corner = np.array([x-view.zero, np.flatnonzero(belt[:, x])[0]])/SAMPLES
        out['belt_edge.'+s] = comparison(h['belt_edge'][s], corner, tol['belt'],
                                         proxy='lateral extent of upper quarter of visible band')
    out['sleeve_contact'] = comparison(h['sleeve_contact'], transition(view, ['arm.L'], ['arm.R'], False),
                                       proxy='first sleeve adjacency in projection')
    out['belt_cut_by_sleeve'] = comparison(h['belt_cut_by_sleeve'], transition(view, ['arm.L'], ['belt'], True),
                                           proxy='lowest projected left sleeve / belt adjacency')
    for k in ('belt_bottom_far', 'placket_at_belt'):
        out[k] = comparison(h[k], None, proxy='no homologous corner or central button seam on Kite')
    return out


def layers(view, traces):
    masks = {
        'sleeves':['arm.L','arm.R'], 'L sleeve':['arm.L'], 'belt':['belt'],
        'belt lower right':['belt'], 'frills':['cuff.L','cuff.R'], 'skirt':['skirt'],
        'stockings':[LEG+s for s in SIDES], 'hair':['hair'],
        'neck and shoulder':['Neck',COAT,'Shoulder strap.L','Shoulder strap.R']}
    results = []
    for trace in traces:
        front, back, at = trace['near'], trace['far'], trace['at']
        row = dict(near=front, far=back, source_samples_B=at,
                   actual_first_hits=[view.owner_at(q) for q in at])
        if front in masks and back in masks:
            row['pair'] = view.overlap(masks[front], masks[back], at)
        else:
            row['unmatched'] = 'Kite has no equivalent cape/shirt overlap.'
        results.append(row)
    return results


def measure(plan, glb, key, seconds=None):
    source = read(PAIR/'anime-character-drawing/examples/pose_marks.json')
    if source['schema'] != 'kite-poses/1' or plan.get('id') != 'Kite':
        raise ValueError('Expected calibrated Kite pose marks and plan')
    mark = source['poses'][key]
    view = View(plan, glb, mark['yaw_deg'], source['grid'], seconds)
    conditions, facts = controls(view, mark)
    h, tol = mark['held'], mark['confidence']['held_readout_B']
    held = held_cuts(view, h, tol, facts)
    held.update(held_waist(view, h, tol))
    info = dict(schema='kite-foldcheck/1', target=key, model=glb.name,
                sample='default' if seconds is None else 'animation 0', seconds=seconds,
                yaw_deg=mark['yaw_deg'], neck_XvZ_B=source['grid']['neck_xvz'],
                metres_per_B=view.unit, rays_per_B=SAMPLES, triangles=len(view.f))
    conditions = dict(**info, measures=conditions, role='pose conditioning only; not held evidence',
        yaw_readout_deg=mark['confidence']['yaw_readout_deg'],
        yaw_scenario_deg=mark['confidence']['yaw_scenario_deg'])
    evidence = dict(**info, measures=held, layers=layers(view, h['layers']),
        role=source['source']['independence'], limits=[
            'Held body marks are not used to solve any camera, translation, pose, or scale.',
            'Delta = projected minus source in B. Tolerances describe drawing readout, not acceptance.',
            'Profile of each leg: physical section and first visible interval are separate.',
            'Sleeve edges and lip tangencies are proxies; hidden hands and hinge positions are not estimated.',
            'Layer samples give near-minus-far depth in B, null when both surfaces are not on that ray.',
            'Pair areas describe overlap of those two projected surfaces, including areas obscured by a third.',
            'No first-hit contour, hidden reference or unmatched costume feature is not a zero residual.'])
    facts.update(info)
    facts.update(coverage='Opaque GLB triangles without Stroke.* or tinted cornea. Positive depth faces camera.',
                 narrow_stocking='Lowest visible five-row median width over v 755 to 815; independent of probe height.',
                 view_note='Target names select the comparison, not the GLB pose. No re-alignment or pose inference.',
                 hem_note='Condition uses the widest visible single row, not the union of all vertex abscissae.',
                 glove_order='No source hand order; visible glove areas are diagnostic only.')
    reports = rounded({'conditions':conditions, 'held':evidence, 'geometry':facts})
    for report in reports.values():
        report.update(yaw_deg=mark['yaw_deg'], seconds=seconds)
    return reports


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('glb', type=Path)
    cli.add_argument('pose', choices=('I00','I04'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--t', type=float, help='Absolute seconds on animation 0; default is unkeyed scene')
    args = cli.parse_args()
    if args.out.exists():
        cli.error('--out must be a new directory')
    files = measure(read(args.plan), args.glb, args.pose, args.t)
    data = {k:json.dumps(v, indent=2, allow_nan=False)+'\n' for k,v in files.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for key, text in data.items():
        (args.out/(key+'.json')).write_text(text, encoding='utf8', newline='\n')
    print(f"{args.pose}: {files['geometry']['triangles']} triangles; see {args.out}")


if __name__ == '__main__':
    main()
