"""GLM-v002b. Inspect a public summary or remeasure a local production GLB.

--out NEW                  summarize the compact public measurements
--out OTHER --glm FILE     compare the original GLB, not a rendered movie
"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ('Tail', 'Hair', 'Sleeve', 'Skirt', 'Chime', 'Stream', 'Ear', 'EarTip', 'Bodice')


def palette(scene, channels, times, selected):
    """Batched glTF joint transforms in metres. This rig uses rigid LINEAR TR."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    world = {}
    for j, (_, parent, rest) in scene.nodes.items():  # topological order
        if j not in selected:
            continue
        m = np.broadcast_to(rest, (len(times), 4, 4)).copy()
        for path in ('translation', 'rotation'):
            track = channels.get((j, path))
            if track is None:
                continue
            t = track.time.astype(float)
            if path == 'translation':
                m[:, :3, 3] = np.stack([np.interp(times, t, v) for v in track.values.T], axis=1)
            else:
                q = Rotation.from_quat(track.values)
                r = q[0] if len(t) == 1 else Slerp(t, q)(np.clip(times, t[0], t[-1]))
                m[:, :3, :3] = r.as_matrix()
        world[j] = m if parent is None else world[parent] @ m
    # Palette entries map bind mesh positions to world. Never apply Root twice.
    ids, inverse = scene.skins[0]
    return {scene.nodes[i][0]['name']: world[i] @ b for i, b in zip(ids, inverse) if i in selected}


def endpoint(scene, j, rest, leaf_mm):
    """Only a connected child marks a bone end; a side attachment does not."""
    import numpy as np
    node = scene.nodes[j][0]
    if node['name'] in leaf_mm:
        return rest[j] @ [0., .001 * leaf_mm[node['name']], 0., 1.]
    offsets = [scene.nodes[i][2][:3, 3] for i in node.get('children', [])]
    linked = [v for v in offsets if v[1] > 0 and np.linalg.norm(v[[0, 2]]) < 1e-8]
    if len(linked) != 1:
        raise ValueError('Ambiguous endpoint: ' + node['name'])
    return rest[j] @ np.r_[linked[0], 1.]


def displacement(points, frame):
    """Max of selected probes' distances to their first pose, per tick (mm)."""
    import numpy as np
    local = (points - frame[:, None, :3, 3]) @ frame[:, :3, :3]
    return np.linalg.norm(local - local[:1], axis=-1).max(axis=1) * 1000.


def cloud(scene, selected):
    """Group homogeneous bind positions by influencing joint for batched LBS."""
    import numpy as np
    chunks = [chunk for i, pieces in scene.parts.items() if selected(scene.nodes[i][0]['name'])
              for chunk in pieces]
    if not chunks or any(x[2] is None or x[3] for x in chunks):
        raise ValueError('Expected skinned parts without morph targets')
    xyz = np.vstack([x[0] for x in chunks])
    ids, w = (np.vstack([x[2][j] for x in chunks]) for j in range(2))
    joints = scene.skins[0][0]
    by_name = {}
    for j in np.unique(ids[w > 0]):
        rows, k = np.where((ids == j) & (w > 0))
        by_name[scene.nodes[joints[j]][0]['name']] = rows, np.c_[xyz[rows], np.ones(len(rows))] * w[rows, k, None]
    return xyz, by_name


def shoe_extrema(side, intervals, matrices):
    import numpy as np
    xyz, by_name = side
    n = len(matrices['Root'])
    on = np.zeros(n, bool)
    for a, b in intervals:  # half-open authored supports, never inferred from y
        if not 0 <= a < b <= n:
            raise ValueError('Invalid stance interval')
        on[a:b] = True
    floor = np.empty(n)
    for a in range(0, n, 128):
        span = slice(a, min(n, a + 128))
        y = np.zeros((span.stop - a, len(xyz)))
        for name, (rows, homogeneous) in by_name.items():
            y[:, rows] += np.einsum('ik,jk->ij', matrices[name][span, 1], homogeneous)
        floor[span] = y.min(axis=1) * 1000.
    return [max(0., -floor.min()), max(0., floor[on].max())]


def measure(path, ref):
    import numpy as np
    sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / 'scripts')]
    from charbuild.delivery import read_scene, tracks
    from glm_edition import verify_glm
    scene = read_scene(path)
    rest, mesh = scene.sample()
    verify_glm(scene, mesh)
    names = {scene.nodes[j][0]['name']: j for j in scene.skins[0][0]}
    if len(names) != len(scene.skins[0][0]) or {a['name'] for a in scene.source.doc['animations']} != set(ref['ticks']):
        raise ValueError('Check duplicate names or mismatched clips')
    tips = {name: endpoint(scene, j, rest, ref['end_length_mm']) for name, j in names.items()
            if name.split('.')[0] in GROUPS}
    if len(tips) != 238 or not set(ref['end_length_mm']).issubset(tips):
        raise ValueError('Check the nine groups and terminal joint names')
    pin = rest[names['Tail.01']][:, 3]
    tail, skin = cloud(scene, lambda s: s == 'Tail.FoxBrush')
    vertex = np.argmin(np.linalg.norm(tail - tips['Tail.12'][:3], axis=1))
    if np.linalg.norm(tail[vertex] - tips['Tail.12'][:3]) > 1e-6:
        raise ValueError('Tail tip landmark does not match the bind mesh')
    shoes = {s: cloud(scene, lambda k: k.startswith(('Legs.', 'Pen.Legs.')) and k.endswith('.'+s))
             for s in 'LR'}
    legs = {j for name, j in names.items() if name.split('.')[0] in ('Root', 'Pelvis', 'Thigh', 'Shin', 'Foot', 'Toe')}
    clip_rows, settling, feet = {}, {}, {}
    for clip in scene.source.doc['animations']:
        key = clip['name']
        channels = tracks(scene.source, clip, scene.nodes, scene.defaults)
        times = np.arange(ref['ticks'][key]) / ref['hz']
        duration = max(float(t.time[-1]) for t in channels.values())
        if (abs(times[-1] - duration) > 1e-6 or min(t.time[0] for t in channels.values()) != 0
                or any(t.mode != 'LINEAR' or prop == 'scale' for (_, prop), t in channels.items())):
            raise ValueError('Unexpected shot timing or interpolation: ' + key)
        m = palette(scene, channels, times, set(names.values()))
        root = m['Root']
        err = (m['Tail.01'] - m['Pelvis']) @ pin
        marker = sum(m[k][:, :3] @ p[rows == vertex].sum(axis=0)
                     for k, (rows, p) in skin.items())
        tip = (m['Tail.12'] @ tips['Tail.12'])[:, :3]
        clip_rows[key] = [np.linalg.norm(root[-1, :3, 3] - root[0, :3, 3])*1000,
                          np.linalg.norm(err[:, :3], axis=1).max()*1000,
                          displacement(marker[:, None], root).max(),
                          displacement(marker[:, None], m['Pelvis']).max(),
                          np.linalg.norm(tip - marker, axis=1).max()*1000]
        if key == 'Arrival':
            for group in GROUPS:
                points = np.stack([(m[k] @ v)[:, :3] for k, v in tips.items()
                                   if k.startswith(group+'.')], axis=1)
                dist = displacement(points, root)
                settling[group] = [dist.max(), dist[times >= ref['stop_s']].max(),
                                   dist[times >= times[-1] - ref['window_s']].max()]
        if key in ref['support_intervals']:
            grid = np.arange(round(times[-1]*ref['foot_hz']) + 1) / ref['foot_hz']
            lower = palette(scene, channels, grid, legs)
            for s in 'LR':
                feet[key+'.'+s] = shoe_extrema(shoes[s], ref['support_intervals'][key][s], lower)
    return {'clips': clip_rows, 'arrival': settling, 'shoes': feet}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--glm', type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('--out must be a new directory')
    ref = json.loads((HERE/'motion.json').read_text('utf-8'))
    try:
        actual = measure(args.glm, ref) if args.glm else ref['reference_mm']
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    args.out.mkdir(parents=True)
    failures = []
    for table, rows in actual.items():
        with (args.out/(table+'.csv')).open('x', encoding='utf8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['key'] + ref['columns_mm'][table])
            for name, values in rows.items():
                writer.writerow([name] + [f'{v:.8f}' for v in values])
                if args.glm:
                    for field, v, target in zip(ref['columns_mm'][table], values,
                                                ref['reference_mm'][table][name], strict=True):
                        if not abs(v-target) <= ref['repeat_tolerance_mm']:
                            failures.append([name, field, float(v), target])
    ratios = {k: last/peak if peak else None for k, (peak, _, last) in actual['arrival'].items()}
    report = dict(edition=ref['edition'], source='local GLB' if args.glm else 'published summary only',
                  hz=ref['hz'], ticks=ref['ticks'], total_ticks=sum(ref['ticks'].values()), foot_hz=ref['foot_hz'],
                  stop_s=ref['stop_s'], window_s=ref['window_s'], columns_mm=ref['columns_mm'],
                  measured_mm=actual, final_to_peak=ratios, repeat_tolerance_mm=ref['repeat_tolerance_mm'],
                  differences=failures if args.glm else None)
    (args.out/'summary.json').write_text(json.dumps(report, allow_nan=False, indent=1)+'\n', encoding='utf8')
    print(report['source'], report['total_ticks'], 'ticks;',
          str(len(failures)) + ' differences' if args.glm else 'GLB not read')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
