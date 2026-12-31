"""Measured F1 eye openings versus unoccluded corner projections in Kite.

python -B lid_widths.py plan.json Kite.glb --out NEW_FOLDER
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from reproject import Study, neutral, read, save
from audit import EYE
from charbuild.visibility import front_map
from charfit.camera import rotation


DENSITY = 1024
PITCHES = (-24, 0, 24)
YAWS = range(-90, 91)


def _meshes(study, parts):
    """Use the actual hair primitives, not all foreground clothing and props."""
    materials = study.scene.source.doc['materials']
    hair = []
    for node in parts:
        names = {materials[info['material']]['name'] for *_, info in study.scene.parts[node]}
        painted = [name.startswith('Ink.') for name in names]
        if any(painted):
            if not all(painted):
                raise ValueError("Hair and non-hair triangles share a node")
            hair.append(node)
    if not hair:
        raise ValueError("No Kite hair surfaces")
    keep = [study.face_id, *study.globe_types, *hair]
    body, _, locks, _, _ = study.panels({i: parts[i] for i in keep})
    return body, locks, [study.scene.nodes[i][0]['name'] for i in hair]


def _extent(labels, tag, offset, density):
    visible = (labels >= tag) & (labels < tag + 4)
    columns = np.flatnonzero(visible.any(axis=0))
    if not len(columns):
        return dict(xmin_D=None, xmax_D=None, width_D=0., columns=0, samples=0)
    a, b = (columns[[0, -1]] + offset + [-.5, .5]) / density
    return dict(xmin_D=float(a), xmax_D=float(b), width_D=float(b - a),
                columns=len(columns), samples=int(np.count_nonzero(visible)))


def _pair(row, key, values):
    for side, data in values.items():
        row.update({f'{key}_{side}_{k}': v for k, v in data.items()})
    near = values[row['near']]['width_D']
    far = values[row['far']]['width_D']
    row[key + '_far_over_near'] = far / near if near else None
    row[key + '_near_over_far'] = near / far if far else None


def _view(body, hair, eye_rows, corners, yaw, pitch, density):
    matrix = rotation(yaw, pitch, 0.)
    p, f, tags = body
    xyz = p @ matrix.T
    # A convex box around EVERY projected cup and globe vertex contains
    # every candidate eye triangle, even if no rim corner is visible.
    xy = xyz[eye_rows, :2] * density
    lo = np.floor(xy.min(axis=0)).astype(int) - 1
    hi = np.ceil(xy.max(axis=0)).astype(int) + 1
    size = hi - lo + 1
    principal = [-lo[0], hi[1]]
    raw, depth = front_map(xyz, f, tags, size, density, principal)
    hp, hf, ht = hair
    _, front = front_map(hp @ matrix.T, hf, ht, size, density, principal)
    row = dict(yaw=yaw, pitch=pitch, near='R' if yaw >= 0 else 'L',
               far='L' if yaw >= 0 else 'R', equal_depth=yaw == 0)
    _pair(row, 'bare', {k: _extent(raw, tag, lo[0], density) for k, tag in EYE.items()})
    raw[front > depth] = 0
    _pair(row, 'hair', {k: _extent(raw, tag, lo[0], density) for k, tag in EYE.items()})
    proxy = {}
    for side, pair in corners.items():
        inner, outer = map(float, pair @ matrix[0])
        proxy[side] = dict(inner_D=inner, outer_D=outer, xmin_D=min(inner, outer),
                           xmax_D=max(inner, outer), width_D=abs(outer - inner))
    _pair(row, 'corners', proxy)
    return row


def setup(study, frame):
    origin, spacing = neutral(study)
    _, _, parts = study.get(frame)
    if study.errors:
        raise ValueError(study.errors)
    body, hair, names = _meshes(study, parts)
    body, hair = [((v - origin) / spacing, f, t) for v, f, t in (body, hair)]
    _, tri, labels = body
    eye_rows = np.unique(tri[labels >= min(EYE.values())])
    ids = {k: loop[0, [0, -1]] for k, loop in study.aperture.items()}
    face = parts[study.face_id][0]
    corners = {k: (face[pair] - origin) / spacing for k, pair in ids.items()}
    return (body, hair, eye_rows, corners), origin, spacing, names, ids


def aperture(study, frame, yaw, pitch):
    """Head-local, roll-removed exposure at a delivered expression."""
    args = setup(study, frame)[0]
    return _view(*args, yaw, pitch, DENSITY)


def measure(study):
    args, origin, spacing, names, ids = setup(study, 1)
    corners = args[-1]
    rows = [_view(*args, yaw, pitch, DENSITY)
            for pitch in PITCHES for yaw in YAWS]
    return dict(
        schema='kite-lid-widths/1', frame=1, roll=0, pitch=list(PITCHES), yaw_step=YAWS.step,
        origin_U=origin, D_U=spacing, meters_per_U=study.unit, samples_per_D=DENSITY,
        step_D=1. / DENSITY, step_U=spacing / DENSITY, hair_nodes=names,
        face_node=study.face_id, inner_outer_rows=ids, inner_outer_xyz_D=corners,
        convention=[
            'Orthographic, head local, X right and Y up. Positive yaw turns right; positive pitch looks down.',
            'D is F1 frontal iris chord-centre spacing. X is relative to their fixed 3D midpoint.',
            'R is anatomical right (frontal screen left). Positive yaw: R near; negative yaw: L near.',
            'At zero yaw depths tie; R is the reporting denominator in far_over_near, not actually nearer.',
            'bare: nearest double-sided Face (including nose and lid ink) or Globe triangle. '
            'Measure the union of socket white, sclera, iris and pupil hits by side.',
            'hair: additionally reject hits strictly behind hair. No outline hull, transparent tint, '
            'virtual aperture, garments, props or other foreground.',
            'xmin/xmax are outer cell edges of the leftmost/rightmost occupied columns. '
            'Width includes intervening gaps; columns and samples count only hits.',
            'No sampled visibility: zero width, null bounds. Zero denominator: null ratio. '
            'The sample step is grid resolution, not an error bound for thin or missed fragments.',
            'corners: project the actual shared inner/outer Face rows without a depth test. '
            'Their unsigned span can increase again after their projected order reverses.'
        ], rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('Supply a new output folder')
    report = measure(Study(read(args.plan), args.glb))
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / 'widths.json', report)
    rows = report['rows']
    with (args.out / 'widths.csv').open('x', encoding='utf8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'F1 views, D =', report['D_U'], 'U, grid =', report['step_U'], 'U')


if __name__ == '__main__':
    main()
