"""blender -b MODEL.blend --python-exit-code 1 -P digit_check.py -- --out REPORT.json

Probe one local X hinge at a time, on the evaluated glove, not on the bones
alone. No frame changes, keyframes or writes to the loaded Blender project.
"""
import argparse
from contextlib import contextmanager
import json
from math import radians
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_measure import Surface, bind_seam, geometry


DIGITS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
ANGLES = (10, 20)
TOL_MM = .01
MIN_MOTION_MM = .1
PARTS = ('Hands', 'Sleeves', 'Cuffs', 'Skirt')


@contextmanager
def neutral(rig, objects):
    """Suspend the action and NLA without deleting their data or changing slots."""
    keys = ('location', 'scale', 'rotation_quaternion', 'rotation_euler', 'rotation_axis_angle')
    saved = [(b, [tuple(getattr(b, k)) for k in keys]) for b in rig.pose.bones]
    outlines = [m for obj in objects for m in obj.modifiers
                if m.show_viewport and m.name.startswith('Outline')]
    mode = rig.data.pose_position
    anim = rig.animation_data
    if anim:
        action, slot, nla = anim.action, anim.action_slot, anim.use_nla
    try:
        if anim:
            anim.use_nla = False
            anim.action = None
        for m in outlines:
            m.show_viewport = False
        rig.data.pose_position = 'POSE'
        for b, _ in saved:
            b.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        yield
    finally:
        for b, values in saved:
            for k, v in zip(keys, values):
                setattr(b, k, v)
        for m in outlines:
            m.show_viewport = True
        rig.data.pose_position = mode
        if anim:
            anim.action = action
            if slot:
                anim.action_slot = slot
            anim.use_nla = nla
        bpy.context.view_layer.update()


def chains(rig, hand):
    """Anchor each distal tail to a unique eight-triangle tip fan, once in rest."""
    fans = np.zeros(len(hand.data.vertices), int)
    for polygon in hand.data.polygons:
        if len(polygon.vertices) == 3:
            fans[list(polygon.vertices)] += 1
    ids = np.flatnonzero(fans == 8)
    world = np.array([tuple(hand.matrix_world @ hand.data.vertices[i].co) for i in ids])
    if len(ids) != 10:
        raise ValueError(f'Expected 10 glove tip fans, got {len(ids)}')
    weighted = {g.group for v in hand.data.vertices for g in v.groups if g.weight > 0}
    used = set()
    for side in ('L', 'R'):
        for digit in DIGITS:
            names = [f'{digit}.{i:02d}.{side}' for i in (1, 2, 3)]
            parent = 'Hand.'+side
            for name in names:
                bone = rig.data.bones[name]
                if not bone.use_deform or not bone.parent or bone.parent.name != parent:
                    raise ValueError(f'{name}: invalid deform chain, expected parent {parent}')
                if hand.vertex_groups[name].index not in weighted:
                    raise ValueError(f'{name}: no glove weights')
                parent = name
            target = rig.matrix_world @ bone.tail_local
            distances = np.linalg.norm(world - target, axis=1)*1000
            nearest = int(distances.argmin())
            if distances[nearest] > TOL_MM or nearest in used:
                raise ValueError(f'{names[-1]}: no unique matching rest tip')
            used.add(nearest)
            yield f'{digit}.{side}', int(ids[nearest]), names


def snapshot(objects):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    return {k: geometry(obj.evaluated_get(graph)) for k, obj in objects.items()}


def binding(rig, objects, rest):
    """Both sewn rims are pinned. Free rows may follow the forearm cage, never the hand."""
    seam = bind_seam(rest['Sleeves'], rest['Cuffs'])
    if not seam[2] or len(seam[0]) != 80:
        raise ValueError('Expected two continuous 40-point sleeve/cuff seams')
    deform = {b.name for b in rig.data.bones if b.use_deform}
    fabric = {}
    if rig.get('tailor_cloth'):
        from cuff_cage import _controls, _field
        for side, pts in zip(('L','R'), rest['Cuffs'].v.reshape(2,480,3)):
            labels=['Forearm.'+side]+[name for name,*_ in _controls(side)]
            for name in labels[1:]:
                if rig.data.bones[name].parent.name != labels[0]:
                    raise ValueError('Sleeve carrier reparented: '+name)
            fabric[side] = labels, _field(pts).reshape(480,-1)
    for key, ids in (('Sleeves', seam[0]), ('Cuffs', range(len(rest['Cuffs'].v)))):
        obj = objects[key]
        groups = {g.index: g.name for g in obj.vertex_groups if g.name in deform}
        for i in ids:
            side = 'L' if rest[key].v[i, 0] > 0 else 'R'
            weights = {groups[g.group]: g.weight for g in obj.data.vertices[int(i)].groups
                       if g.group in groups and g.weight > 0}
            expected = {'Forearm.'+side: 1.}
            if key=='Cuffs' and fabric:
                labels, rows = fabric[side]
                expected = {label:w for label,w in zip(labels,rows[i%480]) if w>0.}
            if weights.keys()!=expected.keys() or any(abs(weights[k]-v)>2.e-6 for k,v in expected.items()):
                raise ValueError(f'{key} vertex {i}: invalid binding {weights}')
    return seam


def contacts(data, rest, seam):
    """Count unordered glove triangle pairs sharing no vertex; compare cloth separately."""
    xyz, faces = data['Hands']
    polygons = faces.tolist()
    tree = BVHTree.FromPolygons(xyz.tolist(), polygons, all_triangles=True)
    indices = [set(f) for f in polygons]
    hits = sorted((i, j) for i, j in tree.overlap(tree) if i < j and indices[i].isdisjoint(indices[j]))
    overlap, drift = {}, {}
    for key in PARTS[1:]:
        points, triangles = data[key]
        drift[key] = float(np.linalg.norm(points-rest[key].v, axis=1).max())
        cloth = rest[key].tree if drift[key] == 0 else BVHTree.FromPolygons(
            points.tolist(), triangles.tolist(), all_triangles=True)
        overlap[key] = len(tree.overlap(cloth))
    a, b, _ = seam
    gap = np.linalg.norm(data['Sleeves'][0][a]-data['Cuffs'][0][b], axis=1)
    return dict(self_pairs=len(hits), examples=hits[:4], cloth_pairs=overlap,
                cloth_motion_mm=drift, binding_gap_mm=float(gap.max()))


def measure():
    scene = bpy.context.scene
    rig = scene.objects['ArmGuide']
    objects = {k: scene.objects[k] for k in PARTS}
    for key in ('Hands', 'Cuffs', 'Sleeves'):
        if not any(m.type == 'ARMATURE' and m.object == rig and m.show_viewport
                   for m in objects[key].modifiers):
            raise ValueError(f'{key}: missing enabled ArmGuide skin')
    issues, rows = [], []
    with neutral(rig, objects.values()):
        digits = list(chains(rig, objects['Hands']))
        ids = [i for _, i, _ in digits]
        data = snapshot(objects)
        for key, (xyz, faces) in data.items():
            if len(xyz) != len(objects[key].data.vertices) or len(np.unique(faces)) != len(xyz):
                raise ValueError(f'{key}: skin must preserve the complete vertex set')
        tips = data['Hands'][0][ids]
        rest = {k: Surface(*data[k]) for k in PARTS[1:]}
        seam = binding(rig, objects, rest)
        baseline = contacts(data, rest, seam)
        for i, (digit, _, bones) in enumerate(digits):
            for name in bones:
                pose = rig.pose.bones[name]
                hinge = rig.matrix_world @ pose.bone.matrix_local
                local = hinge.inverted() @ Vector(tips[i]/1000.)
                for angle in ANGLES:
                    rotation = Matrix.Rotation(radians(angle), 4, 'X')
                    pose.matrix_basis = rotation
                    data = snapshot(objects)
                    moved = data['Hands'][0][ids]
                    delta = np.linalg.norm(moved-tips, axis=1)
                    expected = np.asarray(hinge @ rotation @ local)*1000
                    leaks = {key: float(delta[j]) for j, (key, _, _) in enumerate(digits)
                             if i != j and delta[j] > TOL_MM}
                    rows.append(dict(digit=digit, bone=name, degrees=angle,
                                     tip_mm=float(delta[i]), other_tip_mm=float(np.delete(delta, i).max()),
                                     leaking_tips_mm=leaks,
                                     hinge_error_mm=float(np.linalg.norm(moved[i]-expected)),
                                     **contacts(data, rest, seam)))
                pose.matrix_basis = Matrix.Identity(4)

    for row in [baseline, *rows]:
        label = f"{row['bone']} +{row['degrees']}" if 'bone' in row else 'neutral'
        if row['self_pairs'] or any(row['cloth_pairs'].values()):
            issues.append(label + ': surface intersection')
        if row['binding_gap_mm'] > TOL_MM or max(row['cloth_motion_mm'].values()) > TOL_MM:
            issues.append(label + ': cloth drift or broken seam')
        if 'bone' in row:
            if row['tip_mm'] < MIN_MOTION_MM or row['hinge_error_mm'] > TOL_MM:
                issues.append(label + ': fingertip does not follow hinge')
            if row['other_tip_mm'] > TOL_MM:
                issues.append(label + ': another fingertip moved')
    motion = [r['tip_mm'] for r in rows]
    summary = dict(tip_range_mm=[min(motion), max(motion)],
                   max_other_tip_mm=max(r['other_tip_mm'] for r in rows),
                   max_hinge_error_mm=max(r['hinge_error_mm'] for r in rows),
                   max_binding_gap_mm=max(r['binding_gap_mm'] for r in rows),
                   max_self_pairs=max(r['self_pairs'] for r in rows),
                   max_cloth_pairs={k: max(r['cloth_pairs'][k] for r in rows) for k in PARTS[1:]})
    return dict(ok=not issues, issues=issues, summary=summary, source=Path(bpy.data.filepath).name,
                axis='isolated local +X from rest; discrete poses only', tolerance_mm=TOL_MM,
                min_motion_mm=MIN_MOTION_MM, tip_vertices={key: i for key, i, _ in digits},
                neutral=baseline, joints=len(digits)*3, probes=len(rows), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args(sys.argv[sys.argv.index('--')+1:]).out
    if out.suffix.lower() != '.json':
        parser.error('Expected a JSON report path')
    try:
        report = measure()
    except (KeyError, ValueError) as error:
        report = dict(ok=False, source=Path(bpy.data.filepath).name, issues=[str(error)])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if not report['ok']:
        raise ValueError(f"{out}: {'; '.join(report['issues'])}")
    print('DIGIT CHECK', report['joints'], 'joints,', report['probes'], 'probes:', out)
