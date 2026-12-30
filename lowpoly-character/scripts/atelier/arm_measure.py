"""blender -b FILE.blend --python-exit-code 1 -P arm_measure.py -- --glb FILE.glb --out out.json

Sample the evaluated ArmGuide and cloth without saving or keyframing the scene.
Coordinates are Blender world X right, Y back, Z up; one sheet unit is 2 mm.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree


PARTS = ('Hands', 'Sleeves', 'Cuffs', 'Skirt', 'HairBack', 'HairShell')
BONES = ('UpperArm', 'Forearm', 'Hand')
PROBES = {'neutral': (0, 0), 'hand_minus': (0, -8), 'hand_plus': (0, 8),
          'forearm_minus': (-6, 0), 'forearm_plus': (6, 0),
          'flex': (6, 8), 'extend': (-6, -8), 'inward': (6, -8), 'outward': (-6, 8)}
STEP_MM = .1


def geometry(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    vertices = np.array([tuple(obj.matrix_world @ v.co) for v in mesh.vertices]) * 1000
    return vertices, np.array([tuple(t.vertices) for t in mesh.loop_triangles])


class Surface:
    def __init__(self, vertices, faces, sign=None):
        if sign:
            faces = faces[sign * vertices[faces, 0].mean(axis=1) > 0]
        used, ids = np.unique(faces, return_inverse=True)
        self.v, self.f = vertices[used], ids.reshape(-1, 3)
        edges = np.stack((self.f, np.roll(self.f, 1, axis=1)), axis=-1).reshape(-1, 2)
        self.edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.border = self.edges[count == 1]
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)


def clearance(a, b):
    """Surface contact, not penetration depth. Include edge-to-edge minima."""
    overlap = len(a.tree.overlap(b.tree))
    if overlap:
        return dict(overlap_pairs=overlap, sampled_gap_mm=0.)
    if len(a.v) > len(b.v):
        a, b = b, a
    nearby = b.tree.find_nearest
    distances = np.array([nearby(p)[3] for p in a.v])
    best = min(float(distances.min()), min(a.tree.find_nearest(p)[3] for p in b.v))
    # Distance to a surface is 1-Lipschitz. Along an edge of length L it
    # cannot fall below (d0+d1-L)/2. Sample only edges that can improve best.
    start, end = a.v[a.edges].transpose(1, 0, 2)
    lengths = np.linalg.norm(end-start, axis=1)
    low = (distances[a.edges].sum(axis=1)-lengths) / 2
    for i in np.flatnonzero(low < best):
        if low[i] < best:
            for p in np.linspace(start[i], end[i], math.ceil(lengths[i]/STEP_MM)+1)[1:-1]:
                best = min(best, nearby(p)[3])
    return dict(overlap_pairs=0, sampled_gap_mm=best)


def bind_seam(sleeve, cuff):
    """Match the open black rim to the nearest white boundary in neutral only."""
    a, b = np.unique(sleeve.border), np.unique(cuff.border)
    if not len(a) or not len(b):
        raise ValueError('Missing open boundary at sleeve/cuff binding')
    pair = np.linalg.norm(sleeve.v[a, None] - cuff.v[b], axis=-1).argmin(axis=1)
    mapped = b[pair]
    edges = set(map(tuple, cuff.border))
    linked = np.sort(mapped[np.searchsorted(a, sleeve.border)], axis=1)
    continuous = len(np.unique(mapped)) == len(a) and all(tuple(e) in edges for e in linked)
    return a, mapped, continuous


def glove_section(hand, wrist, axis):
    """Perimeter centroid of the actual glove cut normal to the forearm."""
    tri = hand.v[hand.f]
    d = (tri-wrist) @ axis
    hit = (d < 0) != np.roll(d < 0, 1, axis=1)
    a, b = tri[hit], np.roll(tri, 1, axis=1)[hit]
    t = d[hit] / (d[hit] - np.roll(d, 1, axis=1)[hit])
    segments = (a + (b-a) * t[:, None]).reshape(-1, 2, 3)
    lengths = np.linalg.norm(segments[:, 0]-segments[:, 1], axis=1)
    if lengths.sum() == 0:
        return None
    return np.average(segments.mean(axis=1), axis=0, weights=lengths)


def measure_side(rig, side, hand, sleeve, cuff, skirt, hair, binding):
    bones = [rig.pose.bones[f'{key}.{side}'] for key in BONES]
    ends = np.array([[tuple(rig.matrix_world @ p) for p in (b.head, b.tail)] for b in bones])*1000
    lengths = np.linalg.norm(ends[:, 1]-ends[:, 0], axis=1)
    shoulder, elbow, wrist = ends[:, 0]
    axis = (ends[1, 1]-elbow) / lengths[1]
    tip = hand.v[hand.v[:, 2].argmin()]
    a, b, continuous = binding
    gap = np.linalg.norm(sleeve.v[a]-cuff.v[b], axis=1)

    def projection(point):
        if point is None:
            return None
        along = (point-elbow) @ axis
        return dict(t=float(along/lengths[1]), offset_mm=math.dist(point, elbow+along*axis))

    return dict(joints_sheet=(np.array([shoulder, elbow, wrist, ends[2, 1], tip])/2).tolist(),
                lengths_mm=dict(zip(BONES, lengths.tolist())),
                joint_gaps_mm=np.linalg.norm(ends[:-1, 1]-ends[1:, 0], axis=1).tolist(),
                wrist=projection(wrist), glove=projection(glove_section(hand, wrist, axis)),
                seam=dict(points=len(a), paired_edges=continuous, max_gap_mm=float(gap.max()),
                          centre=projection(sleeve.v[a].mean(axis=0))),
                surfaces={'Hands/Cuffs': clearance(hand, cuff), 'Hands/Sleeves': clearance(hand, sleeve),
                          'Hands/Skirt': clearance(hand, skirt), 'Cuffs/Skirt': clearance(cuff, skirt),
                          'Sleeves/Skirt': clearance(sleeve, skirt),
                          'Sleeves/Hair': clearance(sleeve,hair), 'Cuffs/Hair': clearance(cuff,hair),
                          'Hands/Hair': clearance(hand,hair)})


class ExportedArms:
    """Pose the exported skin independently, using the viewer's local Z rotations."""

    def __init__(self, path):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from inspect_glb import GLB, nodes, local_matrix
        glb = GLB(path)
        self.transforms = []
        self.panels = {}
        self.correspondence = {}
        for i, node, _, ancestors in nodes(glb.doc):
            name = node.get('name', '')
            local = local_matrix(node)
            self.transforms.append((i, ancestors[-1] if ancestors else None, local,
                                    name.split('.')[0], np.array(node.get('scale', [1.]*3))))
            if name not in PARTS[:3]:
                continue
            skin = glb.doc['skins'][node['skin']]
            inv = glb.array(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
            prims = glb.doc['meshes'][node['mesh']]['primitives']
            p, j, w = [np.vstack([glb.array(q['attributes'][key]) for q in prims])
                       for key in ('POSITION','JOINTS_0','WEIGHTS_0')]
            self.panels[name] = skin['joints'], inv, np.c_[p, np.ones(len(p))], j, w

    def compare(self, parts, forearm, hand):
        from mathutils.kdtree import KDTree
        world = {}
        angles = {'Forearm': forearm, 'Hand': hand}
        for i, parent, local, bone, scale in self.transforms:
            if bone in angles:
                # Three.js changes the quaternion between translation and scale.
                c, s = math.cos(math.radians(angles[bone])), math.sin(math.radians(angles[bone]))
                rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                local = local.copy()
                local[:3,:3] = ((local[:3,:3] / scale) @ rot) * scale
            world[i] = local if parent is None else world[parent] @ local
        report = {}
        for name, (target, _) in zip(PARTS[:3], parts):
            joints, inv, points, ids, weights = self.panels[name]
            skin = np.array([world[j] for j in joints]) @ inv
            posed = np.einsum('vi,vijk,vk->vj', weights, skin[ids], points)
            mm = posed[:, [0,2,1]] * [1000.,-1000.,1000.]
            # Establish a single correspondence in neutral, including all UV
            # and split-normal duplicates. Re-matching a moving finger can hide drift.
            if name not in self.correspondence:
                tree = KDTree(len(target))
                for i, p in enumerate(target):
                    tree.insert(p, i)
                tree.balance()
                mapping = np.array([tree.find(p)[1] for p in mm])
                if len(np.unique(mapping)) != len(target):
                    raise ValueError(f'{name}: export does not cover the complete sleeve/hand cage')
                self.correspondence[name] = mapping
            error = np.linalg.norm(mm-target[self.correspondence[name]],axis=1)
            if not np.isfinite(error).all() or error.max() > .01:
                raise ValueError(f'{name}: GLB skin deviates from Blender by {error.max():.6f} mm')
            report[name] = dict(glb_vertices=len(mm), blender_vertices=len(target),
                                max_error_mm=float(error.max()))
        return report


def measure(glb_path=None):
    exported = ExportedArms(glb_path) if glb_path is not None else None
    scene = bpy.context.scene
    rig = scene.objects.get('ArmGuide')
    if rig is None or rig.type != 'ARMATURE':
        raise ValueError('No ArmGuide armature: no arm measurements taken')
    controls = [(rig.pose.bones[f'{name}.{side}'], i)
                for side in ('L', 'R') for i, name in enumerate(BONES)]
    channels = ('location', 'scale', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle')
    original = [(b, [tuple(getattr(b, key)) for key in channels]) for b, _ in controls]
    position = rig.data.pose_position
    outlines = [(m, m.show_viewport, m.show_render) for o in scene.objects
                for m in o.modifiers if m.name.lower().startswith('outline')]
    poses, bindings, rest = {}, {}, {}
    try:
        for m, _, _ in outlines:
            m.show_viewport = m.show_render = False
        rig.data.pose_position = 'POSE'
        for name, (forearm, hand) in PROBES.items():
            for b, i in controls:
                b.matrix_basis = Matrix.Rotation(math.radians((0, forearm, hand)[i]), 4, 'Z')
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            parts = [geometry(scene.objects[k].evaluated_get(graph)) for k in PARTS]
            skirt = Surface(*parts[3])
            back,shell=parts[4:]
            hair=Surface(np.vstack([back[0],shell[0]]),np.vstack([back[1],shell[1]+len(back[0])]))
            row = poses[name] = dict(forearm_z_deg=forearm, hand_z_deg=hand)
            if exported:
                row['glb_skin'] = exported.compare(parts, forearm, hand)
            for side, sign in (('L', 1), ('R', -1)):
                glove, sleeve, cuff = [Surface(*data, sign) for data in parts[:3]]
                if name == 'neutral':
                    bindings[side] = bind_seam(sleeve, cuff)
                    rest[side] = glove.v
                row[side] = measure_side(rig.evaluated_get(graph), side, glove, sleeve, cuff,
                                         skirt, hair, bindings[side])
                row[side]['max_glove_motion_mm'] = float(np.linalg.norm(glove.v-rest[side], axis=1).max())
    finally:
        for b, values in original:
            for key, value in zip(channels, values):
                setattr(b, key, value)
        rig.data.pose_position = position
        for m, viewport, render in outlines:
            m.show_viewport, m.show_render = viewport, render
        bpy.context.view_layer.update()
    return dict(joints_sheet=poses['neutral']['L']['joints_sheet'], poses=poses,
                axes='world XYZ: right/back/up, 2 mm per sheet unit; L = +X; angles about local Z',
                joint_order='shoulder, elbow, wrist, palm (Hand tail), lowest glove vertex',
                forearm='t: elbow 0 to forearm tail 1; offset: perpendicular to axis. '
                        'glove: perimeter centre of wrist cut; null if no cut',
                clearance='BVH triangle overlap pairs, not penetration depth. Vertex/face both ways '
                          'and edge samples. Discrete poses only; float error not included.',
                edge_sampling_error_mm=STEP_MM/2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--glb', type=Path, help='Compare the sibling GLB skin against the posed Blender vertices')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    out = args.out
    if out.suffix.lower() != '.json':
        parser.error('Expected a JSON report path')
    report = measure(args.glb)
    if args.glb:
        report['export'] = dict(file=args.glb.name, tolerance_mm=.01,
                                matching='Nearest in neutral pose only; fixed for the whole sweep.')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('ARM MEASURE', out)
