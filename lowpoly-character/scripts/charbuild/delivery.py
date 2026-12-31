"""Read back a self-contained triangle GLB without a DCC or a character template.

python delivery.py INPUT.glb --out REPORT.json [--meters-per-unit 0.01]
0: passed selected checks. 1: invalid data or failed policy. 2: unsupported or I/O.
All geometry is evaluated in glTF world metres, including default morph and skin.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'atelier'))
try:
    from inspect_glb import GLB, local_matrix, surfaces
    from motion_glb import _Track, _delta
finally:
    sys.path.pop(0)


class Unsupported(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ValueError(message)


def item(rows, index, label):
    require(type(index) is int and 0 <= index < len(rows), f'Invalid {label} index {index!r}')
    return rows[index]


class Source(GLB):
    """Guard the common reader's offsets and indices before NumPy takes a view."""

    def __init__(self, path):
        try:
            super().__init__(path)
        except (ValueError, struct.error):
            # The common loader requires one embedded BIN chunk. A valid
            # container may instead point outside itself; never follow URIs.
            if any('uri' in b for b in getattr(self, 'doc', {}).get('buffers', [])):
                raise Unsupported('External or URI buffers are not read') from None
            raise

    def view(self, index):
        item(self.doc['bufferViews'], index, 'bufferView')
        return super().view(index)

    def descriptor(self, index, shape=None, types=None):
        a = item(self.doc['accessors'], index, 'accessor')
        label = f'accessor {index}'
        if shape:
            require(a['type'] == shape and a['componentType'] in types, f'Expected {shape} at {label}')
        if a.get('normalized'):
            require(a['componentType'] in (5120, 5121, 5122, 5123), f'Invalid normalization at {label}')
        require(type(a['count']) is int and a['count'] > 0, f'Invalid count at {label}')
        if 'bufferView' in a:
            view = item(self.doc['bufferViews'], a['bufferView'], 'bufferView')
            dim = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}.get(a['type'])
            if not dim:
                raise Unsupported(f"{label}: layout {a['type']}")
            size = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[a['componentType']]
            width = dim * size
            step, off = view.get('byteStride', width), a.get('byteOffset', 0)
            require(step >= width and step % size == 0 and off >= 0 and off % size == 0
                    and off + step * (a['count'] - 1) + width <= view['byteLength'],
                    f'Invalid offset, count or stride at {label}')
        return a

    def array(self, index):
        a = self.descriptor(index)
        if 'sparse' in a or 'bufferView' not in a:
            raise Unsupported(f'accessor {index}: sparse or implicit data outside morph targets')
        return super().array(index)

    def morph(self, index, size):
        a = self.descriptor(index, 'VEC3', (5126,))
        require(a['count'] == size, f'Morph {index}: vertex count mismatch')
        if 'sparse' in a:
            sp = a['sparse']
            require(0 < sp['count'] <= size and all(sp[k].get('byteOffset', 0) >= 0
                    for k in ('indices', 'values')), f'Morph {index}: bad sparse data')
        return _delta(self, index)


def resources(src, report):
    doc = src.doc
    if doc['asset']['version'] != '2.0':
        raise Unsupported('Expected glTF 2.0')
    if not doc.get('scenes'):
        raise Unsupported('No scene graph to measure')
    if 'scene' not in doc:
        report['warnings'].append('No default scene declared; measuring scene 0')
    extensions = set(doc.get('extensionsUsed', []))
    required = set(doc.get('extensionsRequired', []))
    handled = {'KHR_materials_unlit', 'KHR_texture_transform'}
    blocked = {'EXT_meshopt_compression', 'KHR_draco_mesh_compression', 'EXT_mesh_gpu_instancing',
               'KHR_mesh_quantization', 'KHR_animation_pointer'}
    unknown = (required - handled) | (extensions & blocked)
    if unknown:
        raise Unsupported('Unsupported extensions: ' + ', '.join(sorted(unknown)))
    if extensions - handled:
        report['warnings'].append('Only core fallback data measured for: ' +
                                  ', '.join(sorted(extensions - handled)))
    for i, image in enumerate(doc.get('images', [])):
        if 'uri' in image or image.get('mimeType') not in ('image/png', 'image/jpeg'):
            raise Unsupported(f'Image {i}: expected embedded PNG/JPEG bufferView')
    for texture in doc.get('textures', []):
        if 'source' not in texture and texture.get('extensions'):
            raise Unsupported('No PNG/JPEG fallback for extension texture')
        item(doc.get('images', []), texture['source'], 'image')
        if 'sampler' in texture:
            item(doc['samplers'], texture['sampler'], 'sampler')
    report['images'], report['materials'] = surfaces(src)
    for raw, material in zip(doc.get('materials', []), report['materials']):
        for key, info in material['maps'].items():
            slot = raw.get(key, raw.get('pbrMetallicRoughness', {}).get(key))
            transform = slot.get('extensions', {}).get('KHR_texture_transform', {})
            info['uv'] = transform.get('texCoord', info['uv'])
            require(type(info['uv']) is int and info['uv'] >= 0, f'Invalid UV set for {key}')
        material['alpha'] = raw.get('alphaMode', 'OPAQUE')


def tree(doc):
    """Visit each active node once, in parent-before-child order. Names are labels."""
    scene = item(doc['scenes'], doc.get('scene', 0), 'scene')
    pending = [(i, None) for i in reversed(scene.get('nodes', []))]
    result = {}
    while pending:
        i, parent = pending.pop()
        node = item(doc['nodes'], i, 'node')
        require(i not in result, f'Node {i}: cycle, duplicate root or multiple parents')
        if 'EXT_mesh_gpu_instancing' in node.get('extensions', {}):
            raise Unsupported(f'Node {i}: GPU instancing')
        if 'matrix' in node:
            require(not {'translation', 'rotation', 'scale'}.intersection(node)
                    and len(node['matrix']) == 16, f'Node {i}: matrix/TRS conflict or size')
        for field, size in (('rotation', 4), ('scale', 3), ('translation', 3)):
            if field in node:
                require(np.shape(node[field]) == (size,), f'Node {i}: bad {field}')
        if 'rotation' in node:
            require(abs(np.linalg.norm(node['rotation']) - 1.) <= .001, f'Node {i}: non-unit rotation')
        local = local_matrix(node)
        require(np.isfinite(local).all() and np.allclose(local[3], [0., 0., 0., 1.], atol=1e-7),
                f'Node {i}: non-finite or non-affine matrix')
        result[i] = (node, parent, local)
        pending.extend((j, i) for j in reversed(node.get('children', [])))
    return result


def skin_data(src, index, nodes):
    skin = item(src.doc['skins'], index, 'skin')
    joints = skin['joints']
    require(joints and len(joints) == len(set(joints)) and
            all(type(k) is int and k in nodes for k in joints), f'Skin {index}: invalid joints')
    if 'skeleton' in skin:
        for j in joints:
            while j is not None and j != skin['skeleton']:
                j = nodes[j][1]
            require(j is not None, f'Skin {index}: skeleton is not an ancestor of every joint')
    inv = np.tile(np.eye(4), (len(joints), 1, 1))
    if 'inverseBindMatrices' in skin:
        a = skin['inverseBindMatrices']
        src.descriptor(a, 'MAT4', (5126,))
        inv = src.array(a)[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
        require(len(inv) == len(joints) and np.allclose(inv[:, 3], [0., 0., 0., 1.], atol=1e-7),
                f'Skin {index}: invalid inverse bind matrices')
    return joints, inv


def influences(attrs, joints, label, info, errors):
    sets = sorted(int(k[7:]) for k in attrs if k.startswith('JOINTS_'))
    other = sorted(int(k[8:]) for k in attrs if k.startswith('WEIGHTS_'))
    require(sets and sets == other == list(range(len(sets))), f'{label}: unpaired or absent skin channels')
    ids = np.hstack([attrs[f'JOINTS_{k}'] for k in sets])
    weights = np.hstack([attrs[f'WEIGHTS_{k}'] for k in sets]).astype(float)
    require(ids.max() < len(joints) and weights.min() >= 0., f'{label}: invalid joint or negative weight')
    used = weights > 0.
    nz = np.sort(np.where(used, ids.astype(int), -1), axis=1)
    require(not np.any((nz[:, 1:] >= 0) & (np.diff(nz, axis=1) == 0)), f'{label}: duplicate joint influence')
    extent = float(np.max(abs(weights.sum(axis=1) - 1.)))
    if extent > 1e-5:
        errors.append(f'{label}: max weight sum error {extent:g}')
    info.update(weight_error=extent, max_influences=int(used.sum(axis=1).max()),
                joints_used=len(np.unique(ids[used])))
    return ids, weights


def primitive(src, prim, count, joints, label, report, policy):
    if prim.get('mode', 4) != 4 or 'KHR_draco_mesh_compression' in prim.get('extensions', {}):
        raise Unsupported(f'{label}: expected uncompressed TRIANGLES')
    attrs = {}
    for key, index in prim['attributes'].items():
        if key in ('POSITION', 'NORMAL', 'TANGENT'):
            src.descriptor(index, 'VEC4' if key == 'TANGENT' else 'VEC3', (5126,))
        elif key.startswith(('TEXCOORD_', 'JOINTS_', 'WEIGHTS_')):
            joint = key.startswith('JOINTS_')
            a = src.descriptor(index, 'VEC2' if key.startswith('TEXCOORD_') else 'VEC4',
                               (5121, 5123) if joint else (5121, 5123, 5126))
            need_norm = not joint and a['componentType'] != 5126
            require(a.get('normalized', False) == need_norm, f'{label}: invalid {key} normalization')
        attrs[key] = src.array(index)
    p = attrs['POSITION'].astype(float)
    require(all(len(v) == len(p) for v in attrs.values()), f'{label}: vertex count mismatch')
    if 'indices' in prim:
        i = prim['indices']
        src.descriptor(i, 'SCALAR', (5121, 5123, 5125))
        idx = src.array(i).ravel()
    else:
        idx = np.arange(len(p), dtype=np.uint32)
    require(idx.dtype.kind == 'u' and len(idx) % 3 == 0 and idx.max() < len(p),
            f'{label}: triangle index type, count or range')
    f = idx.reshape(-1, 3)
    info = dict(vertices=len(p), referenced_vertices=len(np.unique(idx)),
                triangles=len(f), material=prim.get('material'),
                attributes=sorted(attrs), uv={})
    if 'material' in prim:
        mat = item(report['materials'], prim['material'], 'material')
        for slot, link in mat['maps'].items():
            if f"TEXCOORD_{link['uv']}" not in attrs:
                report['errors'].append(f"{label}: missing TEXCOORD_{link['uv']} for {slot}")
    for key, uv in attrs.items():
        if key.startswith('TEXCOORD_'):
            a, b, c = uv[f].astype(float).transpose(1, 0, 2)
            area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
            info['uv'][key] = dict(min=uv.min(0).tolist(), max=uv.max(0).tolist(),
                                   collapsed=int(np.sum(area == 0.)), negative=int(np.sum(area < 0.)))
    if policy.require_uv and not info['uv']:
        report['errors'].append(f'{label}: missing required UV')
    influence = None
    if joints is not None:
        influence = influences(attrs, joints, label, info, report['errors'])
        if policy.max_influences is not None and info['max_influences'] > policy.max_influences:
            report['errors'].append(f'{label}: {info["max_influences"]} influences over limit')
    elif any(k.startswith(('JOINTS_', 'WEIGHTS_')) for k in attrs):
        report['warnings'].append(f'{label}: ignoring skin attributes on an unskinned instance')
    targets = prim.get('targets', [])
    require(len(targets) == count, f'{label}: inconsistent morph counts')
    deltas = {}
    for t, target in enumerate(targets):
        require(target, f'{label}: empty morph {t}')
        for key, index in target.items():
            if key not in ('POSITION', 'NORMAL', 'TANGENT'):
                raise Unsupported(f'{label}: morph attribute {key}')
            delta = src.morph(index, len(p))
            if key == 'POSITION':
                deltas[t] = delta
    return p, f, influence, deltas, info


def bounds(p):
    return [p.min(axis=0).tolist(), p.max(axis=0).tolist()]


def pose(nodes, defaults, skins, parts, channels, seconds):
    changes, weights, world = {}, defaults.copy(), {}
    for (i, key), track in channels.items():
        value = track.sample(seconds)
        if key == 'weights':
            weights[i] = value
        else:
            changes.setdefault(i, {})[key] = value
    for i, (node, parent, local) in nodes.items():
        if i in changes:
            local = local_matrix({**node, **changes[i]})
        world[i] = local if parent is None else world[parent] @ local
        require(np.isfinite(world[i]).all(), f'Non-finite world matrix on node {i}')
    palettes = {k: np.array([world[j] for j in joints]) @ inv for k, (joints, inv) in skins.items()}
    result = {}
    for i, pieces in parts.items():
        transforms = world[i][:3]
        clouds = []
        for p, f, influences_, deltas, info in pieces:
            # Morph in local space. The skin palette already maps into world
            # coordinates; reapplying the mesh transform would move it twice.
            pts = p.copy()
            for t, delta in deltas.items():
                pts += weights[i][t] * delta
            if influences_ is None:
                xyz = pts @ transforms[:, :3].T + transforms[:, 3]
            else:
                ids, w = influences_
                palette = palettes[nodes[i][0]['skin']]
                xyz = np.zeros_like(pts)
                for j in range(w.shape[1]):
                    use = w[:, j] > 0.
                    if not use.any():
                        continue
                    mat = palette[ids[use, j], :3]
                    xyz[use] += w[use, j, None] * (
                        np.einsum('nij,nj->ni', mat[:, :, :3], pts[use]) + mat[:, :, 3])
            require(np.isfinite(xyz).all(), f'Node {i}: non-finite positions at {seconds:g}s')
            clouds.append(xyz)
        result[i] = clouds
    return world, result


def geometry(parts, points, threshold, rest=None):
    limits, bad, motion = [], 0, 0.
    for i, pieces in parts.items():
        for j, (_, f, _, _, info) in enumerate(pieces):
            p = points[i][j]
            tri = p[f]
            a, b, c = tri.transpose(1, 0, 2)
            area = .5 * np.linalg.norm(np.cross(b-a, c-a), axis=1)
            low = int(np.sum((area == 0.) | (area < threshold)))
            bad += low
            box = bounds(tri.reshape(-1, 3))
            limits.extend(box)
            if rest is None:
                info.update(bounds_m=box, min_area_m2=float(area.min()), degenerate=low)
            else:
                d = np.linalg.norm(p-rest[i][j], axis=1)
                motion = max(motion, float(d[f].max()))
    return dict(bounds_m=bounds(np.asarray(limits)), degenerate=bad, max_delta_m=motion)


def tracks(src, anim, nodes, defaults):
    result = {}
    for channel in anim['channels']:
        target = channel['target']
        field = target['path']
        if field not in ('translation', 'rotation', 'scale', 'weights'):
            raise Unsupported(f'Animation target path: {field}')
        i = target['node']
        require(i in nodes and (i, field) not in result, f'Absent or duplicate target {i}/{field}')
        if field == 'weights':
            width = len(defaults.get(i, ()))
            require(width, f'Node {i}: morph animation without targets')
        else:
            require('matrix' not in nodes[i][0], f'Node {i}: animated TRS on a matrix')
            width = 4 if field == 'rotation' else 3
        sampler = item(anim['samplers'], channel['sampler'], 'animation sampler')
        mode = sampler.get('interpolation', 'LINEAR')
        if mode not in ('LINEAR', 'STEP', 'CUBICSPLINE'):
            raise Unsupported(f'Interpolation: {mode}')
        src.descriptor(sampler['input'], 'SCALAR', (5126,))
        src.descriptor(sampler['output'], 'SCALAR' if field == 'weights' else f'VEC{width}', (5126,))
        result[i, field] = _Track(src, sampler, field, width)
    require(result, 'Empty animation')
    return result


@dataclass
class Scene:
    """Decoded stream for numerical probes. Node indices, not names, identify instances."""
    source: Source
    nodes: dict
    defaults: dict
    skins: dict
    parts: dict
    report: dict

    def sample(self, animation=None, seconds=0.):
        """Return node world matrices and {node: (world vertices in metres, triangles)}.

        Time is absolute on this animation's glTF sampler timeline. None
        selects the initial, not necessarily the first keyed, pose.
        """
        if not math.isfinite(seconds):
            raise ValueError("Sample time must be finite")
        channels = {}
        if animation is not None:
            anim = item(self.source.doc.get('animations', []), animation, 'animation')
            channels = tracks(self.source, anim, self.nodes, self.defaults)
        world, positions = pose(self.nodes, self.defaults, self.skins, self.parts, channels, seconds)
        result = {}
        for node, chunks in positions.items():
            offsets = np.cumsum([0] + [len(x) for x in chunks[:-1]])
            faces = [piece[1]+k for piece, k in zip(self.parts[node], offsets)]
            result[node] = np.vstack(chunks), np.vstack(faces)
        return world, result


def read_scene(path, *, policy=None, report=None):
    """Decode GLB for targeted pose/ray measurements without a named rig contract."""
    if policy is None:
        policy = argparse.Namespace(require_uv=False, max_influences=None)
    strict = report is None
    if strict:
        report = dict(errors=[], warnings=[])
    src = Source(Path(path))
    resources(src, report)
    nodes = tree(src.doc)
    skins, parts, defaults = {}, {}, {}
    report.update(scene=src.doc.get('scene', 0), meshes=[], animations=[], skins=[])
    for i, (node, parent, _) in nodes.items():
        if 'mesh' not in node:
            require('skin' not in node, f'Node {i}: skin without mesh')
            continue
        mesh = item(src.doc['meshes'], node['mesh'], 'mesh')
        skin = node.get('skin')
        if skin is not None and skin not in skins:
            skins[skin] = skin_data(src, skin, nodes)
            report['skins'].append(dict(index=skin, name=src.doc['skins'][skin].get('name'),
                                        joints=skins[skin][0]))
        primitives = mesh['primitives']
        require(primitives, f'Node {i}: empty mesh')
        count = len(primitives[0].get('targets', []))
        weights = node.get('weights', mesh.get('weights', [0.] * count))
        require(np.shape(weights) == (count,) and np.isfinite(weights).all(),
                f'Node {i}: invalid initial morph weights')
        defaults[i] = weights
        parts[i] = [primitive(src, prim, count, None if skin is None else skins[skin][0],
                              f'node {i} primitive {k}', report, policy)
                    for k, prim in enumerate(primitives)]
        details = [p[-1] for p in parts[i]]
        report['meshes'].append(dict(node=i, parent=parent, name=node.get('name'), mesh=node['mesh'],
            mesh_name=mesh.get('name'), skin=skin, morph_targets=count, default_weights=weights,
            triangles=sum(p['triangles'] for p in details), primitives=details))
    require(parts, 'No mesh in selected scene')
    if strict and report['errors']:
        raise ValueError('; '.join(report['errors']))
    return Scene(src, nodes, defaults, skins, parts, report)


def inspect(path, policy, report):
    scene = read_scene(path, policy=policy, report=report)
    src, nodes, defaults = scene.source, scene.nodes, scene.defaults
    skins, parts = scene.skins, scene.parts
    world, rest = pose(nodes, defaults, skins, parts, {}, 0.)
    actual = geometry(parts, rest, policy.min_area_m2)
    box = np.asarray(actual['bounds_m'])
    for instance in report['meshes']:
        i = instance['node']
        instance['world_matrix'] = world[i].tolist()
        instance['bounds_m'] = bounds(np.vstack([p['bounds_m'] for p in instance['primitives']]))
        if np.linalg.det(world[i][:3, :3]) < 0.:
            report['warnings'].append(f'Node {i}: reflected transform; check winding and culling')
    primitives = [p for m in report['meshes'] for p in m['primitives']]
    report.update(mesh_instances=len(parts), mesh_definitions=len({m['mesh'] for m in report['meshes']}),
                  skinned_meshes=sum(m['skin'] is not None for m in report['meshes']),
                  vertices=sum(p['vertices'] for p in primitives), triangles=sum(p['triangles'] for p in primitives),
                  max_influences=max(p.get('max_influences', 0) for p in primitives),
                  skin_joints=len({j for joints, _ in skins.values() for j in joints}),
                  morph_targets=sum(map(len, defaults.values())), bounds_m=box.tolist(),
                  height_m=float(box[1,1]-box[0,1]), degenerate=actual['degenerate'])
    if policy.meters_per_unit is not None:
        report['bounds_u'] = (box / policy.meters_per_unit).tolist()
    errors = report['errors']
    if actual['degenerate']:
        errors.append(f"{actual['degenerate']} collapsed or sub-threshold triangles at default pose")
    if policy.max_triangles is not None and report['triangles'] > policy.max_triangles:
        errors.append(f"{report['triangles']} instanced triangles over limit {policy.max_triangles}")
    if policy.require_skin and not skins:
        errors.append('Missing required skin')
    if policy.require_morph and not report['morph_targets']:
        errors.append('Missing required morph targets')
    for i, anim in enumerate(src.doc.get('animations', [])):
        channels = tracks(src, anim, nodes, defaults)
        start = min(float(t.time[0]) for t in channels.values())
        end = max(float(t.time[-1]) for t in channels.values())
        samples = []
        for time in np.linspace(start, end, policy.samples) if end > start else [start]:
            _, points = pose(nodes, defaults, skins, parts, channels, time)
            row = geometry(parts, points, policy.min_area_m2, rest)
            samples.append(dict(time_s=float(time), **row))
        if any(row['degenerate'] for row in samples):
            report['warnings'].append(f'Animation {i}: collapsed or small posed triangles in samples')
        report['animations'].append(dict(index=i, name=anim.get('name'), start_s=start, end_s=end,
            duration_s=end-start, channels=len(channels), paths=dict(Counter(k for _, k in channels)),
            interpolation=dict(Counter(t.mode for t in channels.values())), samples=samples))
    if len(report['animations']) < policy.min_animations:
        errors.append(f'Expected at least {policy.min_animations} animations')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--meters-per-unit', type=float, help='Report additional bounds in author units')
    cli.add_argument('--max-triangles', type=int)
    cli.add_argument('--max-influences', type=int)
    cli.add_argument('--min-area-m2', type=float, default=0.)
    cli.add_argument('--min-animations', type=int, default=0)
    cli.add_argument('--samples', type=int, default=3, help='Uniform samples per animation including endpoints')
    for suffix in ('uv', 'skin', 'morph'):
        cli.add_argument('--require-' + suffix, action='store_true')
    args = cli.parse_args()
    if args.out.suffix.lower() != '.json':
        cli.error('Expected a JSON report path, not a model or asset')
    if args.out.resolve() == args.glb.resolve() or (
            args.out.exists() and args.glb.exists() and args.out.samefile(args.glb)):
        cli.error('The report must not overwrite the input')
    if args.meters_per_unit is not None and not (0. < args.meters_per_unit < math.inf):
        cli.error('Expected a positive finite meters-per-unit')
    if args.samples < 2 or not 0. <= args.min_area_m2 < math.inf or any(
            n is not None and n < 0 for n in (args.max_triangles, args.max_influences, args.min_animations)):
        cli.error('Use nonnegative limits and at least two samples')
    policy = {k: v for k, v in vars(args).items() if k not in ('out', 'glb')}
    report = dict(file=args.glb.name, units='m', axes='right-handed +X right, +Y up, +Z toward viewer',
                  policy=policy, errors=[], warnings=[], unsupported=[])
    code = 0
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            inspect(args.glb, args, report)
        if report['errors']:
            code = 1
    except Unsupported as exc:
        report['unsupported'].append(str(exc))
        code = 2
    except OSError as exc:
        report['errors'].append(str(exc))
        code = 2
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, struct.error, AttributeError) as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        code = 1
    report['ok'] = code == 0
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf8')
    except (ValueError, OSError) as exc:
        cli.error(f'Could not write report: {exc}')
    print(f"{args.glb.name}: {report.get('mesh_instances', 0)} instances, {report.get('triangles', 0)} tris, "
          f"{len(report['warnings'])} warnings, exit {code}")
    for text in report['errors'] + report['unsupported']:
        print(text, file=sys.stderr)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
