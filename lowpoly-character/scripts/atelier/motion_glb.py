"""Read Midolan's exported GLB clips and evaluate the actual posed vertices.

python -B motion_glb.py --out motion.json midolan_v015.glb

v013/v014 keep their four-take contract. v015 also checks the seven clips
against <stem>_cloth.json; use --cloth to name a separate sidecar explicitly.

Motion(path).vertices('Wave', 1.5) returns a dict of (N, 3) arrays in Blender
world sheet units. Times are seconds from the clip's first key. The arrays keep
glTF primitive order and split vertices; establish correspondence to Blender
once in neutral, not by rematching posed vertices. See glTF 2.0 §3.7 and App. C.
"""
import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np

from inspect_glb import GLB, check_weights, local_matrix, nodes


CLIPS = ('Idle', 'Wave', 'Peace', 'Step')
LOCOMOTION = ('Walk', 'Run', 'Turn')
FPS, SECONDS = 30, 4
SCALE = .002
EYES = {'EyeRight': 'Eye.L', 'EyeLeft': 'Eye.R'}
# Triangle counts read from the approved v012 export, not Blender outline hulls.
TRIS = dict(Head=15196, Neck=236, Ears=1036, Horns=1836, Legs=10648,
            HairShell=1652, HairBack=9720, Bangs=2970, HairFront=6876, HairSilk=2016,
            Torso=3414, Collar=1420, Jabot=534, Placket=1248, Skirt=3040, Cuffs=1760,
            Hands=3060, Sleeves=3596, EyeLeft=2400, EyeRight=2400, Lashes=1784)


def _chains():
    yield ('Root', 'Pelvis', 'Spine', 'Chest', 'Neck', 'Head')
    for side in ('L', 'R'):
        def paired(*names):
            return tuple(f'{n}.{side}' for n in names)
        yield ('Chest',) + paired('Clavicle', 'UpperArm', 'Forearm', 'Hand')
        yield ('Pelvis',) + paired('Thigh', 'Shin', 'Foot', 'Toe')
        yield ('Head',) + paired('Eye')
        for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Little'):
            yield paired('Hand', *(f'{digit}.{i:02}' for i in range(1, 4)))


def _delta(g, i):
    """Blender's sparse shape-key accessor, optionally over a dense VEC3."""
    a = g.doc['accessors'][i]
    if a['type'] != 'VEC3' or a['componentType'] != 5126:
        raise ValueError(f'Invalid morph POSITION accessor {i}')
    if 'sparse' not in a and 'bufferView' in a:
        return g.array(i)
    p = np.zeros((a['count'], 3), np.float32)
    if 'bufferView' in a:
        view = a['bufferView']
        stride = g.doc['bufferViews'][view].get('byteStride', 12)
        p[:] = np.ndarray(p.shape, '<f4', g.view(view), a.get('byteOffset', 0), (stride, 4))
    if 'sparse' in a:
        s = a['sparse']
        ids, values = s['indices'], s['values']
        dtype = {5121: 'u1', 5123: '<u2', 5125: '<u4'}[ids['componentType']]
        ix = np.frombuffer(g.view(ids['bufferView']), dtype, s['count'], ids.get('byteOffset', 0))
        if not len(ix) or ix[-1] >= len(p) or np.any(ix[1:] <= ix[:-1]):
            raise ValueError(f'Invalid sparse morph indices {i}')
        p[ix] = np.frombuffer(g.view(values['bufferView']), '<f4', 3*len(ix),
                              values.get('byteOffset', 0)).reshape(-1, 3)
    if not np.isfinite(p).all():
        raise ValueError(f'Non-finite morph deltas {i}')
    return p


class _Track:
    def __init__(self, glb, sampler, path, width):
        self.mode = sampler.get('interpolation', 'LINEAR')
        self.rotation = path == 'rotation'
        times = glb.array(sampler['input'])
        data = glb.array(sampler['output'])
        if self.mode not in ('STEP', 'LINEAR', 'CUBICSPLINE'):
            raise ValueError(f'Unsupported interpolation {self.mode}')
        cubic = self.mode == 'CUBICSPLINE'
        if (times.shape[1] != 1 or times.dtype.kind != 'f' or len(times) < 1+cubic
                or times[0, 0] < 0 or np.any(np.diff(times[:, 0]) <= 0)):
            raise ValueError(f'Invalid {path} key times')
        self.time = times[:, 0]
        if not width or data.dtype.kind != 'f' or data.shape[1] != (1 if path == 'weights' else width):
            raise ValueError(f'Invalid {path} output dimensions')
        self.data = data.astype(float).reshape(len(times), 3 if cubic else 1, width)
        self.values = self.data[:, int(cubic)]
        if self.rotation:
            norms = np.linalg.norm(self.values, axis=1)
            if np.max(np.abs(norms-1.)) > .001:
                raise ValueError('Non-unit rotation key')
            self.values[:] /= norms[:, None]

    def sample(self, seconds):
        # glTF times are floats. Match a key exactly even for STEP at n/30.
        t = np.float32(seconds)
        i = int(self.time.searchsorted(t, side='right'))-1
        if i < 0:
            return self.values[0]
        a = self.values[i]
        if self.mode == 'STEP' or i+1 == len(self.time) or t == self.time[i]:
            return a
        b = self.values[i+1]
        dt = float(self.time[i+1])-float(self.time[i])
        f = (float(t)-float(self.time[i]))/dt
        if self.mode == 'CUBICSPLINE':
            v = a + (b-a)*f*f*(3.-2.*f)
            v += dt*f*(1.-f)*((1.-f)*self.data[i, 2] - f*self.data[i+1, 0])
        elif self.rotation:
            dot = float(a @ b)
            if dot < 0:
                dot, b = -dot, -b
            if dot < .999999:
                angle = math.acos(dot)
                v = (math.sin((1.-f)*angle)*a + math.sin(f*angle)*b)/math.sin(angle)
            else:
                v = a + f*(b-a)
        else:
            return a + f*(b-a)
        if self.rotation:
            length = np.linalg.norm(v)
            if length < 1.e-10:
                raise ValueError('Zero interpolated quaternion')
            return v/length
        return v


def _clip_name(raw):
    # Keep the source identifier in the report. Never join two NLA strips
    # just because their Blender action names share a prefix or suffix.
    matches = [s for s in CLIPS + LOCOMOTION if re.search(rf'(?<![a-z]){s}(?![a-z])', raw, re.I)]
    return matches[0] if len(matches) == 1 else raw


class Motion:
    def __init__(self, path):
        self.glb = GLB(Path(path))
        self.doc = self.glb.doc
        self.tree = list(nodes(self.doc))
        self.ancestors = {i: a for i, _, _, a in self.tree}
        if len(self.ancestors) != len(self.tree):
            raise ValueError('Scene node has multiple parents')
        self.local = np.tile(np.eye(4), (len(self.doc['nodes']), 1, 1))
        self.skins, self.parts, self.triangles = {}, {}, {}
        self.weights, self.influence, self.mesh_info = {}, {}, {}
        for i, node, _, _ in self.tree:
            self.local[i] = local_matrix(node)
            if 'mesh' in node:
                self._mesh(i, node)
        self.clips, self.sources, self.starts, self.tracks = {}, {}, {}, {}
        for seq, animation in enumerate(self.doc.get('animations', ())):
            raw = animation.get('name', f'clip_{seq}')
            name = _clip_name(raw)
            if name in self.clips:
                raise ValueError(f'Ambiguous clip {name}: {self.sources[name]} and {raw}')
            tracks = {}
            for channel in animation['channels']:
                target = channel['target']
                n, field = target['node'], target['path']
                if n not in self.ancestors or (n, field) in tracks:
                    raise ValueError(f'{raw}: absent or duplicate animated target {n}/{field}')
                if field != 'weights' and 'matrix' in self.doc['nodes'][n]:
                    raise ValueError(f'{raw}: animated TRS on matrix node {n}')
                width = {'translation': 3, 'rotation': 4, 'scale': 3,
                         'weights': len(self.weights.get(n, ()))}[field]
                tracks[n, field] = _Track(self.glb, animation['samplers'][channel['sampler']], field, width)
            first = min(float(t.time[0]) for t in tracks.values())
            self.clips[name] = max(float(t.time[-1]) for t in tracks.values())-first
            self.sources[name], self.starts[name], self.tracks[name] = raw, first, tracks

        self.holds = ('I00','I04') if any(
            node.get('name')=='ArmGuide' and node.get('extras',{}).get('atelier_edition')==16
            for _,node,_,_ in self.tree) else ()
        self.takes = tuple(label for label in self.clips if label not in self.holds)

    def _skin(self, key):
        skin = self.doc['skins'][key]
        joints = skin['joints']
        if not joints or len(set(joints)) != len(joints) or not set(joints) <= self.ancestors.keys():
            raise ValueError(f'Invalid joint table for skin {key}')
        root = skin.get('skeleton')
        if root is not None and any(root != j and root not in self.ancestors[j] for j in joints):
            raise ValueError(f'Skin {key} is not rooted at node {root}')
        if 'inverseBindMatrices' in skin:
            array = self.glb.array(skin['inverseBindMatrices'])
            if array.dtype.kind != 'f' or array.shape[1] != 16 or len(array) < len(joints):
                raise ValueError(f'Invalid inverse bind table for skin {key}')
            inverse = array[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
            if not np.allclose(inverse[:, 3], [0., 0., 0., 1.], atol=1.e-7):
                raise ValueError(f'Non-affine inverse binds for skin {key}')
        else:
            inverse = np.tile(np.eye(4), (len(joints), 1, 1))
        self.skins[key] = np.asarray(joints, int), inverse

    def _mesh(self, index, node):
        mesh = self.doc['meshes'][node['mesh']]
        name = node.get('name') or mesh['name']
        if name in self.parts:
            raise ValueError(f'Duplicate mesh node {name}')
        skin = node.get('skin')
        info = dict(node=index, skin=skin, joints=[], weight_error=0., max_influences=0)
        if skin is not None:
            if skin not in self.skins:
                self._skin(skin)
            joints, _ = self.skins[skin]
            info['joints'] = [self.doc['nodes'][j]['name'] for j in joints]
        count = len(mesh['primitives'][0].get('targets', ()))
        default = np.array(node.get('weights', mesh.get('weights', [0.]*count)), float)
        if default.shape != (count,) or not np.isfinite(default).all():
            raise ValueError(f'{name}: invalid initial morph weights')
        self.weights[index] = default
        positions, faces, blends, targets = [], [], [], []
        start = 0
        for prim in mesh['primitives']:
            if prim.get('mode', 4) != 4 or len(prim.get('targets', ())) != count:
                raise ValueError(f'{name}: expected triangles and consistent morph targets')
            attrs = {k: self.glb.array(v) for k, v in prim['attributes'].items()
                     if k == 'POSITION' or k.startswith(('JOINTS_', 'WEIGHTS_'))}
            p = attrs['POSITION']
            ix = self.glb.array(prim['indices']).ravel() if 'indices' in prim else np.arange(len(p))
            if (not len(ix) or len(ix)%3 or ix.dtype.kind not in 'ui' or ix.min() < 0 or ix.max() >= len(p)
                    or p.shape[1] != 3 or any(len(arr) != len(p) for arr in attrs.values())):
                raise ValueError(f'{name}: invalid triangle or vertex data')
            positions.append(p)
            faces.append(ix.astype(np.int64).reshape(-1, 3)+start)
            if count:
                targets.append(np.stack([_delta(self.glb, t['POSITION']) if 'POSITION' in t else np.zeros_like(p)
                                         for t in prim['targets']]))
                if targets[-1].shape != (count, len(p), 3):
                    raise ValueError(f'{name}: morph target vertex count mismatch')
            if skin is not None:
                check_weights(info, attrs, name)
                ids, w = attrs['JOINTS_0'], attrs['WEIGHTS_0']
                if ids.dtype.kind != 'u' or ids.dtype.itemsize > 2 or w.dtype.kind != 'f' or len(attrs) != 3:
                    raise ValueError(f'{name}: expected four unsigned joint indices and normalized weights')
                v, col = np.nonzero(w)
                used = ids[v, col]
                for joint in np.unique(used):
                    hit = used == joint
                    vertices = v[hit]
                    if len(np.unique(vertices)) != len(vertices):
                        raise ValueError(f'{name}: duplicate nonzero influence')
                    blends.append((joint, vertices+start, w[vertices, col[hit], None].astype(float)))
                    tally = self.influence.setdefault(info['joints'][joint], {})
                    tally[name] = tally.get(name, 0) + len(vertices)
            elif len(attrs) != 1:
                raise ValueError(f'{name}: weights with no skin')
            start += len(p)
        self.triangles[name] = np.concatenate(faces)
        self.parts[name] = (index, skin, np.concatenate(positions).astype(float), blends,
                            np.concatenate(targets, axis=1) if count else None)
        self.mesh_info[name] = dict(info, vertices=start, triangles=len(self.triangles[name]),
                                    morph_targets=count)

    def _pose(self, clip, seconds):
        weights = self.weights.copy()
        changes = {}
        if clip is not None:
            stamp = self.starts[clip]+seconds
            for (index, field), track in self.tracks[clip].items():
                value = track.sample(stamp)
                if field == 'weights':
                    weights[index] = value
                else:
                    changes.setdefault(index, {})[field] = value
        world = self.local.copy()
        for index, node, _, parents in self.tree:
            if index in changes:
                world[index] = local_matrix({**node, **changes[index]})
            if parents:
                world[index] = world[parents[-1]] @ world[index]
        return world, weights

    def sample(self, clip=None, seconds=0., parts=None):
        """Return glTF world matrices (metres) and posed meshes (Blender grids)."""
        if not math.isfinite(seconds):
            raise ValueError('Expected a finite time in seconds')
        world, weights = self._pose(clip, seconds)
        matrices = {k: world[joints] @ inverse for k, (joints, inverse) in self.skins.items()}
        result = {}
        for name in (self.parts if parts is None else parts):
            index, skin, p, blends, targets = self.parts[name]
            if targets is not None:
                p = p + np.einsum('k,kij->ij', weights[index], targets)
            if skin is None:
                xyz = p @ world[index, :3, :3].T + world[index, :3, 3]
            else:
                # The palette already includes the hierarchy. Applying the mesh
                # node again here would double every translation of a skinned limb.
                xyz = np.zeros_like(p)
                for joint, rows, w in blends:
                    transform = matrices[skin][joint]
                    xyz[rows] += w*(p[rows] @ transform[:3, :3].T + transform[:3, 3])
            if not np.isfinite(xyz).all():
                raise ValueError(f'{name}: nonfinite coordinates in {clip} at {seconds:g} s')
            result[name] = xyz[:, [0, 2, 1]] * [1/SCALE, -1/SCALE, 1/SCALE]
        return world, result

    def vertices(self, clip=None, seconds=0.):
        """Evaluate a clip at elapsed seconds, or the file default pose without a clip."""
        return self.sample(clip, seconds)[1]

    def frames(self, clip, *, matrices=False):
        """Yield frame, vertices and optionally world matrices at 30 Hz; include the closing key."""
        duration = self.clips[clip]
        for i in range(round(duration*FPS)+1):
            world, points = self.sample(clip, i/FPS)
            yield (i, points, world) if matrices else (i, points)


def _skeleton(m, rest, errors):
    # The Head and Neck meshes may have the same names as their bones.
    named = {}
    for i, node, _, _ in m.tree:
        if 'mesh' not in node and 'name' in node:
            named.setdefault(node['name'], []).append(i)
    required = set()
    for chain in _chains():
        required.update(chain)
        for parent, child in zip(chain, chain[1:]):
            if child in named and parent in named and named[parent][0] not in m.ancestors[named[child][0]]:
                errors.append(f'Broken chain: {parent} -> {child}')
    missing = sorted(k for k in required if len(named.get(k, ())) != 1)
    if missing:
        errors.append('Missing or ambiguous bones: '+', '.join(missing))
    fingers = sorted(b for b in required if b.count('.') == 2)
    unbound = [b for b in fingers if not m.influence.get(b, {}).get('Hands')]
    if unbound:
        errors.append('Digits with no glove influence: '+', '.join(unbound))
    # A moving hand under the root alone is not an articulated arm. Check
    # positive weights on the expected cloth and on the correct body side.
    for side in 'LR':
        for name, joints in (('Hands', ('Hand',)), ('Cuffs', ('Forearm',)),
                             ('Sleeves', ('UpperArm', 'Forearm')),
                             ('Legs', ('Thigh', 'Shin', 'Foot', 'Toe'))):
            for joint in joints:
                label = joint+'.'+side
                if not m.influence.get(label, {}).get(name):
                    errors.append(f'{name}: no influence from {label}')
    world = {i: matrix for i, _, matrix, _ in m.tree}
    bind = {k: np.stack([world[j] for j in joints]) @ inv for k, (joints, inv) in m.skins.items()}
    for name, info in m.mesh_info.items():
        if name in EYES:
            parent = EYES[name]
            if (info['skin'] is not None or parent not in named or
                    named[parent][0] not in m.ancestors[info['node']]):
                errors.append(f'{name} must be rigidly attached to {parent}')
            if rest[name][:, 0].mean() * (1 if parent.endswith('.L') else -1) <= 0:
                errors.append(f'{name}: wrong rest side')
        elif info['skin'] is None:
            errors.append(f'{name}: missing skin')
        else:
            # This release is saved at bind. A non-neutral default is legal
            # glTF generally, but would invalidate the reference correspondence.
            diff = bind[info['skin']]-world[info['node']]
            info['bind_matrix_error'] = float(np.abs(diff).max())
            if info['bind_matrix_error'] > 2.e-6:
                errors.append(f'{name}: default pose differs from inverse binds')
            if name in ('Hands', 'Sleeves', 'Cuffs', 'Legs'):
                for joint, rows, _ in m.parts[name][3]:
                    label = info['joints'][joint]
                    if label.endswith(('.L', '.R')):
                        sign = 1 if label.endswith('.L') else -1
                        if np.any(rest[name][rows, 0]*sign <= 0):
                            errors.append(f'{name}: {label} crosses the rest midline')
    joint_ids = {int(j) for ids, _ in m.skins.values() for j in ids}
    if 'Root' in named:
        root = named['Root'][0]
        if any(j != root and root not in m.ancestors[j] for j in joint_ids):
            errors.append('Skin joints outside Root hierarchy')
    return dict(required=len(required), finger_bones=len(fingers)-len(unbound),
                skin_joints=len(joint_ids), weighted_vertices=m.influence,
                skins={k: [m.doc['nodes'][i]['name'] for i in ids] for k, (ids, _) in m.skins.items()})


def _max_distance(a, b):
    d = a-b
    return float(np.sqrt(np.einsum('ij,ij->i', d, d).max()))


def _clip_report(m, clip, neutral, errors, reader=None):
    tracks, duration = m.tracks[clip], m.clips[clip]
    result = dict(source=m.sources[clip], start_s=m.starts[clip], duration_s=duration,
                  channels=len(tracks), key_counts=sorted({len(t.time) for t in tracks.values()}),
                  interpolation=sorted({t.mode for t in tracks.values()}))
    if abs(duration-SECONDS) > 1.e-5 or m.starts[clip] > 1.e-5:
        errors.append(f'{clip}: expected 0–{SECONDS} s, got {m.starts[clip]:g} + {duration:g} s')
        return result
    turns, translation, morph = {}, {}, {}
    for (index, field), track in tracks.items():
        label = m.doc['nodes'][index].get('name', str(index))
        if field == 'rotation':
            dot = np.abs(track.values @ track.values[0])
            degrees = float(np.degrees(2*np.arccos(min(1., float(dot.min())))))
            if degrees > 1.e-3:
                turns[label] = round(degrees, 6)
        if field == 'weights':
            morph[label] = np.ptp(track.values, axis=0).tolist()
        if field == 'translation':
            distance = _max_distance(track.values, track.values[0]) / SCALE
            if distance > 1.e-3:
                translation[label] = round(distance, 6)
    travel = dict.fromkeys(m.parts, 0.)
    for i, frame, world in m.frames(clip, matrices=True):
        if reader is not None:
            reader.record(clip, i, world, frame['Legs'])
        if not i:
            first = frame
            continue
        for part, p in frame.items():
            travel[part] = max(travel[part], _max_distance(first[part], p))
    closure = max(_max_distance(first[k], frame[k]) for k in first)
    common = max(_max_distance(first[k], neutral[k]) for k in first)
    if closure > .005 or common > .005:
        errors.append(f'{clip}: closing / common pose error {closure:g} / {common:g} units')
    witness = {'Wave': 'Hands', 'Peace': 'Hands', 'Step': 'Legs'}.get(clip)
    if (travel[witness] if witness else max(travel.values())) < .001:
        errors.append(f'{clip}: no vertex motion on {witness or "the model"}')
    if clip == 'Peace' and not any(b.startswith(('Thumb.', 'Index.', 'Middle.', 'Ring.', 'Little.'))
                                   for b in turns):
        errors.append('Peace: no local finger rotations')
    if clip == 'Wave' and not any(b.startswith(('UpperArm.', 'Forearm.', 'Hand.')) for b in turns):
        errors.append('Wave: no local arm rotations')
    if clip == 'Step' and not any(b.startswith(('Thigh.', 'Shin.', 'Foot.')) for b in turns):
        errors.append('Step: no local leg rotations')
    if reader is not None:
        reader.finish(clip, turns, translation, errors)
    return dict(result, sampled_frames=i+1, loop_error=closure, common_start_error=common,
                peak_vertex_travel=travel, local_key_excursion_deg=turns,
                local_key_translation=translation, morph_key_range=morph)


def _sidecar(path):
    return path.with_name(path.stem + '_cloth.json')


def inspect(path, cloth=None):
    """Verify the actual release, without importing Blender or its motion solver."""
    path = Path(path)
    m = Motion(path)
    errors = []
    counts = {n: len(f) for n, f in m.triangles.items()}
    if counts != TRIS:
        errors.append('Unexpected mesh or triangle counts: '+', '.join(
            f'{k}={counts.get(k)}' for k in sorted(TRIS.keys() | counts.keys()) if counts.get(k) != TRIS.get(k)))
    rest = m.vertices()
    if not rest:
        raise ValueError('No geometry in default scene')
    skeleton = _skeleton(m, rest, errors)
    kinetic = any(n.get('extras', {}).get('kinetic_version') == 15 for _, n, _, _ in m.tree
                  if n.get('name') == 'ArmGuide')
    extended = kinetic or path.stem.endswith('_v015') or any(c in m.clips for c in LOCOMOTION)
    expected = CLIPS + LOCOMOTION if extended else CLIPS
    if extended and (not kinetic or skeleton['skin_joints'] != 175):
        errors.append('v015: expected ArmGuide.kinetic_version=15 and 175 skin joints')
    reader = None
    expected+=m.holds
    if m.clips.keys() != set(expected) or (extended and set(m.sources.values()) != set(expected)):
        errors.append(f'Expected {expected}, found {tuple(m.sources.values())}')
    elif extended or cloth is not None:
        from locomotion_read15 import Readback
        reader = Readback(m, rest, Path(cloth) if cloth else _sidecar(path), LOCOMOTION if extended else ())
    neutral = m.vertices('Idle', 0.) if 'Idle' in m.clips else rest
    clips = {key: _clip_report(m, key, neutral, errors, reader) for key in m.takes}
    meshes = {name: {k: v for k, v in info.items() if k != 'joints'} for name, info in m.mesh_info.items()}
    report = dict(file=path.name, mesh_instances=len(counts), triangles=sum(counts.values()),
                  skinned_meshes=sum(d['skin'] is not None for d in meshes.values()), meshes=meshes,
                  skeleton=skeleton, fps=FPS, units='Blender world XYZ, 2 mm per sheet unit',
                  neutral_to_default=max(_max_distance(v, rest[k]) for k, v in neutral.items()),
                  clips=clips, errors=errors)
    if reader is not None:
        report['kinetics'] = reader.report
    tagged = any(n.get('name')=='ArmGuide' and n.get('extras',{}).get('atelier_edition')==16
                 for _,n,_,_ in m.tree)
    if tagged or path.stem.endswith('_v016'):
        from ink_check16 import read_ink
        if not tagged:
            errors.append('v016: expected ArmGuide.atelier_edition=16')
        report['holds']={}
        for label in m.holds:
            if label not in m.clips:
                continue
            duration=m.clips[label]
            _,weights=m._pose(label,0.)
            crest=float(weights[m.parts['Lashes'][0]][0]) if m.weights else None
            fixed=m.vertices(label)
            delta=max(_max_distance(p,fixed[k]) for t in (.5*duration,duration)
                      for k,p in m.vertices(label,t).items())
            if (abs(duration-1./FPS)>1.e-5 or delta>.001 or
                    crest!=float(label=='I00') or m.starts[label]>1.e-5):
                errors.append(f'{label}: invalid held pose or eyelid weight')
            report['holds'][label]=dict(duration_s=duration,crest=crest,max_drift_grids=delta)
        report['ink'], issues = read_ink(m)
        errors.extend(issues)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    parser.add_argument('--cloth', type=Path, help='Explicit cloth sidecar (optional on v014)')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.glb, args.cloth)
    except (ValueError, IndexError, KeyError, OSError, struct.error) as exc:
        parser.error(f'{args.glb}: {exc}')
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        if args.out.suffix.lower() != '.json' or args.out.resolve() in {
                args.glb.resolve(), _sidecar(args.glb).resolve(), (args.cloth or _sidecar(args.glb)).resolve()}:
            parser.error('Expected a separate JSON report path')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded+'\n', encoding='utf8')
        held=f", {len(report['holds'])} holds" if 'holds' in report else ''
        print(f"{report['mesh_instances']} meshes, {report['triangles']} tris, "
              f"{len(report['clips'])} clips{held}, {len(report['errors'])} errors: {args.out}")
        for issue in report['errors']:
            print(issue)
    else:
        print(encoded)
    raise SystemExit(int(bool(report['errors'])))
