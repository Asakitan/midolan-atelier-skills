"""Independent, read-only measurements on the exported skin and fabric tracks.

Called from motion_glb.inspect. No Blender, source animation, IK, analytic foot
proxy or cloth solver: contact identities are vertices of the delivered Legs.
"""
import json

import numpy as np


SIDES = ('L', 'R')
SECTORS = ('Front', 'Front.L', 'Side.L', 'Back.L', 'Back', 'Back.R', 'Side.R', 'Front.R')
SKIRT = [f'Skirt{tier}.{sector}' for tier in ('Upper', 'Mid', 'Hem') for sector in SECTORS]
CUFFS = [f'Cuff{tier}.{j:02}.{side}' for side in SIDES for tier in ('Mid', 'Edge') for j in range(8)]
HAIR = ['HairNape', 'HairUpper', 'HairMiddle', 'HairTail', 'HairSweep.L', 'HairTip.L',
        'HairSweep.R', 'HairTip.R', 'HairTemple.L', 'HairTemple.R']
PARENTS = [-1]*56 + [-1, 56, 57, 58, 57, 60, 57, 62, -1, -1]
N, FPS, MM = 121, 30, 2.
CONTACT_MM, CARRIER_MM = .10, .02


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _spans(mask):
    """Inclusive intervals in zero-based clip samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return (edges - [0, 1]).tolist()


def _array(data, field, clip, shape):
    a = np.asarray(data[field][clip])
    if (a.shape != shape or a.dtype.kind not in ('b' if field == 'plant' else 'fiu')
            or not np.isfinite(a).all()):
        raise ValueError(f'{clip}/{field}: expected finite {shape} samples of the correct type')
    return a


def _step(a, b, start, end, sample):
    """Integrate tangent displacement of the *material* at the support.

    Comparing two lowest points directly confuses a change of contact with
    skating. Follow each common sole vertex between samples. Where the pivot
    rolls onto another vertex, subdivide just that interval on the actual GLB
    curve, to at most 1/32 frame. Travel is already included in a, b and sample.
    """
    gap = np.maximum(a[:, 2] - a[:, 2].min(), b[:, 2] - b[:, 2].min())
    shared = np.flatnonzero(gap <= .001)  # mm: allow ties on a flat contact patch
    if len(shared):
        delta = b[shared, :2] - a[shared, :2]
        return delta[_norm(delta).argmax()], 0
    if end - start <= 1/32:
        i = gap.argmin()
        return b[i, :2] - a[i, :2], 1
    mid = .5 * (start + end)
    p = sample(mid)
    before, n = _step(a, p, start, mid, sample)
    after, k = _step(p, b, mid, end, sample)
    return before + after, n + k


def _support(motion, clip, ids, points, travel, planted, side, errors):
    """Travel in mm, positive forward. Apply -Y once, never reapply heading."""
    def sample(f):
        _, meshes = motion.sample(clip, f / FPS, parts=('Legs',))
        p = MM * meshes['Legs'][ids]
        p[:, 1] -= np.interp(f, np.arange(N), travel)
        return p

    points[:, :, 1] -= travel[:, None]
    floor = points[:, :, 2].min(axis=1)
    contact = float(np.max(np.abs(floor[planted]), initial=0.))
    if not planted[[0, -1]].all() or floor.min() < -CONTACT_MM or contact > CONTACT_MM:
        errors.append(f'{clip}.{side}: support {contact:g} mm, floor {floor.min():g} mm')
    swings = _spans(~planted)
    stances = []
    peak = drift = 0.
    for start, end in _spans(planted):
        shift = np.zeros(2)
        worst = excursion = switches = 0
        at = start
        for f in range(start, end):
            dx, rolls = _step(points[f], points[f+1], f, f+1, sample)
            if _norm(dx) > worst:
                worst, at = float(_norm(dx)), f
            switches += rolls
            shift += dx
            excursion = max(excursion, float(_norm(shift)))
        peak, drift = max(peak, worst), max(drift, excursion)
        stances.append(dict(frames=[start, end], roll_subintervals=switches, max_slip_mm=worst,
                            travel_mm=float(travel[end] - travel[start]), worst_from_frame=at,
                            peak_drift_mm=excursion))
    if peak > CONTACT_MM or drift > CONTACT_MM:
        errors.append(f'{clip}.{side}: planted slip {peak:g}, cumulative drift {drift:g} mm')
    return dict(stance=stances, swing=swings, planted_error_mm=contact, floor_min_mm=float(floor.min()),
                clearance_peak_mm=float(floor.max()), max_slip_mm=peak, peak_drift_mm=drift), floor


class Readback:
    """Collect the world matrices and skin vertices during the existing 30 Hz pass."""

    def __init__(self, motion, bind, path, locomotion):
        self.motion, self.locomotion = motion, locomotion
        self.data = data = json.loads(path.read_text(encoding='utf8'))
        self.bones = SKIRT + CUFFS + (HAIR if locomotion else [])
        if data['fps'] != FPS or data['bones'] != self.bones:
            raise ValueError(f'{path}: expected {FPS} Hz and {len(self.bones)} ordered carriers')
        fields = ['guide', 'moves']
        if locomotion:
            if data['parents'] != PARENTS:
                raise ValueError(f'{path}: inconsistent carrier parent map')
            fields += ['travel', 'heading', 'plant']
        if any(set(data[k]) != motion.clips.keys() for k in fields):
            raise ValueError(f'{path}: missing or extra sidecar takes')

        nodes = motion.doc['nodes']
        joints = {int(i) for ids, _ in motion.skins.values() for i in ids}
        lookup = {nodes[i]['name']: i for i in joints}
        self.root = lookup['Root']
        self.ids = [lookup[b] for b in self.bones]
        self.length = np.array([nodes[i]['extras']['stage_length_m'] for i in self.ids], float)
        if not np.isfinite(self.length).all() or self.length.min() <= 0:
            raise ValueError('Expected positive stage_length_m per carrier')
        self.length[24:56] = 0.  # cuffs use bone heads; hem and hair use tails
        for i, (name, node) in enumerate(zip(self.bones, self.ids)):
            parent = motion.ancestors[node][-1]
            carrier = self.ids.index(parent) if parent in self.ids else -1
            prefix = 'Skirt' if i < 24 else 'Cuffs' if i < 56 else 'Hair'
            if carrier != PARENTS[i] or not any(k.startswith(prefix) for k in motion.influence.get(name, {})):
                raise ValueError(f'{name}: wrong hierarchy or no {prefix} influence')
        if locomotion:
            cut = nodes[motion.mesh_info['Legs']['node']]['extras']['stocking_cut_m'] * 1000 / MM
            x, _, z = bind['Legs'].T
            self.feet = [np.flatnonzero((sign*x > 0.) & (z < cut + .005)) for sign in (1, -1)]
            if not all(map(len, self.feet)):
                raise ValueError('Missing left/right bind-space foot vertices')
            # A fixed fore/hind partition survives the full turn and crossover.
            self.fore = []
            for ids in self.feet:
                y = bind['Legs'][ids, 1]
                self.fore.append(y < .5*(y.min()+y.max()))
            self.landmarks = [lookup[k] for k in ('Pelvis', 'Chest', 'Hand.L', 'Hand.R',
                                                  'Foot.L', 'Foot.R', 'Index.03.L', 'Index.03.R')]
            self.traces = {}
        self.xyz = np.empty((N, len(self.ids), 3))
        self.heading = np.empty(N)
        self.report = dict(sidecar=path.name, carriers=len(self.ids), clips={},
                           limits_mm=dict(carrier=CARRIER_MM, support=CONTACT_MM, drift=CONTACT_MM),
                           units='mm, degrees; zero-based inclusive ranges; -Y forward, +Z up',
                           sampling='30 Hz GLB skin. Contact switches subdivided to 1/32 frame.')

    def record(self, clip, f, world, legs):
        # A Blender bone points down its own local +Y. glTF Y-up conversion
        # applies to the hierarchy, not again to a local bone-length vector.
        w = world[self.ids]
        pts = w[:, :3, 3] + w[:, :3, 1] * self.length[:, None]
        self.xyz[f] = pts[:, [0, 2, 1]] * (1000., -1000., 1000.)
        if self.locomotion:
            axis = world[self.root, :3, 0]
            self.heading[f] = np.arctan2(-axis[2], axis[0])
            if f == 0:
                self.soles = [np.empty((N, len(ids), 3)) for ids in self.feet]
                self.traces[clip] = np.empty((N, len(self.landmarks), 3, 4))
            self.traces[clip][f] = world[self.landmarks, :3]
            for points, ids in zip(self.soles, self.feet):
                points[f] = MM * legs[ids]

    def finish(self, clip, turns, translation, errors):
        data = self.data
        shape = self.xyz.shape
        guide = MM * _array(data, 'guide', clip, shape)
        moves = MM * _array(data, 'moves', clip, shape)
        error = _norm(self.xyz - guide - moves)
        f, j = np.unravel_index(error.argmax(), error.shape)
        peak = float(error[f, j])
        if peak > CARRIER_MM:
            errors.append(f'{clip}/{self.bones[j]} frame {f}: guide + moves mismatch {peak:g} mm')
        local = moves.copy()
        for i, parent in enumerate(PARENTS[:len(self.ids)]):
            if parent >= 0:
                local[:, i] -= moves[:, parent]
        response = _norm(local - local[0]).max(axis=0)
        active = [name for name, level in zip(self.bones, response)
                  if level > .01 and (name in turns or name in translation)]
        row = self.report['clips'][clip] = dict(carrier_error_mm=peak, worst_bone=self.bones[j],
                worst_frame=int(f), moving_cloth=sum(not k.startswith('Hair') for k in active),
                moving_hair=sum(k.startswith('Hair') for k in active),
                relative_response_mm=dict(zip(self.bones, response.round(6).tolist())))
        if not self.locomotion:
            return
        for prior, trace in self.traces.items():
            if prior != clip and np.max(np.abs(trace-self.traces[clip])) < 1.e-6:
                errors.append(f'{clip}: same body motion as {prior}')
        if clip in self.locomotion and len(active) != len(self.ids):
            errors.append(f'{clip}: inactive carriers: {sorted(set(self.bones)-set(active))}')
        ticks = {k:np.arange(k*(N-1)+1)/(FPS*k) for k in (1,8)}
        dense = set()
        if clip in self.locomotion:
            dense = {(part+'.'+s,'rotation') for part in ('Thigh','Shin','Foot','Toe') for s in ('L','R')}
            dense |= {('Pelvis','translation'), ('Pelvis','rotation')}
            if clip=='Turn':
                dense.add(('Root','rotation'))
        for (i,field), track in self.motion.tracks[clip].items():
            name = self.motion.doc['nodes'][i]['name']
            expected = ticks[8 if (name,field) in dense else 1]
            if (track.mode!='LINEAR' or len(track.time)!=len(expected)
                    or np.max(np.abs(track.time-expected))>1.e-6):
                errors.append(f'{clip}/{name} {field}: expected {len(expected)} linear samples')
            dense.discard((name,field))
        if dense:
            errors.append(f'{clip}: missing driven support channels {sorted(dense)}')
        travel = MM * _array(data, 'travel', clip, (N,))
        heading = _array(data, 'heading', clip, (N,))
        plant = _array(data, 'plant', clip, (N, 2))
        actual = np.degrees(np.unwrap(self.heading))
        turn = float(actual[-1] - actual[0])
        angle_error = float(np.max(np.abs(actual - heading)))
        if (angle_error > .01 or abs(turn - (360. if clip == 'Turn' else 0.)) > .01
                or np.diff(actual).min() < -.01):
            errors.append(f'{clip}: Root turn {turn:g}°, heading error {angle_error:g}°')
        advance = clip in ('Walk', 'Run')
        if (abs(travel[0]) > .001 or np.diff(travel).min() < -.001
                or (travel[-1] > .001) != advance):
            errors.append(f'{clip}: bad forward travel {travel[0]:g} → {travel[-1]:g} mm')
        feet = {}
        floor = np.empty((N, 2))
        events = []
        for i, side in enumerate(SIDES):
            foot, floor[:, i] = _support(self.motion, clip, self.feet[i], self.soles[i],
                                         travel, plant[:, i], side, errors)
            feet[side] = foot
            if clip in self.locomotion:
                # The heel or ball can leave the floor during support. Inspect
                # both regions separately rather than requiring a flat foot.
                z = self.soles[i][:, :, 2]
                fore, rear = z[:, self.fore[i]].min(axis=1), z[:, ~self.fore[i]].min(axis=1)
                foot['heel_only_frames'] = int(np.sum(plant[:, i] & (fore > CONTACT_MM)))
                foot['forefoot_only_frames'] = int(np.sum(plant[:, i] & (rear > CONTACT_MM)))
                if advance and (not foot['forefoot_only_frames'] or not foot['heel_only_frames']
                                or sum(s['travel_mm'] > CONTACT_MM for s in foot['stance']) < 2):
                    errors.append(f'{clip}.{side}: missing advancing heel/forefoot support')
                swings = foot['swing']
                events.extend((a, side) for a, _ in swings)
                if (len(swings) < 2 or any(floor[a:b+1, i].max() < 1. for a, b in swings)
                        or not all(k+'.'+side in turns for k in ('Thigh', 'Shin', 'Foot'))):
                    errors.append(f'{clip}.{side}: expected repeated clearance and articulated leg motion')
        steps = ''.join(s for _, s in sorted(events))
        flying = ~plant.any(axis=1)
        air = (floor > CONTACT_MM).all(axis=1)
        if 'LL' in steps or 'RR' in steps:
            errors.append(f'{clip}: non-alternating steps {steps}')
        if clip == 'Run':
            if len(_spans(air & flying)) < 2:
                errors.append('Run: missing repeated flight with both soles clear of ground')
        elif flying.any() or air.any():
            errors.append(f'{clip}: no supporting foot')
        row.update(root_turn_deg=turn, heading_error_deg=angle_error, forward_mm=float(travel[-1]),
                   step_order=steps, flight_frames=_spans(air & flying), feet=feet,
                   ground_mm_LR=floor.round(5).tolist())
