"""Read the two stocking envelopes and the *animated* v016b lower chain.

python sole_motion.py INPUT.glb --out NEW.json
An adjacent INPUT_cloth.json supplies authored support flags and travel,
not geometry. Without that file the GLB still gives heights and local motion
but does not specify the travel of a character walking on a moving stage.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PAIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PAIR/'anime-character-drawing/scripts'),
                str(PAIR/'lowpoly-character/scripts')]
from charbuild.delivery import pose, read_scene, tracks
from charbuild.motion import foot_report, ramp_travel, transfer_times

UNIT = .002  # glTF metres per design unit, v016b only
FPS, SUB = 30, 8
TOL, BAND = .05, .0005  # 0.1 mm floor/drift guard, 0.001 mm contact ties
# Old gait15.py drawing schedule, in U/tick and 30 Hz ticks. Test the
# known velocity law against integer keys before attributing subframe error.
RAMPS = {'Walk': (17., (5.,29.,88.,114.)), 'Run': (34., (7.,27.,86.,111.))}
LINKS = ('Hip', 'Thigh', 'Shin', 'Foot', 'Toe')
ROLES = dict(Idle='standing', Wave='standing', Peace='standing',
             Step='single raised step', Walk='travelling walk', Run='run with flight',
             Turn='stepping turn', I00='held pose', I04='held pose')


def _ranges(mask, rate=1):
    """Inclusive zero-based intervals on the 30 Hz presentation clock."""
    e = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    out = e-[0,1]
    return (out if rate==1 else out/rate).tolist()


def _extreme(x, *, low=False):
    x = np.asarray(x)
    i = int(np.argmin(x) if low else np.argmax(x))
    return dict(value=float(x[i]), frame=i/SUB)


def _rotation(m):
    # Ignore minute export scale errors; the measured skin still uses full TRS.
    u,_,v = np.linalg.svd(m[..., :3, :3])
    return u@v


def _angle(r):
    return np.degrees(np.arccos(np.clip((np.trace(r,axis1=-2,axis2=-1)-1)/2,-1.,1.)))


def _slip(p, ids, planted, rate):
    seconds = np.arange(len(p))/(FPS*rate)
    r = foot_report(seconds,p,planted,tolerance=TOL,contact_band=BAND)
    w = r['worst_drift']
    tie = None
    if w is not None:
        # Recover both ends of the winning material lock, not merely its norm.
        i,j = int(round(w['time_s']*FPS*rate)),w['vertex']
        y = p[:i+1,:,1]
        low = y.min(axis=1)
        valid = planted[:i+1] & (abs(low)<=TOL) & (y[:,j]<=low+BAND)
        start = 1+int(np.flatnonzero(~valid).max(initial=-1))
        tie = dict(from_frame=start/rate, frame=i/rate, legs_vertex=int(ids[j]),
                   delta_XZ_U=(p[i,j,[0,2]]-p[start,j,[0,2]]).tolist())
    return dict(status=r['status'], drift_U=r['drift'], patch_drift_U=r['patch_drift'],
                max_increment_U=r['max_step'], max_speed_U_s=r['max_speed'],
                support_lift_U=r['support_lift'], penetration_U=r['penetration'],
                worst_drift=tie,
                unshared_intervals_F=[[round(t*FPS*rate)/rate for t in ab] for ab in r['missing_s']],
                isolated_F=[round(t*FPS*rate)/rate for t in r['isolated_s']])


def _schedule(path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf8'))
    if (data['schema']!='midolan.fabric/2' or data['fps']!=FPS or
            data['units']!='standing 2 mm grid; X right Y back Z up; yaw applied, travel separate'):
        raise ValueError('Expected the matching v016b motion sidecar with separate travel')
    return data


class LowerChain:
    """Keep the original skin palette entries and their full ancestor paths."""

    def __init__(self, path):
        self.scene = s = read_scene(path)
        self.plan = _schedule(path.with_name(path.stem+'_cloth.json'))
        self.lookup = {n['name']:i for i,(n,_,_) in s.nodes.items()}
        self.key = k = self.lookup['Legs']
        leg = s.nodes[k][0]
        slot = leg['skin']
        joints, inv = s.skins[slot]
        if len(joints)!=175 or len(s.parts[k])!=1 or len(s.defaults[k]):
            raise ValueError('Expected the 175-joint v016b stocking mesh')
        xyz,tri,(ix,w),morphs,info = s.parts[k][0]
        if len(xyz)!=5714 or len(tri)!=10648:
            raise ValueError('Use the original v016b Legs topology')
        self.bind, rest = s.sample()
        self.points = rest[k][0]/UNIT
        self.cut = leg['extras']['stocking_cut_m']/UNIT
        self.feet = {}
        self.weights = {}
        active = np.unique(ix[w>0])
        needed = {k,*[joints[j] for j in active]}
        for i in tuple(needed):
            parent = s.nodes[i][1]
            while parent is not None:
                needed.add(parent)
                parent = s.nodes[parent][1]
        # Prune unrelated animation tracks, not influences. The same delivery
        # pose evaluator still computes every world-space Legs vertex.
        self.nodes = {i:q for i,q in s.nodes.items() if i in needed}
        remap = np.zeros(len(joints),int)
        remap[active] = np.arange(len(active))
        self.skins = {slot:([joints[j] for j in active],inv[active])}
        self.parts = {k:[(xyz,tri,(remap[ix],w),morphs,info)]}
        for side,sign in [('L',1),('R',-1)]:
            same = sign*self.points[:,0]>0
            ids = np.flatnonzero(same & (self.points[:,1]<self.cut+.005))
            z = self.points[ids,2]
            self.feet[side] = (ids,z>(z.min()+z.max())/2,int(ids[z.argmax()]))
            parent = self.lookup['Pelvis']
            for role in LINKS:
                name = role+'.'+side
                i = self.lookup[name]
                if self.nodes[i][1]!=parent:
                    raise ValueError('Unexpected joint chain: '+name)
                influence = np.where(ix==joints.index(i),w,0.).sum(axis=1)
                use = influence>0.
                if np.any(use & ~same):
                    raise ValueError('Unexpected cross-leg weights: '+name)
                self.weights[name] = dict(
                    node=i, parent=s.nodes[parent][0]['name'], joint_index=joints.index(i),
                    head_U=(self.bind[i][:3,3]/UNIT).tolist(),
                    direct_vertices=int(use.sum()), envelope_vertices=int(use[ids].sum()),
                    exclusive_vertices=int((use & ((w>0.).sum(axis=1)==1)).sum()),
                    weight_range=([float(influence[use].min()),float(influence.max())] if use.any() else None),
                    z_range_U=([float(self.points[use,2].min()),float(self.points[use,2].max())]
                               if use.any() else None))
                if role=='Foot':
                    instep = influence
                if role=='Toe':
                    shared = (instep>0)&use
                    self.weights[name].update(
                        shared_with_foot=int(shared.sum()),
                        shared_z_limits_U=[float(self.points[shared,2].min()),float(self.points[shared,2].max())],
                        tip_weight=float(influence[self.feet[side][2]]))
                parent = i

    def channels(self, animation):
        s = self.scene
        return {k:t for k,t in tracks(s.source,animation,s.nodes,s.defaults).items()
                if k[0] in self.nodes}

    def samples(self, animation):
        chan = self.channels(animation)
        key_times = np.unique(np.concatenate([t.time for t in chan.values()]))
        n = round(float(key_times[-1])*FPS)
        if (not n or key_times[0]!=0 or abs(float(key_times[-1])*FPS-n)>.001 or
                np.max(abs(key_times.astype(float)*FPS*SUB-np.rint(key_times.astype(float)*FPS*SUB)))>.001):
            raise ValueError('Expected lower-chain keys on the v016b 240 Hz clock')
        times = np.arange(n*SUB+1)/(FPS*SUB)
        world = {i:np.empty((len(times),4,4)) for i in self.nodes}
        cloud = np.empty((len(times),len(self.points),3))
        for j,t in enumerate(times):
            w,p = pose(self.nodes,self.scene.defaults,self.skins,self.parts,chan,t)
            for i in world:
                world[i][j] = w[i]
            cloud[j] = p[self.key][0]/UNIT
        return world,cloud,len(key_times)

    def articulation(self, world, cloud, side):
        motion = {}
        for role in LINKS:
            i = self.lookup[role+'.'+side]
            parent = self.nodes[i][1]
            # Remove all upstream rotations before measuring this joint. Map
            # the change back to bind axes to compare mirrored feet.
            inv_parent = _rotation(world[parent]).transpose(0,2,1)
            rel = inv_parent@_rotation(world[i])
            offset = world[i][:,:3,3]-world[parent][:,:3,3]
            local_head = np.einsum('tij,tj->ti',inv_parent,offset)/UNIT
            delta = _rotation(self.bind[parent])@rel@_rotation(self.bind[i]).T
            excursion = _angle(delta@delta[0].T)
            motion[role] = dict(
                from_bind_deg=_extreme(_angle(delta)),
                from_first_deg=_extreme(excursion),
                rotates_in_clip=bool(excursion.max()>.001),
                local_translation_U=_extreme(np.linalg.norm(local_head-local_head[0],axis=1)),
                head_motion_glb_U=_extreme(np.linalg.norm(
                    world[i][:,:3,3]-world[i][0,:3,3],axis=1)/UNIT))
            if role in ('Shin','Foot','Toe'):
                pitch = np.degrees(np.arctan2(-delta[:,1,2],delta[:,2,2]))
                motion[role]['pitch_deg'] = [_extreme(pitch,low=True),_extreme(pitch)]
        i = self.lookup['Foot.'+side]
        tip = self.feet[side][2]
        # Material tip relative to the instep, not total travel in the world.
        local = np.einsum('tji,tj->ti',_rotation(world[i]),
                          cloud[:,tip]-world[i][:,:3,3]/UNIT)
        motion['tip_vs_instep_U'] = _extreme(np.linalg.norm(local-local[0],axis=1))
        return motion

    def timing(self, name, world):
        root = self.lookup['Root']
        r = _rotation(world[root])@_rotation(self.bind[root]).T
        yaw = np.degrees(np.unwrap(np.arctan2(-r[:,2,0],r[:,0,0])))
        q = (world[root][:,:3,3]-world[root][0,:3,3])/UNIT
        translation = np.linalg.norm(q[:,[0,2]],axis=1)
        frame = dict(root_yaw_change_deg=float(yaw[-1]-yaw[0]),
                     root_planar_motion_U=_extreme(translation))
        if self.plan is None or name in ('I00','I04'):
            return frame,None,None
        n = len(yaw[::SUB])
        plant = np.asarray(self.plan['plant'][name])
        travel = np.asarray(self.plan['travel'][name],float)
        reference = np.asarray(self.plan['heading'][name],float)
        if (plant.shape!=(n,2) or plant.dtype.kind!='b' or travel.shape!=(n,) or
                reference.shape!=(n,) or not np.isfinite([travel,reference]).all() or
                abs(travel[0])>.001 or np.min(np.diff(travel))<-.001 or
                (travel[-1]>.001)!=(name in ('Walk','Run'))):
            raise ValueError('Unmatched support or travel metadata: '+name)
        error = np.max(np.abs(reference-yaw[::SUB]))
        if error>.01 or (travel[-1]>.001 and translation.max()>.001):
            raise ValueError('Mismatched heading or risk of double-applying travel: '+name)
        frame.update(heading_error_deg=float(error), forward_U=float(travel[-1]))
        return frame,plant,travel

    def contact(self, cloud, side, plant, travel, clip):
        ids,fore,_ = self.feet[side]
        h = cloud[:,:,1][:,ids]
        gap = h.min(axis=1)
        low = int(gap.argmin())
        observed = np.abs(gap)<=TOL
        hind = h[:,~fore].min(axis=1)<=TOL
        front = h[:,fore].min(axis=1)<=TOL
        record = dict(min_y_U=_extreme(gap,low=True),
                      min_y_vertex=int(ids[h[low].argmin()]),
                      max_clearance_U=_extreme(gap),
                      observed_contact_F=_ranges(observed,SUB),
                      rear_only_F=_ranges(observed & ~front & hind,SUB),
                      fore_only_F=_ranges(observed & front & ~hind,SUB))
        # Every possible lowest or tied vertex across all frames, keeping
        # original indices. Never compare changing lowest-point centroids.
        support = ids[np.any(h<=gap[:,None]+BAND,axis=0)]
        raw = cloud[:,support]
        score = observed[::SUB] if plant is None else plant
        record['glb_30'] = _slip(raw[::SUB],support,score,1)
        if plant is None:
            record['glb_240'] = _slip(raw,support,observed,SUB)
        else:
            record.update(intended_contact_F=_ranges(plant),
                          near_floor_in_swing_F=_ranges(~plant & observed[::SUB]),
                          missed_support_F=_ranges(plant & ~observed[::SUB]))
            # No support is assumed in the uncertain fraction straddling
            # takeoff or landing. Yaw is already in glTF, including Turn.
            u = np.arange(len(gap))/SUB
            interior = plant[np.floor(u).astype(int)] & plant[np.ceil(u).astype(int)]
            stage = raw.copy()
            stage[:,:,2] += np.interp(u,np.arange(len(travel)),travel)[:,None]
            record['stage_30'] = (_slip(stage[::SUB],support,plant,1)
                                  if travel[-1] else record['glb_30'])
            record['stage_linear_240'] = _slip(stage,support,interior,SUB)
            if clip in RAMPS:
                # The legacy player consumes half ticks with linear travel.
                # Compare at precisely those times AND the lower-chain ticks.
                rate, bounds = RAMPS[clip]
                exact = ramp_travel(u/FPS,rate*FPS,np.array(bounds)/FPS)
                residual = np.max(np.abs(exact[::SUB]-travel))
                if residual > .00001:
                    raise ValueError('Not the original travel schedule')
                record['ramp_key_error_U'] = float(residual)
                half = slice(None,None,SUB//2)
                record['stage_linear_60'] = _slip(stage[half],support,interior[half],2)
                stage[:,:,2] = raw[:,:,2]+exact[:,None]
                record['ramp_60'] = _slip(stage[half],support,interior[half],2)
                record['ramp_240'] = _slip(stage,support,interior,SUB)
        return gap,record

    def handovers(self, animation, side, cloud, plant, gaps):
        # Keep original material IDs, all baseline times and support intent.
        # Change sampling only inside known disjoint support intervals.
        name=animation['name']
        chan=self.channels(animation)
        ids=self.feet[side][0]
        u=np.arange(len(cloud))/SUB
        times=u/FPS
        stance=plant[np.floor(u).astype(int)] & plant[np.ceil(u).astype(int)]
        extra={}
        def position(t):
            if t in extra:
                return extra[t]
            i=int(round(t*FPS*SUB))
            if t==times[i]:
                q=cloud[i,ids]
            else:
                _,p=pose(self.nodes,self.scene.defaults,self.skins,self.parts,chan,t)
                q=p[self.key][0][ids]/UNIT
            extra[t]=q
            return q
        # Travel is horizontal and cannot change Y support membership.
        detail=transfer_times(np.asarray(gaps)/FPS,position,tolerance=TOL,contact_band=BAND)
        new=detail['added_s']
        rows=sorted(set(times).union(new))
        p=np.empty((len(rows),len(ids),3))
        old=np.searchsorted(rows,times)
        use=np.ones(len(rows),dtype=bool)
        use[old]=stance
        p[old]=cloud[:,ids]
        if new:
            p[np.searchsorted(rows,new)]=[extra[t] for t in new]
        if name in RAMPS:
            speed,windows=RAMPS[name]
            p[:,:,2]+=ramp_travel(rows,speed*FPS,np.array(windows)/FPS)[:,None]
        report=foot_report(rows,p,use,tolerance=TOL,contact_band=BAND)
        if report['worst_drift'] is not None:
            report['worst_drift']['legs_vertex']=int(ids[report['worst_drift']['vertex']])
        return dict(initial_intervals=len(gaps),additional_times=len(new),
                    unresolved_s=detail['unresolved_s'],measurement=report)

    def clip(self, a):
        name = a['name']
        world,cloud,count = self.samples(a)
        root,plant,travel = self.timing(name,world)
        floors, legs = [], {}
        for j,side in enumerate(('L','R')):
            gap,result = self.contact(cloud,side,None if plant is None else plant[:,j],travel,name)
            result['motion'] = self.articulation(world,cloud,side)
            if plant is not None:
                stage=result.get('ramp_240',result['stage_linear_240'])
                missing=stage['unshared_intervals_F']
                if missing:
                    result['handover']=self.handovers(a,side,cloud,plant[:,j],missing)
            floors.append(gap)
            legs[side] = result
        low = np.minimum(*floors)
        if not np.allclose(low,cloud[:,:,1].min(axis=1),atol=1.e-7):
            raise ValueError('A leg outside the stocking cut reaches below both feet')
        flight = dict(observed_F=_ranges(low>TOL,SUB), both_clear_peak_U=_extreme(low))
        if plant is not None:
            airborne = ~plant.any(axis=1)
            flight.update(intended_F=_ranges(airborne),
                          confirmed_F=_ranges(airborne & (low[::SUB]>TOL)),
                          unexpected_F=_ranges(~airborne & (low[::SUB]>TOL)))
        return dict(role=ROLES[name],lower_key_times=count,samples=len(cloud),root=root,
                    support_basis='sidecar' if plant is not None else 'observed',
                    flight=flight, feet=legs)

def measure(path):
    rig = LowerChain(Path(path))
    clips = {a['name']:rig.clip(a) for a in rig.scene.source.doc['animations']}
    active = {k:[name for name,q in clips.items()
                 if q['feet'][k[-1]]['motion'][k.split('.')[0]]['rotates_in_clip']]
              for k in rig.weights}
    return dict(schema='sole-motion/1',character='Midolan v016b',unit_m=UNIT,
                joints=len(next(iter(rig.scene.skins.values()))[0]),legs_vertices=len(rig.points),
                floor_y_U=0.,sampling_hz=FPS*SUB,frame_hz=FPS,contact_tolerance_U=TOL,
                tie_band_U=BAND,stocking_cut_U=rig.cut,has_schedule=rig.plan is not None,
                method=[
                    'glTF Y up, +Z forward. Bind +X wearer L. U unless otherwise marked. '
                    'Fractions of zero-based 30 Hz frames; inclusive ranges. Sampled, not continuous bounds.',
                    'Positive Legs weights count raw render vertices, including seam duplicates. '
                    'Envelope = that side below the bind stocking cut +0.005 U; measured before skinning the clip.',
                    'Hip may move descendants without direct weight; Toe is one collective control, not five.',
                    'Measured contact uses absolute gap to Y=0. Fore/rear split at bind Z midpoint. '
                    'No observed contact is proof of support force. A swinging toe may approach the floor.',
                    'glb_30 is unaligned: in-place walk and run motion is not world skating. '
                    'stage_30 adds only sidecar +Z travel, never another yaw. '
                    'Without a schedule, contact/slip is observational; travel and intent are unobserved.',
                    'stage_linear_240 tests linear interpolation of the 30 Hz travel, not a unique '
                    'trajectory encoded in the GLB. Plant both bracketing frames or omit that subframe.',
                    'stage_linear_60 checks the half-tick sampling grid of the legacy viewer. '
                    'ramp_60 and ramp_240 apply only the analytic gait15 velocity integral. '
                    'Same support IDs, phase and frames. These are offline measurements, not live engine results.',
                    'handover: bisect disjoint planted pairs on the actual GLB only; up to 16 levels. '
                    'Original 240 Hz results stay separate. Nominal rates do not imply continuous collision tests.',
                    'Slip uses shared material vertices only. Drift tracks a vertex from entry; patch drift '
                    'integrates mean shared displacement. A pivot change without a shared ID is '
                    'unassessed, not a zero. Worst drift vertex indexes the original Legs primitive.',
                    'Local rotations measured relative to parent. Pitch is +Z deflection toward -Y '
                    'in bind sagittal axes, not an anatomical range. Motion gate from first sample: 0.001 deg.'
                ],
                bind_feet={s:dict(vertices=len(ids),front_tip_vertex=tip)
                           for s,(ids,_,tip) in rig.feet.items()},
                weights=rig.weights,rotating_clips=active,clips=clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new file')
    result = json.dumps(measure(args.glb),ensure_ascii=False,indent=2,allow_nan=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8') as f:
        f.write(result+'\n')


if __name__=='__main__':
    main()
