"""Read Blender's NLA playback and the embedded clip geometry on the same clock.

blender -b midolan_v015.blend -P motion_review.py -- midolan_v015.glb --out folder
The GLB pass uses its actual exported triangles and includes half samples.
For seven takes, read the adjacent _cloth.json only for planned support.
All heights, horizontal projections and contacts come from actual playback.
"""
import argparse
from pathlib import Path
import json
import sys

import bpy
from mathutils.kdtree import KDTree
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts/atelier'))
import motion_audit
from motion_glb import Motion, LOCOMOTION
from motion_plan import CLIPS, PERIOD, RATE
from finger_rig import DIGITS

SCALE=.002
SIDES=('L','R')
FLOOR_MM=.10
STRIDE_HALF_MM=FLOOR_MM


def schedule(path,rig,motion):
    """Keep the original four-take clock independent of the v015 sidecar."""
    if rig.get('kinetic_version')!=15 and set(motion.clips)==set(CLIPS):
        return CLIPS,{}
    takes=CLIPS+LOCOMOTION
    stills=('I00','I04') if rig.get('atelier_edition')==16 else ()
    if set(motion.clips)!=set(takes+stills):
        raise ValueError(f'Expected {takes+stills}, found {tuple(motion.clips)}')
    sidecar=path.with_name(path.stem+'_cloth.json')
    data=json.loads(sidecar.read_text(encoding='utf-8'))
    if data['fps']!=RATE:
        raise ValueError(f'{sidecar}: expected {RATE} Hz')
    plan={}
    for clip in LOCOMOTION:
        flags=np.asarray(data['plant'][clip])
        if flags.shape!=(PERIOD+1,2) or flags.dtype.kind!='b' or not flags[[0,-1]].all():
            raise ValueError(f'{sidecar}: invalid support timeline for {clip}')
        plan[clip]=flags
    return takes,plan


def vertices(ob,graph):
    instance=ob.evaluated_get(graph)
    mesh=instance.data
    points=np.empty((len(mesh.vertices),3),'f')
    mesh.vertices.foreach_get('co',points.ravel())
    m=np.asarray(instance.matrix_world)
    return (points@m[:3,:3].T+m[:3,3])/SCALE


def correspond(rest,mesh):
    """Match only in bind. Never re-pair moving fingertips in each pose."""
    tree=KDTree(len(mesh))
    for i,point in enumerate(mesh):
        tree.insert(point,i)
    tree.balance()
    ids=np.array([tree.find(x)[1] for x in rest])
    # Coincident vertices in e.g. the placket may have a common image.
    # Verify the reverse coverage in neutral and animation as well.
    reverse=KDTree(len(rest))
    for i,point in enumerate(rest):
        reverse.insert(point,i)
    reverse.balance()
    return ids,np.array([reverse.find(x)[1] for x in mesh])


class ExportAudit(motion_audit.Audit):
    """Use the original exported triangle indices with seams joined by bind ID."""
    def __init__(self,rest,mapping,motion):
        self.motion=motion
        names={node.get('name'):i for i,node,_,_ in motion.tree if 'mesh' not in node}
        self.hip_ids=[names['Thigh.'+side] for side in SIDES]
        self.mapping=mapping
        self.positions=rest
        self.triangles={k:mapping[k][0][t] for k,t in motion.triangles.items()}
        super().__init__()
        # Collision queries weld seams, but the floor must see every UV copy.
        self.sole_ids={s:np.flatnonzero(np.isin(mapping['Legs'][0],ids))
                       for s,ids in self.feet.items()}

    def playback(self,clip,f):
        world,self.positions=self.motion.sample(clip,f/RATE)
        # The very matrices used to skin the GLB. Map glTF X,Z to Blender X,Y.
        return world[self.hip_ids,:3,3][:,[0,2]]*[1000.,-1000.]

    def _evaluate(self):
        for name,source in self.objects.items():
            ids=self.mapping[name][1]
            v=self.positions[name][ids]*2.
            faces=self.triangles[name]
            for side,sign in motion_audit.SIDES if name in motion_audit.ARMS else (('',0),):
                key=name+'.'+side if side else name
                if key in self.parts:
                    self.parts[key].update(v,faces)
                else:
                    self.parts[key]=motion_audit._Part(v,faces,sign)
            if name=='Legs' and not hasattr(self,'feet'):
                below=v[:,2]<=source['stocking_cut_m']*1000+.01
                self.feet={s:np.flatnonzero(below & (v[:,0]*sign>0)) for s,sign in motion_audit.SIDES}


def stats(audit):
    return dict(pair_count=len(audit.checks),sample_count=0,contact_frames=0,
                contacts={},seam_max_mm=0.,floor_min_mm=1.e3,foot_peak_mm={s:0. for s in SIDES},
                min_foot_lateral_gap_mm=1.e3,support_drift_mm=0.,shoulder_inset_last_ring=0,
                problems=[],numeric_problems=[])


def soles(audit):
    if isinstance(audit,ExportAudit):
        return audit.positions['Legs']*2.,audit.sole_ids
    return audit.parts['Legs'].v,audit.feet


class Stride:
    """Probe a single take. No ankle lock: a planted foot can roll heel to toe."""
    def __init__(self,row,name,plant):
        self.name,self.plant=name,plant
        self.problems=row['numeric_problems']
        self.previous=None
        self.pending=[]
        self.report=row.setdefault('stride',{})[name]=dict(
            ground_mm={s:[] for s in SIDES},planted_keys={s:0 for s in SIDES},
            swing_peak_mm={s:0. for s in SIDES},
            support_peak_mm=0.,floor_min_mm=1.e3,flight_keys=[],flight_peak_mm=0.,
            min_pelvis_projection_mm=1.e3,projection_overlaps=0,strict_half_exceptions=[])

    def sample(self,f,points,feet,heights,hips):
        d=self.report
        frame=int(f)
        half=f!=frame
        # The projection can overlap when the feet pass one another. It is a
        # diagnostic only: Legs/self tests the actual triangles on every frame.
        lateral=hips[0]-hips[1]
        lateral=lateral/np.linalg.norm(lateral)
        gap=float((points[feet['L'],:2]@lateral).min()-(points[feet['R'],:2]@lateral).max())
        d['min_pelvis_projection_mm']=min(d['min_pelvis_projection_mm'],gap)
        d['projection_overlaps']+=int(gap<=0.)
        low=min(heights.values())
        if low<d['floor_min_mm']:
            d.update(floor_min_mm=low,floor_min_f=f)
        if not half:
            # Measure the half-key's lowest material point against its own
            # endpoint chord. Linear ground travel cancels from the residual.
            for side,j,end in self.pending:
                bow=.5*float(np.linalg.norm(points[j,:2]-end))
                if bow>d.get('half_chord_xy_mm',-1.):
                    d.update(half_chord_xy_mm=bow,half_chord_f=f-.5,half_chord_side=side)
            self.pending.clear()
            self.previous=points
            if not self.plant[frame].any():
                if self.name!='Run':
                    self.problems.append(dict(take=self.name,f=f,issue='no planned support'))
                if low>FLOOR_MM:
                    d['flight_keys'].append(f)
                    d['flight_peak_mm']=max(d['flight_peak_mm'],low)
        for i,side in enumerate(SIDES):
            z=heights[side]
            d['ground_mm'][side].append(z)
            start=self.plant[frame,i]
            end=self.plant[frame+int(half),i]
            held=start and end
            if held and half:
                ids=feet[side]
                j=ids[points[ids,2].argmin()]
                self.pending.append((side,j,2.*points[j,:2]-self.previous[j,:2]))
            elif held:
                d['planted_keys'][side]+=1
                if abs(z)>d['support_peak_mm']:
                    d.update(support_peak_mm=abs(z),support_peak_f=f,support_peak_side=side)
            elif not half:
                d['swing_peak_mm'][side]=max(d['swing_peak_mm'][side],z)
            # Only require contact between two planted keys. Both the swing
            # and the switch intervals still have a hard penetration limit.
            if z<=-FLOOR_MM or (held and z>=FLOOR_MM):
                state=('support' if held else 'release' if start else 'landing' if end else 'air')
                event=dict(take=self.name,f=f,side=side,state=state,sole_z_mm=z)
                if half:
                    d['strict_half_exceptions'].append(event)
                if not half or abs(z)>=STRIDE_HALF_MM:
                    self.problems.append(event)

    def finish(self):
        d=self.report
        for side in SIDES:
            if d['swing_peak_mm'][side]<=FLOOR_MM:
                self.problems.append(dict(take=self.name,side=side,issue='foot never lifted'))
        if self.name=='Run' and not d['flight_keys']:
            self.problems.append(dict(take=self.name,issue='no measured flight at a running key'))


def add(audit,row,step,clip,f,reference,stride=None,hips=None):
    row['sample_count']+=1
    if 'locks' in row:
        audit.comb.add(step,clip,f)
    issues=row['numeric_problems']
    seam=max(step['seam_mm'].values())
    row['seam_max_mm']=max(row['seam_max_mm'],seam)
    if seam>=.01:
        issues.append(dict(take=clip,f=f,seam_mm=step['seam_mm']))
    points,feet=soles(audit)
    heights={s:float(points[ids,2].min()) for s,ids in feet.items()}
    row['floor_min_mm']=min(row['floor_min_mm'],*heights.values())
    for side,z in heights.items():
        row['foot_peak_mm'][side]=max(row['foot_peak_mm'][side],z)
    if stride is not None:
        stride.sample(f,points,feet,heights,hips)
    else:
        # Preserve the complete stationary contract on all four original
        # takes and their half keys, including the fixed right foot in Step.
        gap=float(points[feet['L'],0].min()-points[feet['R'],0].max())
        row['min_foot_lateral_gap_mm']=min(row['min_foot_lateral_gap_mm'],gap)
        if gap<=0. or min(heights.values())<=-FLOOR_MM:
            issues.append(dict(take=clip,f=f,gap_mm=gap,sole_z_mm=heights))
        for side in SIDES:
            if clip=='Step' and side=='L':
                continue
            ids=reference[side]
            drift=float(np.linalg.norm(points[ids]-reference['mesh'][ids],axis=1).max())
            row['support_drift_mm']=max(row['support_drift_mm'],drift)
            if drift>=.10:
                issues.append(dict(take=clip,f=f,side=side,support_drift_mm=drift))
    if 'hem_edge_ring' in audit.objects['Skirt']:
        # Can a 36-degree orthographic sightline clear the complete
        # inner wall? Compare every entry at the lip with every possible
        # exit at the top stay. This is a conservative height bound, not
        # a substitute for looking at the rendered, folded skirt.
        belt=audit.parts['Skirt'].v.reshape(20,80,3)
        entry,exit_=belt[17],belt[18]
        delta=exit_[:,None,:]-entry[None,:,:]
        reserve=delta[:,:,2]-np.tan(np.deg2rad(36.))*np.linalg.norm(delta[:,:,:2],axis=2)
        key='min_lining_height_reserve_36deg_mm'
        minimum=float(reserve.min())
        row[key]=min(row.get(key,np.inf),minimum)
        if minimum<=0.:
            issues.append(dict(take=clip,f=f,lining_height_reserve_mm=minimum))
    flags={}
    for pair,item in step['pairs'].items():
        if not item['count']:
            continue
        if pair.endswith('/Torso') and pair.startswith('Sleeves.'):
            row['shoulder_inset_last_ring']=max(row['shoulder_inset_last_ring'],item['last_row'])
            if item['last_row']<=7:
                continue
        flags[pair]=item
        row['contacts'][pair]=row['contacts'].get(pair,0)+1
    if flags:
        row['contact_frames']+=1
        row['problems'].append(dict(take=clip,f=f,hits=flags))


def landmarks(rig,status):
    result={}
    for side in SIDES:
        for label,name,end in [('Shoulder','UpperArm',False),('Elbow','Forearm',False),
                               ('Wrist','Hand',False),('Palm','Hand',True),('Hip','Thigh',False),
                               ('Knee','Shin',False),('Ankle','Foot',False),
                               *[(d,d+'.03',True) for d in DIGITS]]:
            pb=rig.pose.bones[name+'.'+side]
            result[label+'.'+side]=list((pb.tail if end else pb.head)/SCALE)
    return dict(joints=result,ground={k:v/2 for k,v in status['foot_min_z_mm'].items()})


def planted(audit):
    p,feet=soles(audit)
    result={'mesh':p.copy()}
    for s,ids in feet.items():
        result[s]=ids[np.abs(p[ids,2])<.01]
        if len(result[s])<2:
            raise ValueError(f'No heel and toe support at bind: {s}')
    return result


def check(path,dest):
    scene=bpy.context.scene
    rig=scene.objects['ArmGuide']
    for ob in scene.objects:
        for modifier in ob.modifiers:
            if modifier.name.startswith('Outline'):
                modifier.show_viewport=False
    scene.frame_set(1)
    graph=bpy.context.evaluated_depsgraph_get()
    motion=Motion(path)
    takes,plan=schedule(path,rig,motion)
    rest=motion.vertices()
    neutral={k:vertices(scene.objects[k],graph) for k in rest}
    mapping={k:correspond(p,neutral[k]) for k,p in rest.items()}
    blender=motion_audit.Audit()
    exported=ExportAudit(rest,mapping,motion)
    if plan and any('Legs/self' not in a.checks for a in (blender,exported)):
        raise ValueError('Stride review requires actual leg self-intersection checks')
    raw,web=stats(blender),stats(exported)
    if plan:
        import comb15
        blender.comb=comb15.Sweep(blender,raw)
        exported.comb=comb15.Sweep(exported,web)
    planted_raw,planted_web=planted(blender),planted(exported)
    clips={}
    errors={k:0. for k in rest}
    discrepancies={}
    worst=(0.,'',0,'')
    for i,clip in enumerate(takes):
        timeline=clips[clip]=[]
        if clip in plan:
            raw_stride=Stride(raw,clip,plan[clip])
            web_stride=Stride(web,clip,plan[clip])
        else:
            raw_stride=web_stride=None
        for f in range(PERIOD+1):
            scene.frame_set(1+i*PERIOD+f)
            sample=blender.sample()
            timeline.append(landmarks(rig,sample))
            hips=None
            if raw_stride:
                hips=np.array([rig.matrix_world @ rig.pose.bones['Thigh.'+s].head
                               for s in SIDES],float)[:,:2]*1000.
            add(blender,raw,sample,clip,f,planted_raw,raw_stride,hips)
            hips=exported.playback(clip,f)
            add(exported,web,exported.sample(),clip,f,planted_web,web_stride,hips)
            for key,points in exported.positions.items():
                if key in blender.parts:
                    actual=blender.parts[key].v*.5
                elif key in motion_audit.ARMS:
                    actual=blender.parts[key+'.L'].v*.5
                else:
                    actual=vertices(scene.objects[key],graph)
                ids,rev=mapping[key]
                err=2*max(float(np.linalg.norm(points-actual[ids],axis=1).max()),
                          float(np.linalg.norm(points[rev]-actual,axis=1).max()))
                if err>errors[key]:
                    errors[key]=err
                    if err>=.02:
                        discrepancies[key]=dict(take=clip,f=f,peak_mm=err)
                worst=max(worst,(err,clip,f,key))
            if f<PERIOD:
                hips=exported.playback(clip,f+.5)
                add(exported,web,exported.sample(),clip,f+.5,planted_web,web_stride,hips)
        if raw_stride:
            raw_stride.finish()
            web_stride.finish()
            print('SOLE CHECK',clip,'Blender/GLB floor mm',raw_stride.report['floor_min_mm'],
                  web_stride.report['floor_min_mm'],'GLB half exceptions',
                  len(web_stride.report['strict_half_exceptions']),'numeric problems',
                  len(raw['numeric_problems']),len(web['numeric_problems']),flush=True)
        if plan:
            print('LOCK CHECK',clip,*(r['locks']['flagged_frames'] for r in (raw,web)),flush=True)
        print('MOTION CHECK',clip,'contacts',raw['contacts'],web['contacts'],'peak error',worst,flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    prefix=dest/path.stem
    def save(suffix,data):
        (prefix.parent/(prefix.name+suffix+'.json')).write_text(json.dumps(
            data,indent=2 if suffix=='_clearance' else None,allow_nan=False)+'\n',encoding='utf-8')
    save('_joints',dict(fps=RATE,units='2 mm / grid',clips=clips))
    ok=worst[0]<.02 and all(not q['contacts'] and not q['numeric_problems'] for q in (raw,web))
    if plan:
        ok=ok and not any(q['locks']['flagged_frames'] for q in (raw,web))
    receipt=dict(ok=ok,source=Path(bpy.data.filepath).name,glb=path.name,
                 frames_per_second=RATE,clips=list(takes),bones=len(rig.data.bones),
                 vertex_counts={k:len(v) for k,v in rest.items()},max_vertex_delta_mm=errors,
                 worst_sample=worst,vertex_discrepancies=discrepancies,blender=raw,exported=web,
                 coverage=f'Blender: 30 Hz. GLB: 60 Hz including half keys. {len(takes)} takes, both endpoints included.',
                 limits='Discrete triangle intersections; not continuous collision detection. '
                        'Black/white shared seam excluded only at the stitch. The shoulder socket '
                        'inside the shirt extends through sleeve ring 7 in neutral. No exclusion for the cape.')
    if plan:
        receipt['foot_checks']=dict(
            ground_limit_mm=FLOOR_MM,stride_half_limit_mm=STRIDE_HALF_MM,
            fixed='min_foot_lateral_gap_mm and support_drift_mm cover the four original takes.',
            stride='Bind-side sole minima in mm, starting at local frame 0. Blender integer keys; '
                   'GLB integers and halves. Pelvis-axis overlaps are projections, not contacts. '
                   'Legs/self checks both legs. Flight keys require both free soles above 0.10 mm.',
            half='Require support between two planted keys and check penetration on all feet. '
                 'Use the same 0.10 mm tolerance at integer and half frames. '
                 'Half chord XY is a diagnostic of interpolation curvature at the lowest material point, not slip.')
    if motion.holds:
        from pose_read16 import read
        receipt['holds']=read(sys.modules[__name__],scene,graph,motion,blender,exported,mapping)
        ok=receipt['ok']=ok and receipt['holds']['ok']
    save('_clearance',receipt)
    if not ok:
        raise ValueError('Inspect '+str(prefix)+'_clearance.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('glb',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    check(args.glb,args.out)
