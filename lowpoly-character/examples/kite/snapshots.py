"""Apply discrete posture keys to a standing study. Never overwrite the input.

Open a generated standing Kite.blend in a background process. The editable
file gains stepped keys; each GLB is one separate, evaluated static sample.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from studio import AXIS, setup_camera, pen
from charfit.camera import rotation
from charbuild.collide import Surface
from charbuild.locks import bend_strip
from charbuild.ink import silhouette
from seams import examine


def xyz(ob):
    p=np.empty(len(ob.data.vertices)*3,np.float32)
    ob.data.vertices.foreach_get('co',p)
    return p.reshape(-1,3).astype(float)@AXIS


def dump(p,data):
    with p.open('x',encoding='utf8',newline='\n') as fp:
        json.dump(data,fp,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())


def key(ob,label,v,scale,stops):
    if len(v)!=len(ob.data.vertices) or not np.isfinite(v).all():
        raise ValueError('Invalid cage for '+ob.name)
    if ob.data.shape_keys is None:
        ob.shape_key_add(name='Basis')
    k=ob.shape_key_add(name=label,from_mix=False)
    k.data.foreach_set('co',(v@AXIS.T*scale).astype(np.float32).ravel())
    for f,n in stops:
        k.value=float(label==n)
        k.keyframe_insert(data_path='value',frame=f)


def outline(ob,stroke,target,unit,scale,tag,stops):
    """Transport the *binding* pressure field on re-evaluated normals."""
    faces=[list(a.vertices) for a in ob.data.polygons]
    old=xyz(ob)/unit
    normals=np.asarray([v.normal[:] for v in ob.data.vertices])@AXIS
    paint=ob.data.materials[0].name if len(ob.data.materials)==1 else None
    width,pressure,_=pen(ob.name,old,paint)
    bind,_,indices,_=silhouette(old,faces,normals,width,pressure)
    if len(bind)!=len(stroke.data.vertices) or np.max(abs(xyz(stroke)/unit-bind))>.003:
        raise ValueError('Check stroke binding '+ob.name)
    proxy=bpy.data.meshes.new('Outline normals')
    proxy.from_pydata(target.tolist(),[],faces)
    proxy.update()
    n=np.asarray([v.normal[:] for v in proxy.vertices])
    bpy.data.meshes.remove(proxy)
    offset=width/scale*unit*np.broadcast_to(pressure,len(target))[:,None]*n
    key(stroke,tag,(target+offset)[indices],scale,stops)


def apply_pose(scene,folder,code,frame,record,unit,scale,stops):
    rig=scene.objects['Kite']
    q=np.asarray(record['head_local'])
    pivot=np.array(record['cervical']['pivot_B'])
    t=np.array(record['cervical']['shift_B'])
    def move(p):
        return (p-pivot)@q.T+pivot+t

    aim={}
    if record.get('gaze_sample'):
        scene.frame_set(record['gaze_sample']['frame'])
        aim={k:rig.pose.bones['Eye.'+k].rotation_quaternion.copy() for k in 'RL'}
    scene.frame_set(97)
    bone=rig.pose.bones['Head']
    bone.keyframe_insert(data_path='location',frame=97)
    transform=np.eye(4)
    transform[:3,:3]=AXIS@q@AXIS.T
    transform[:3,3]=AXIS@(move(np.zeros(3))*scale)
    bone.matrix=Matrix(transform)@bone.bone.matrix_local
    for path in ('rotation_quaternion','location'):
        bone.keyframe_insert(data_path=path,frame=frame,group='Head')
    for tag in ('R','L'):
        eye=rig.pose.bones['Eye.'+tag]
        eye.rotation_quaternion=aim.get(tag,(1.,0.,0.,0.))
        eye.keyframe_insert(data_path='rotation_quaternion',frame=frame,group='Eye.'+tag)
    for k in scene.objects['Face'].data.shape_keys.key_blocks:
        if k.name.startswith('Close.'):
            k.value=float(record['closed'] and k.name.endswith('.100'))
            k.keyframe_insert(data_path='value',frame=frame,group='Blink.'+k.name.split('.')[1])
    # Blend across the existing throat. Lock the base under the stand and
    # carry the superior insertion on the same rigid transform as the head.
    neck=xyz(scene.objects['Neck'])/scale
    f=np.clip((neck[:,1]+41.)/23.,0.,1.)[:,None]
    with np.load(folder/(code+'.npz'),allow_pickle=False) as pack:
        positions=dict(pack)
    positions['Neck']=neck+f*f*(3.-2.*f)*(move(neck)-neck)
    # One authored corrective. Direct rigid travel of the low under-lock at
    # I04 strikes the collar. Deflect its free rails back under the bob.
    name='Under.L'
    lock=xyz(scene.objects[name])/scale
    t0=np.linspace(0.,1.,(len(lock)-2)//12)
    u=np.clip((t0-.36)/.42,0.,1.)
    angle=16. if code=='I04' else 0.
    positions[name]=bend_strip(lock,12,np.stack([rotation(0,g*angle) for g in u*u*(3.-2.*u)]))
    for label,v in positions.items():
        ob=scene.objects[label]
        key(ob,code,v,scale,stops)
        outline(ob,scene.objects['Stroke.'+label],v,unit,scale,code,stops)
    scene.timeline_markers.new(code,frame=frame)


def check(scene,frame,record,scale):
    report=examine(scene,frame)
    context=bpy.context.evaluated_depsgraph_get()
    pieces={o.name:Surface(o,context) for o in scene.objects if o.type=='MESH' and
            (not o.name.startswith('Stroke.') or o.name=='Stroke.Placket')}
    rig=scene.objects['Kite']
    moved=rig.pose.bones['Head'].matrix@rig.data.bones['Head'].matrix_local.inverted()
    actual=AXIS.T@np.array(moved.to_3x3())@AXIS
    report['head_rotation_error']=float(np.max(abs(actual-record['head_local'])))
    if report['head_rotation_error']>2.e-6:
        report['errors'].append('Wrong head pose')
    closed=record['closed']
    for tag in ('R','L'):
        k=scene.objects['Face'].data.shape_keys.key_blocks['Close.'+tag+'.100']
        if abs(k.value-float(closed))>1.e-6:
            report['errors'].append('Wrong eyelid key: '+tag)
    head=[k for k in pieces if scene.objects[k].vertex_groups[0].name=='Head']
    base=[k for k in pieces if scene.objects[k].vertex_groups[0].name=='Base']
    report['head_cloth_hits']={}
    for a in head:
        for b in base:
            hits=pieces[a].hits(pieces[b])
            if len(hits):
                report['head_cloth_hits'][a+'/'+b]=len(hits)
                if not (a=='Face' and b=='Neck'):
                    report['errors'].append(a+' intersects '+b)
    if 'Face/Neck' not in report['head_cloth_hits']:
        report['errors'].append('Missing neck insertion')
    lock=pieces['Under.L']
    # The first fixed rings are the existing scalp insertion. Only treat
    # those as an attachment, never a head hit of the displaced free lock.
    rings=(len(lock.p)-2)//12
    fixed=np.r_[np.repeat(np.linspace(0.,1.,rings)<=.36,12),True,False]
    for k in ['Under.L','Face','Globe.L','Cornea.L','Globe.R','Cornea.R']:
        hits=lock.hits(pieces[k])
        if k=='Face':
            anchor=fixed[lock.f[hits[:,0]]].all(1)
            report['lock_root_faces']=int(anchor.sum())
            hits=hits[~anchor]
        if len(hits):
            report['errors'].append('Inspect swept lock vs '+k)
    report['under_lock_clearance_B']={k:min(pieces[k].tree.find_nearest(p)[3]
                                           for p in lock.p)/scale for k in ('Collar stand','Neck')}
    report['ok']=not report['errors']
    return report


def export(scene,path):
    """Freeze the evaluated positions in a fresh in-memory selection."""
    bpy.ops.object.select_all(action='DESELECT')
    cg=bpy.context.evaluated_depsgraph_get()
    originals=[o for o in scene.objects if o.type=='MESH']
    meshes=[bpy.data.meshes.new_from_object(o.evaluated_get(cg),preserve_all_data_layers=True,
                                           depsgraph=cg) for o in originals]
    temp=[]
    for source,mesh in zip(originals,meshes):
        label=source.name
        source.name='Rest.'+label
        ob=bpy.data.objects.new(label,mesh)
        scene.collection.objects.link(ob)
        ob.matrix_world=source.matrix_world
        ob.select_set(True)
        temp.append((ob,source,label))
    bpy.context.view_layer.objects.active=temp[0][0]
    bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',export_yup=True,
        use_selection=True,export_materials='EXPORT',export_animations=False,export_skins=False,
        export_morph=False,export_lights=False,export_cameras=False)
    for ob,source,label in temp:
        mesh=ob.data
        bpy.data.objects.remove(ob,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        source.name=label
    bpy.context.view_layer.objects.active=scene.objects['Kite']

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('posture',type=Path)
    cli.add_argument('--reach',type=Path,help='Add L061 from a separately inspected arm study')
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    rig=scene.objects.get('Kite')
    if (not bpy.app.background or not bpy.data.filepath or not rig
            or scene.frame_end!=97 or not rig.get('unit_per_grid')):
        cli.error('Open the unextended full study in background mode')
    data=json.loads((args.posture/'joints.json').read_text('utf8'))
    plan=json.loads(args.plan.read_text('utf8'))
    if (data['schema']!='kite.postures/1' or any(plan['design'][k]!=v for k,v in data['plan'].items())
            or not (args.posture/'poses.png').is_file()):
        cli.error('Regenerate the matching pose paper first')
    gaze=data['records']['I04'].get('gaze_sample')
    if (gaze or {}).get('angles')!=plan['design'].get('diagonals',{}).get('70'):
        cli.error('Reissue the pose paper for this head-local eye command')
    unit=float(rig['metres_per_unit'])
    scale=unit*float(rig['unit_per_grid'])
    folders={'I00':args.posture,'I04':args.posture}
    if args.reach:
        extra=json.loads((args.reach/'joints.json').read_text('utf8'))
        if (extra.get('schema')!='kite.postures/1' or extra['plan']!=data['plan']
                or list(extra['records'])!=['L061'] or not (args.reach/'poses.png').is_file()):
            cli.error('Inspect the open-arm study using the very same standing plan')
        data['records'].update(extra['records'])
        folders['L061']=args.reach
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    shifts=[(name,i) for i,name in enumerate(folders,98)]
    stops=[(97,'')]+[(f,k) for k,f in shifts]
    scene.frame_end=stops[-1][0]
    for name,frame in shifts:
        apply_pose(scene,folders[name],name,frame,data['records'][name],unit,scale,stops)
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for point in curve.keyframe_points:
                            if point.co.x>=97:
                                point.interpolation='CONSTANT'
    views=[]
    for code,frame in shifts:
        row=data['records'][code]
        rec=check(scene,frame,row,scale)
        dump(out/(code+'-seams.json'),rec)
        if not rec['ok']:
            raise ValueError(rec['errors'])
        for suffix,angle,span,height,dimensions in [
                ('',row['yaw'],930,444,[900,1620]),
                ('-near',row['yaw'],400,209,[1260,1500]),
                ('-side',-90,930,444,[900,1620]),
                ('-reverse',130,930,444,[900,1620])]:
            # Keep the vertical scale. Open fingers need more horizontal
            # paper; increasing span alone would hide scale errors.
            if code=='L061' and suffix in ('','-reverse'):
                dimensions=[1296,1620]
            views.append(dict(name=code+suffix,clip=0,t=frame/24,yaw=angle,pitch=0.,roll=0.,
                    anchor=[0.,(135.-height)*scale,11.*scale],span=span*scale,size=dimensions))
    for code,frame in shifts:
        row=data['records'][code]
        # Centre on the measured sleeve pair in camera space, depth unchanged.
        seams=row['anchors']['seam']
        targets=[('-hands',np.mean(list(seams.values()),axis=0)+[0.,22.],244.)]
        if code=='L061':
            # Independent crops follow the measured direction, not a
            # measured fingertip. The latter remains available for scoring.
            targets=[('-hand-'+s,np.array(seams[s])+32.*np.array(row['anchors']['hand_dir'][s]),191.)
                     for s in ('R','L')]
        for suffix,midpoint,span in targets:
            delta=rotation(row['yaw']).T@np.r_[midpoint[0],0.,0.]
            anchor=(np.array([0.,135.-midpoint[1],11.])+delta)*scale
            views.append(dict(name=code+suffix,clip=0,t=frame/24,yaw=row['yaw'],pitch=0.,roll=0.,
                       anchor=anchor.tolist(),span=span*scale,size=[1250,940]))
        dump(out/(code+'-web.json'),[dict(v,t=0.,clip=-1) for v in views if v['name'].startswith(code)])
    dump(out/'views.json',views)
    cam=setup_camera(scene,1.)
    scene.frame_set(99)
    cam(next(v for v in views if v['name']=='I04'))
    for im in bpy.data.images:
        if im.packed_file:
            im.filepath_raw='//maps/'+Path(im.filepath_raw).name
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'Kite-poses.blend'),relative_remap=False)
    for name,frame in shifts:
        scene.frame_set(frame)
        export(scene,out/(name+'.glb'))
    print(len(shifts),'static GLBs; discrete pose markers:',shifts)


if __name__=='__main__':
    main()
