"""Keep two independent one-frame poses outside the seven moving NLA takes."""
import bpy
import numpy as np

import cel16
import full_rig


def sample(rig):
    """Collect the real folded-cuff cage and head pose before attaching any strips."""
    book={}
    for name in cel16.CELS:
        full_rig.reset(rig)
        full_rig.act(rig,name,0)
        book[name]={pb.name:tuple(pb.location)+tuple(pb.rotation_quaternion)+tuple(pb.scale)
                    for pb in rig.pose.bones}
        if not np.isfinite(list(book[name].values())).all():
            raise ValueError(f'{name}: non-finite pose')
    full_rig.reset(rig)
    return book


def _hold(owner,name,frame,curves):
    action=bpy.data.actions.new(name if owner.id_type=='OBJECT' else 'Crest.'+name)
    slot=action.slots.new(id_type=owner.id_type,name=owner.name)
    bag=action.layers.new('Cel').strips.new(type='KEYFRAME').channelbags.new(slot)
    for group,path,values in curves:
        for k,value in enumerate(values):
            curve=bag.fcurves.new(path,index=k,group_name=group)
            curve.keyframe_points.add(2)
            for i,point in enumerate(curve.keyframe_points):
                point.co=(i+1.,value)
                point.interpolation='LINEAR'
            curve.update()
    track=owner.animation_data_create().nla_tracks.new()
    track.name=name
    strip=track.strips.new(name,frame,action)
    strip.action_slot=slot
    strip.extrapolation='NOTHING'
    strip.blend_type='REPLACE'
    return action


def bind(scene,rig,book):
    keys=scene.objects['Lashes'].data.shape_keys
    for frame,name in zip(cel16.FRAMES,cel16.CELS):
        curves=[]
        for bone,pose in book[name].items():
            pb=rig.pose.bones[bone]
            for channel,values,default in (('location',pose[:3],(0.,0.,0.)),
                    ('rotation_quaternion',pose[3:7],(1.,0.,0.,0.)),('scale',pose[7:],(1.,1.,1.))):
                if not np.allclose(values,default,atol=1.e-8,rtol=0.):
                    curves.append((bone,pb.path_from_id(channel),values))
        action=_hold(rig,name,frame,curves)
        action.asset_mark()
        scene.timeline_markers.new(name,frame=frame)
        value=float(name=='I00')
        _hold(keys,name,frame,[('Crest',keys.key_blocks['I00'].path_from_id('value'),[value])])
    rig['cel_views']=[float(v) for name in cel16.CELS for v in cel16.VIEWS[name]]
    scene.frame_set(1)


def rebase(strip):
    strip.frame_start=1.
    strip.frame_end=2.
    strip.scale=1.
    strip.repeat=1.


def prepare(scene):
    keys=scene.objects['Lashes'].data.shape_keys
    for track in keys.animation_data.nla_tracks:
        track.mute=True
        rebase(track.strips[0])
    keys.key_blocks['I00'].value=0.
