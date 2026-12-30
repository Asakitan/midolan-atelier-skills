"""Explicit Blender text-editor entry point for an edited take, never auto-run.

The packaged text includes the numerical solvers and their capture classes.
It needs no installed extension, external Python, cache folder or function
from the development machine. It only affects the track under the playhead.
"""
import json

import bpy
import numpy as np

from cloth_motion import HEM, NAMES, PERIOD, RATE, SCALE, Take
from dynamics15 import CARRIERS, Coupled


def recalculate():
    s=bpy.context.scene
    rig=s.objects['ArmGuide']
    anim=rig.animation_data
    if (not anim.use_nla or anim.action or anim.use_tweak_mode
            or s.render.fps!=RATE or s.render.fps_base!=1.):
        raise ValueError('请先退出 NLA 调整模式，启用原轨道并保持 30 fps。')
    t=s.frame_current
    tracks=[tr for tr in anim.nla_tracks if not tr.mute and
            len(tr.strips)==1 and tr.strips[0].frame_start<=t<tr.strips[0].frame_end]
    if len(tracks)!=1:
        raise ValueError('请把播放头放到一段已启用的独立动作内。')
    track=tracks[0]
    strip=track.strips[0]
    if strip.scale!=1. or strip.frame_end-strip.frame_start!=PERIOD or strip.repeat!=1.:
        raise ValueError('重算要求 120 帧一段，等速，无重复。')
    bases=json.loads(bpy.data.texts['Midolan · cloth guides.json'].as_string())
    kinetic=rig.get('kinetic_version')==15
    if kinetic:
        record=bases[track.name]
        names=CARRIERS
        rest=np.asarray(record['base'])
        capture=Coupled(rig,record['route'])
    else:
        names=NAMES
        rest=np.zeros((PERIOD+1,len(NAMES),3))
        rest[:,:len(HEM)]=bases[track.name]
        capture=Take(rig)
    bones=rig.pose.bones
    old=strip.action
    sub=s.frame_subframe
    try:
        for i in range(PERIOD+1):
            s.frame_set(int(strip.frame_start)+i)
            capture.read(i)
            # Remove any previous solve in the *edited* parent frame.
            # Reading the uncorrected guides avoids cumulative deflection.
            if kinetic:
                capture.unbake(i,rest[i])
                continue
            previous=np.array([bones[n].location[:] for n in HEM])-rest[i,:len(HEM)]
            axes=capture.parent[i,0]@np.linalg.inv(capture.inverse[:len(HEM)])
            shift=np.einsum('nij,nj->ni',axes,previous).reshape(3,8,3)
            capture.hem[i]-=shift/SCALE
        delta,_,_=capture.solve()
        delta[:,:len(HEM)]*=float(rig['Hem response'])
        delta[:,len(HEM):len(NAMES)]*=float(rig['Sleeve response'])
        if kinetic:
            delta[:,len(NAMES):]*=float(rig['Hair response'])
        action=old.copy()
        slot=action.slots[0]
        bag=action.layers[0].strips[0].channelbags[0]
        curves={(c.data_path,c.array_index):c for c in bag.fcurves}
        timeline=np.arange(1.,PERIOD+2)
        for j,name in enumerate(names):
            for axis in range(3):
                curve=curves[bones[name].path_from_id('location'),axis]
                values=rest[:,j,axis]+delta[:,j,axis]
                if len(curve.keyframe_points)!=PERIOD+1:
                    raise ValueError('请保持衣料辅助骨的原始采样点数：'+name)
                curve.keyframe_points.foreach_set('co',np.column_stack([timeline,values]).astype('f').ravel())
                curve.update()
        # Only link a completely populated result. The old take stays in
        # the action browser, so users can recover it after saving.
        old.use_fake_user=True
        strip.action=action
        strip.action_slot=slot
        print('Cloth solved:',track.name,action.name,PERIOD+1)
    finally:
        s.frame_set(t,subframe=sub)


if __name__=='__main__':
    recalculate()
