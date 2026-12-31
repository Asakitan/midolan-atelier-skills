"""Bake the six-bone project into fitted or kinetic editable actions.

blender -b neutral.blend -P perform.py -- bake plan.json output/midolan_v013.blend
blender -b neutral.blend -P perform.py -- refit plan.json output/midolan_v014.blend
blender -b neutral.blend -P perform.py -- kinetic plan.json output/midolan_v015.blend
blender -b neutral.blend -P perform.py -- atelier plan.json output/midolan_v016.blend
blender -b output/midolan_v013.blend -P perform.py -- export output/midolan_v013.glb
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sculpt
import cloth_dye
import full_rig
import pose_ik
import lens
from motion_plan import CLIPS, PERIOD, RATE
from stature import read_plan


def takes(rig):
    if rig.get('kinetic_version')==15:
        import kinetic15
        return kinetic15.TAKES
    return CLIPS


def sample(rig,ledger=None):
    """Sample before attaching the NLA, which would otherwise override posing."""
    names=list(rig.pose.bones.keys())
    poses=np.empty((len(takes(rig)),PERIOD+1,len(names),10),float)
    for i,clip in enumerate(takes(rig)):
        full_rig.reset(rig)
        if ledger is not None:
            if rig.get('kinetic_version')==15:
                import kinetic15, dynamics15 as cloth_motion
                patch=cloth_motion.Coupled(rig,kinetic15.route(clip))
            else:
                import cloth_motion
                patch=cloth_motion.Take(rig)
        for frame in range(PERIOD+1):
            full_rig.act(rig,clip,frame)
            if ledger is not None:
                patch.read(frame)
            for j,pb in enumerate(rig.pose.bones):
                q=pb.rotation_quaternion.normalized()
                dst=poses[i,frame,j]
                dst[:3]=pb.location
                dst[3:7]=q[:]
                if frame and poses[i,frame-1,j,3:7]@dst[3:7]<0.:
                    dst[3:7]*=-1.
                dst[7:]=pb.scale
        if ledger is not None:
            ledger[clip]=cloth_motion.record(clip,patch,poses[i],names)
        # A complete revolution has q(120) = -q(0). Compare like signs
        # but keep the continuous lift on S3 for the exported keys.
        end=poses[i,-1].copy()
        reverse=(end[:,3:7]*poses[i,0,:,3:7]).sum(1)<0
        end[reverse,3:7]*=-1.
        peak=np.max(np.abs(end-poses[i,0]))
        if peak>1.e-5 or not np.isfinite(poses[i]).all():
            raise ValueError(f'{clip}: discontinuous endpoints {peak}')
        # Use exact neutral channels at joins, not float drift from the IK.
        poses[i,[0,-1],:]=[0.,0.,0.,1.,0.,0.,0.,1.,1.,1.]
        poses[i,-1,reverse,3]=-1.
        print('SAMPLED',clip,'endpoint error',peak,flush=True)
    full_rig.reset(rig)
    return names,poses


def actions(scene,rig,ledger=None):
    names,data=sample(rig,ledger)
    stills=rig.get('atelier_edition')==16
    if stills:
        import pose_key16
        poses=pose_key16.sample(rig)
    if ledger is not None:
        if rig.get('kinetic_version')==15:
            import dynamics15 as cloth_motion
            carriers=cloth_motion.CARRIERS
        else:
            import cloth_motion
            carriers=cloth_motion.NAMES
        cloth_motion.embed(rig,ledger)
    ad=rig.animation_data_create()
    ad.use_nla=True
    channels=(('location',0,3),('rotation_quaternion',3,7),('scale',7,10))
    # If a joint moves in any take, explicitly restore its channels in all.
    # Unanimated armature guides need no flat F-curves in the editable file.
    spans=np.ptp(data,axis=(0,1))
    ticks=np.arange(1.,PERIOD+2)
    for i,clip in enumerate(takes(rig)):
        subframes={}
        if rig.get('kinetic_version')==15:
            import stance15
            subframes=stance15.curves(rig,clip,names,data[i])
        action=bpy.data.actions.new(clip)
        slot=action.slots.new(id_type='OBJECT',name=rig.name)
        bag=action.layers.new('Performance').strips.new(type='KEYFRAME').channelbags.new(slot)
        for j,name in enumerate(names):
            for key,lo,hi in channels:
                dynamic=ledger is not None and key=='location' and name in carriers
                if not dynamic and spans[j,lo:hi].max()<1.e-7:
                    continue
                path=rig.pose.bones[name].path_from_id(key)
                for k in range(lo,hi):
                    values=data[i,:,j,k]
                    curve=bag.fcurves.new(path,index=k-lo,group_name=name)
                    points=curve.keyframe_points
                    if (name,key) in subframes:
                        x,dense=subframes[name,key]
                        co=np.column_stack((x,dense[:,k-lo]))
                    elif not dynamic and np.ptp(values)<1.e-8:
                        co=np.array([[ticks[0],values[0]],[ticks[-1],values[-1]]])
                    else:
                        co=np.column_stack((ticks,values))
                    points.add(len(co))
                    points.foreach_set('co',co.astype('f').ravel())
                    for p in points:
                        p.interpolation='LINEAR'
                    curve.update()
        track=ad.nla_tracks.new()
        track.name=clip
        t=i*PERIOD+1
        strip=track.strips.new(clip,t,action)
        strip.action_slot=slot
        strip.blend_type='REPLACE'
        strip.extrapolation='NOTHING'
        scene.timeline_markers.new(clip,frame=t)
    if stills:
        pose_key16.bind(scene,rig,poses)
    scene.render.fps=RATE
    scene.render.fps_base=1.
    scene.frame_start=1
    scene.frame_end=len(takes(rig))*PERIOD
    scene.frame_set(1)


def prepare_editors(scene,rig):
    from mathutils import Matrix
    from master import M, frame
    # One undisturbed playback window and an existing two-view Animation
    # workspace. No operator that depends on a foreground window is needed.
    for obj in scene.objects:
        obj.hide_select=False
    for collection in bpy.data.collections:
        collection.hide_select=False
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':
                continue
            edit=screen.name=='Animation' and area.width>700
            space=area.spaces.active
            space.overlay.show_overlays=True
            space.overlay.show_extras=True
            if screen.name not in ('Layout','Animation'):
                continue
            space.overlay.show_bones=edit
            space.overlay.show_floor=edit
            space.overlay.show_ortho_grid=edit
            space.overlay.show_cursor=edit
            space.overlay.show_axis_x=edit
            space.overlay.show_axis_y=edit
            space.overlay.show_axis_z=edit
            space.overlay.show_relationship_lines=False
            space.shading.type='SOLID'
            space.shading.color_type='TEXTURE'
            space.shading.light='FLAT'
            view=space.region_3d
            x,y,z=(lens.AXES@frame(M.band(-38. if edit else -12.,0.,0.)).T).T
            view.view_rotation=Matrix(np.column_stack((x,-y,z))).to_quaternion()
            view.view_location=(0.,0.,.84)
            view.view_distance=2.32
            view.view_perspective='ORTHO'
    # Frame the plate at a slight angle so GazeTarget sits beside the head
    # rather than on the nose when Extras are displayed.
    scene.camera.data.display_size=.085
    rig.data.bones.active=rig.data.bones['Hand.L']
    scene.sync_mode='FRAME_DROP'
    guide=bpy.data.texts.new('米多岚 · 动作与控制.txt')
    synopsis="""米多岚 ｜ 四个独立动作
布局工作区按空格顺播，全身 30 帧/秒，1–480。动作接缝共用下一段的中性起始帧。
1–120  Idle  呼吸与回望        121–240  Wave   右手挥动
241–360  Peace  左手比耶与眨眼   361–480  Step   移重心、点趾、提步、致意

切换 Animation 工作区，右侧视图显示骨骼。选 ArmGuide，Ctrl+Tab 进入姿态模式。
左右以角色自身为准。以 Index.02.L 为例：左手食指中间一节。
近、中、末三节独立，局部 +X 屈曲，第一节局部 Z 展指。
可在非线性动画编辑器选一条轨进入调整模式。要从中性重新摆姿，先静音四条原轨道。
01–06 是身体、手、腿和眼睛。07–10 为头发、裙摆、肩披与袖肘、睑缘辅助组，默认收起。
GazeTarget 的 Follow 从 0 到 1 可改为注视目标；0 播放原本眼神。

局部 IK 微调：大纲打开 Pose IK 眼睛；在 ArmGuide 自定义属性把对应 IK_Arm.L、
IK_Arm.R、IK_Leg.L 或 IK_Leg.R 从 0 调到 1。物体模式 G 移动方框腕踝目标，
球形极点控制肘膝朝向，选目标和极点 Alt+G 取消偏移。目标随原动作，不是地面锁定。
原轨已烘焙衣发纠形。大幅度重摆须复算辅助骨和检验衣物，未使用实时布料解算。
"""
    kinetic=rig.get('kinetic_version')==15
    if kinetic:
        synopsis=synopsis.replace('四个独立','七个独立').replace('1–480。','1–840。').replace('四条原','七条原')
        synopsis=synopsis.replace('切换 Animation','''481–600  Walk   走路    601–720  Run   跑步    721–840  Turn   转身
走、跑随行原地播放，转身由 Root 真转一圈。里程与支撑帧在 Midolan · cloth guides.json。
切换 Animation''')
    if rig.get('atelier_edition')==16:
        guide.write('v016 · 银发与墨衣\n按原画调整站姿双臂、裙弧、发束和眼神。\n常规播放区间外：在当前帧输入 842 看 I00 拢手，844 看 I04 侧首。\n两张定格各占一个帧间隔，存为姿势资产。I00 另有同名白睑形态键。\n大纲视图展开「米多岚 · 立绘镜位」，选相应镜头，Ctrl+小键盘 0 设为场景相机。\n透明画布：I00 为 2496 × 3648，I04 为 3111 × 4548；相机自定义属性里也可查看画幅与帧。\n每个轮廓的笔压保存在 Contour 顶点组，关闭 Outline 不会影响蒙皮。\n\n')
    guide.write(synopsis)
    if rig.get('tailor_cloth'):
        guide.write(('\n衣料与头发' if kinetic else '\nv014 · 已计算衣料')+"""
裙摆三层八向；袖口每侧两层八向，白袖第一圈缝到前臂。
08 Skirt、09 Cape and sleeves 中的 SkirtUpper / Mid / Hem 及 CuffMid / Edge
位置通道已带重力、惯性和回摆。修改前请备份需保留的动作，再进入 NLA 调整。
离线预览的布料开关用于比对驱动姿态与模拟结果。无需外接缓存。
更改动作后，退出 NLA 调整模式，停在该片段。脚本工作区的文本编辑器选择
“米多岚 · 重算衣料.py”，手动运行。只重算当前段并将旧段保存在动作列表中。
Hem response / Sleeve response 在运行时读取，0 移除跟动、1 恢复原强度。
保留每段 120 帧、30 fps、衣料辅助采样点和中性接缝；自定义动作须另查穿模。
""")
        if kinetic:
            guide.write('07 Hair：后发四段、左右外卷各两段、两鬓各一段，Hair response 用于重算发束。\n走跑转身有 1/8 帧落足补键。转身最后一帧的根骨四元数与起始反号，空间姿态一致。\n')


def save(scene,rig,out,*,refit=None):
    """Make the four companion maps independent of previous release folders."""
    folder=out.parent/'textures'/out.stem
    if out.exists() or folder.exists() or out.suffix.lower()!='.blend':
        raise FileExistsError(f'Choose a new version: {out}')
    version=out.stem.split('_')[-1]
    maps=[im for im in bpy.data.images if im.name.startswith('Midolan_')]
    if len(maps)!=4 or any(not im.packed_file for im in maps):
        raise ValueError('Expected the four embedded standing maps')
    folder.mkdir(parents=True)
    finish=None
    if refit is not None:
        import surface14
        def finish(pixels):
            surface14.paint(scene,refit,pixels)
    count=cloth_dye.dress(scene.objects['Sleeves'],folder/'Midolan_BaseColor.png',finish=finish)
    print('SLEEVE DYE',count,'texels')
    if rig.get('atelier_edition')==16:
        import matte16
        matte16.pack_map(folder/'Midolan_Roughness.png')
    for im in bpy.data.images:
        if not im.name.startswith('Midolan_'):
            continue
        dst=folder/(im.name+'.png')
        if im.name!='Midolan_BaseColor':
            dst.write_bytes(im.packed_file.data)
        relative='//'+dst.relative_to(out.parent).as_posix()
        im.filepath_raw=relative
        im.packed_files[0].filepath=relative
    for col in scene.collection.children:
        if col.name.startswith('Midolan · '):
            col.name='Midolan · '+version
    prepare_editors(scene,rig)
    rig.show_in_front=True
    rig.data.display_type='STICK'
    lens.settings(final=True)
    if rig.get('atelier_edition')==16:
        import cutout16
        lens.camera((0.,0.,0.),region=((0.,0.,437.),584.,974.),pixels=1948)
        cutout16.install(scene)
    else:
        lens.camera((0.,0.,0.),region=((0.,0.,417.),552.,930.),pixels=1800)
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.objects.active=rig
    bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True,relative_remap=False)
    skel=full_rig.skeleton(rig,version)
    (out.parent/(out.stem+'_rig.json')).write_text(json.dumps(skel,indent=2)+'\n',encoding='utf8')
    print('PERFORMANCE',out,len(skel['bones']),'bones',scene.frame_end,'frames')


def export(scene,rig,out):
    """Rebase each track on frame 1 only in the disposable export process."""
    if out.suffix.lower()!='.glb' or out.exists():
        raise FileExistsError(out)
    pose_ik.strip_for_export(rig)
    bpy.ops.object.select_all(action='DESELECT')
    ad=rig.animation_data
    ad.action=None
    stills=rig.get('atelier_edition')==16
    if stills:
        import pose_key16
        pose_key16.prepare(scene)
    for track in ad.nla_tracks:
        track.mute=True
        if stills and track.name in pose_key16.cel16.CELS:
            pose_key16.rebase(track.strips[0])
            continue
        strip=track.strips[0]
        strip.frame_start=1.
        strip.frame_end=PERIOD+1.
        strip.scale=1.
        strip.repeat=1.
    scene.frame_end=PERIOD+1
    rig.data.pose_position='POSE'
    full_rig.reset(rig)
    scene.frame_set(1)
    for eye in full_rig.EYES.values():
        pb=rig.pose.bones[eye]
        con=pb.constraints['Common target']
        con.driver_remove('influence')
        pb.constraints.remove(con)
    mat=bpy.data.materials['Midolan_PBR']
    for ob in scene.objects:
        if ob.type!='MESH':
            continue
        if ob.name=='Head':
            x,y,z=ob['cranium_origin_m']
            ob['cranium_origin_m']=[x,z,-y]
        if ob.name in full_rig.EYES:
            ob['neutral_axis']=[0.,0.,1.]
        if rig.get('atelier_edition')==16:
            import contour16
            contour16.export_ink(ob)
        for mod in list(ob.modifiers):
            if mod.type!='ARMATURE':
                ob.modifiers.remove(mod)
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        ob.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.context.view_layer.update()
    out.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(out),export_format='GLB',
         use_selection=True,export_yup=True,export_extras=True,export_apply=False,
         export_attributes=rig.get('atelier_edition')==16,
         export_materials='EXPORT',export_skins=True,export_cameras=False,export_lights=False,
         export_current_frame=False,export_animations=True,export_animation_mode='NLA_TRACKS',
         export_frame_range=True,export_frame_step=1,export_anim_slide_to_zero=True,
         export_force_sampling=True,export_sampling_interpolation_fallback='LINEAR',
         export_optimize_animation_size=False,export_optimize_animation_keep_anim_armature=True,
         export_rest_position_armature=True,export_reset_pose_bones=True,
         export_anim_single_armature=False)
    if rig.get('kinetic_version')==15:
        import stance15
        stance15.preserve(rig,out)
    print('EXPORTED',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('bake','refit','kinetic','atelier','export'))
    parser.add_argument('path',type=Path)
    parser.add_argument('out',type=Path,nargs='?')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    if args.task in ('bake','refit','kinetic','atelier'):
        if not args.out:
            parser.error('Provide the standing plan and a new Blender path')
        plan=read_plan(args.path)
        if args.task=='refit':
            import refit14
            plan=refit14.fit(scene,plan)
        elif args.task=='kinetic':
            import refit15
            plan=refit15.fit(scene,plan)
        elif args.task=='atelier':
            import refit16
            plan=refit16.fit(scene,plan)
        fitted=full_rig.build(plan)
        ledger={} if args.task!='bake' else None
        actions(scene,fitted,ledger)
        pose_ik.install(fitted)
        save(scene,fitted,args.out.resolve(),refit=plan if args.task!='bake' else None)
        if ledger is not None:
            if args.task in ('kinetic','atelier'):
                import dynamics15 as cloth_motion
            else:
                import cloth_motion
            cloth_motion.store(args.out.resolve(),ledger)
    else:
        export(scene,scene.objects['ArmGuide'],args.path.resolve())
