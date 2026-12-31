"""Extend a standing ArmGuide in memory. No scene reconstruction or mesh edits."""
from math import radians

import bpy
from mathutils import Matrix, Vector

import blink_rig
import cape_rig
import finger_rig
import gusset_rig
import hair_rig
import leg_rig
import motion_plan
import rig_handles
import shoulder_rig
import skirt_rig
import sleeve_rig
from lowpoly import SCALE
from master import ease

MODULES=(finger_rig,leg_rig,sleeve_rig,skirt_rig,hair_rig,blink_rig,cape_rig,gusset_rig)
EYES={'EyeRight':'Eye.L','EyeLeft':'Eye.R'}  # Named by screen side in the original.
SIDES=(('L',1.),('R',-1.))


def _bone(bones,name,a,b,parent,connect=False):
    bone=bones.new(name)
    bone.head=Vector(a)*SCALE
    bone.tail=Vector(b)*SCALE
    if parent:
        bone.parent=bones[parent]
        bone.use_connect=connect
    return bone


def _eyes(rig):
    # Keep the baked corneal meridian on the original rigid mesh. Only the
    # extra gaze component is constrained, in the new head-relative basis.
    target=bpy.data.objects['GazeTarget']
    target['Follow']=0.
    for key,name in EYES.items():
        ob=bpy.data.objects[key]
        pivot=ob.parent
        world=ob.matrix_world.copy()
        ob.parent=rig
        ob.parent_type='BONE'
        ob.parent_bone=name
        ob.matrix_parent_inverse=Matrix.Identity(4)
        ob.matrix_world=world
        bpy.data.objects.remove(pivot,do_unlink=True)
        control=rig.pose.bones[name]
        track=control.constraints.new('DAMPED_TRACK')
        track.name='Common target'
        track.track_axis='TRACK_NEGATIVE_Y'
        track.target=target
        track.influence=0.
        driver=track.driver_add('influence').driver
        driver.type='AVERAGE'
        var=driver.variables.new()
        var.name='follow'
        var.type='SINGLE_PROP'
        var.targets[0].id=target
        var.targets[0].data_path='["Follow"]'
        limit=control.constraints.new('LIMIT_ROTATION')
        limit.name='Eye travel'
        limit.owner_space='LOCAL'
        for axis,angle in zip('xyz',(11.,0.,18.)):
            setattr(limit,'use_limit_'+axis,True)
            setattr(limit,'min_'+axis,-radians(angle))
            setattr(limit,'max_'+axis,radians(angle))
    bpy.context.view_layer.update()


def _groups(rig):
    """Bone collections keep FK handles separate from the corrective cage."""
    labels=['01 Body','02 Arms','03 Left fingers','04 Right fingers','05 Legs',
            '06 Gaze','07 Hair','08 Skirt','09 Cape and sleeves','10 Eyelids']
    tabs=[rig.data.collections.new(label) for label in labels]
    for bone in rig.data.bones:
        root=bone.name.split('.')[0]
        if root in motion_plan.CORE:
            i=0
        elif root=='Breath':
            i=0
        elif root in finger_rig.DIGITS:
            i=2 if bone.name.endswith('.L') else 3
        elif root in leg_rig.LINKS or root=='Hip':
            i=4
        elif root=='Eye':
            i=5
        elif root.startswith('Hair'):
            i=6
        elif root.startswith('Skirt'):
            i=7
        elif root.startswith(('Sleeve','Cape','Cuff')):
            i=8
        elif root.startswith('Lid'):
            i=9
        else:
            i=1
        tabs[i].assign(bone)
        for group in list(bone.collections):
            if group!=tabs[i]:
                group.unassign(bone)
        bone.color.palette=('THEME04','THEME03','THEME09','THEME02','THEME03',
                            'THEME05','THEME08','THEME06','THEME13','THEME10')[i]
    for tab in tabs[6:]:
        tab.is_visible=False
    for group in list(rig.data.collections):
        if not group.bones and group not in tabs:
            rig.data.collections.remove(group)


def _trunk(rig):
    def rigid(name,carrier):
        obj=bpy.data.objects[name]
        group=obj.vertex_groups.new(name=carrier)
        group.add(list(range(len(obj.data.vertices))),1.,'REPLACE')

    for name in ('Head','Horns','Ears','Lashes'):
        rigid(name,'Head')
    for name in ('Jabot','Collar'):
        rigid(name,'Chest')
    for name,carriers,low,high in (
            ('Torso',('Spine','Chest'),585.,632.),
            ('Placket',('Spine','Chest'),585.,632.),
            ('Neck',('Neck','Head'),676.,697.)):
        obj=bpy.data.objects[name]
        a,b=(obj.vertex_groups.new(name=k) for k in carriers)
        ribs=obj.vertex_groups.new(name='Breath') if name!='Neck' else None
        collar=(obj.vertex_groups.new(name='Chest')
                if name=='Neck' and rig.get('atelier_edition')==16 else None)
        for v in obj.data.vertices:
            z=v.co.z/SCALE
            k=float(ease(z,low,high))
            # The white pleats and button centres move with the same shirt
            # field. Fade to zero at the fitted belt and the fixed collar.
            rise=float(ease(z,578.,604.)*ease(z,646.,624.)) if ribs else 0.
            # Keep the throat inside the collar stand during the I04 tilt.
            # Release to the neck, then the head, above the engraved band.
            turn=float(ease(z,673.,702.)) if collar else 1.
            if turn<1.:
                collar.add([v.index],1.-turn,'REPLACE')
            if k<1. and turn>0.:
                a.add([v.index],(1.-k)*turn,'REPLACE')
            k*=turn
            if k>0.:
                b.add([v.index],k*(1.-rise),'REPLACE')
                if rise>0.:
                    ribs.add([v.index],k*rise,'REPLACE')


def _bind(ob,rig):
    if ob.name in EYES:
        return
    ob.parent=rig
    mod=ob.modifiers.get('ArmGuide') or ob.modifiers.new('ArmGuide','ARMATURE')
    mod.object=rig
    mod.use_deform_preserve_volume=False
    ob.modifiers.move(ob.modifiers.find(mod.name),0)
    deform={g.index for g in ob.vertex_groups if g.name in rig.data.bones}
    for vert in ob.data.vertices:
        w=[g.weight for g in vert.groups if g.group in deform and g.weight>0.]
        if len(w)>4 or abs(sum(w)-1.)>2.e-6:
            raise ValueError(f'Inspect {ob.name} vertex {vert.index}: {w}')


def build(plan):
    scene=bpy.context.scene
    rig=scene.objects['ArmGuide']
    if len(rig.data.bones)!=6 or rig.animation_data:
        raise ValueError('Open the original standing six-bone project, not a posed copy')
    bpy.context.view_layer.update()
    modules=MODULES
    if plan.get('tailor_cloth'):
        import cuff_cage
        modules+= (cuff_cage,)
        rig['tailor_cloth']=True
        rig['portrait_scale']=plan['pattern']['scale']
        if plan.get('kinetic_version'):
            rig['kinetic_version']=plan['kinetic_version']
        if plan.get('atelier_edition')==16:
            from hymme16 import HEAD_SCALE
            rig['atelier_edition']=16
            rig['portrait_scale']=HEAD_SCALE
    eyes={n:scene.objects[k].matrix_world.translation.copy() for k,n in EYES.items()}
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    bones=rig.data.edit_bones
    if plan.get('tailor_cloth'):
        import refit14
        refit14.hang(bones,plan)
    for name,(a,b,parent) in motion_plan.CORE.items():
        _bone(bones,name,a,b,parent,connect=parent not in (None,'Root'))
    _bone(bones,'Breath',(0.,-16.,582.),(0.,-16.,622.),'Chest')
    for side,sign in SIDES:
        upper=bones['UpperArm.'+side]
        clav=_bone(bones,'Clavicle.'+side,(sign*10.,1.,652.),upper.head/SCALE,'Chest')
        upper.parent=clav
        upper.use_connect=True
        eye='Eye.'+side
        origin=eyes[eye]/SCALE
        _bone(bones,eye,origin,origin+Vector((0.,10.,0.)),'Head').roll=0.
    for module in modules:
        module.build(rig,plan)
    shoulder_rig.build(rig,plan)
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in rig.pose.bones:
        pb.rotation_mode='QUATERNION'
        pb.bone['stage_length_m']=pb.bone.length
    rig['stage_lengths']={b.name:float(b.length) for b in rig.data.bones}
    rig['source']='Midolan · fitted standing control cage'
    if 'glove_profile' in plan:
        rig['glove_profile']=plan['glove_profile']
    _groups(rig)
    rig_handles.assign(rig)
    _eyes(rig)
    _trunk(rig)
    for module in modules:
        module.weights(rig,plan)
    shoulder_rig.weights(rig)
    for ob in scene.objects:
        if ob.type=='MESH':
            _bind(ob,rig)
    bpy.context.view_layer.update()
    for k,name in EYES.items():
        if (scene.objects[k].matrix_world.translation-eyes[name]).length>1.e-6:
            raise ValueError(f'{name} lost its centre')
    return rig


def reset(rig):
    if rig.get('atelier_edition')==16:
        bpy.data.objects['Lashes'].data.shape_keys.key_blocks['I00'].value=0.
    for bone in rig.pose.bones:
        bone.matrix_basis=Matrix.Identity(4)
    bpy.context.view_layer.update()


def act(rig,name,f):
    """Apply one analytic pose without reading values from a preceding frame."""
    bones=rig.pose.bones
    kinetic=rig.get('kinetic_version')==15
    drawing=rig.get('atelier_edition')==16 and name in ('I00','I04')
    moving=kinetic and not drawing and name not in motion_plan.CLIPS
    if drawing:
        import cel16
        pose=cel16.pose(name)
        bpy.data.objects['Lashes'].data.shape_keys.key_blocks['I00'].value=float(name=='I00')
        stride,world,beat=pose['s'],pose['world'],pose['a']
        hands=dict(zip(('L','R'),cel16.GRIP[name]))
    elif moving:
        import kinetic15
        pose=kinetic15.frame(name,f)
        stride=pose['s']
        world=pose['world']
        beat={**pose['a'],'p':stride['p']}
        hands={k:(*arm[-2:],beat['opposition'][k]) for k,arm in beat['arms'].items()}
    else:
        world,beat,hands=motion_plan.key(name,f)
        if rig.get('tailor_cloth'):
            import refit14
            refit14.retarget(world,name,f)
    gaze,blink=beat['gaze'],beat['blink']
    if rig.get('atelier_edition')==16 and not drawing:
        import carriage16, life16
        carriage16.pose(name,f,world)
        gaze,blink=life16.expression(name,f,world['Head'][:3,:3],gaze)
    for key,m in world.items():
        pb=bones[key]
        parent=pb.parent
        rotation=m[:3,:3]
        if parent:
            rotation=world[parent.name][:3,:3].T@rotation
        basis=pb.bone.matrix_local.to_quaternion()
        pb.rotation_quaternion=(basis.inverted() @ Matrix(rotation).to_quaternion() @ basis).normalized()
        if key=='Pelvis':
            pb.location=basis.inverted() @ (Vector(beat['p'])*SCALE)
    yaw,pitch=gaze
    for side,_ in SIDES:
        bones['Eye.'+side].rotation_quaternion=Matrix(motion_plan.rxyz(pitch,0.,yaw)).to_quaternion()
        finger_rig.pose(rig,side,*hands[side])
    if rig.get('glove_profile')=='vaulted':
        import refit14
        refit14.gesture(rig,name,f)
    pulse=beat['breath']
    ribs=bones['Breath']
    ribs.location=ribs.bone.matrix_local.to_quaternion().inverted() @ (Vector((0.,-.75,.72))*SCALE*pulse)
    ribs.scale=(1.+.007*pulse,1.+.009*pulse,1.+.019*pulse)
    blink_rig.perform(rig,name,f,blink)
    if moving or drawing:
        if drawing:
            for tier,row in zip(('SkirtUpper','SkirtMid','SkirtHem'),cel16.flare(name)):
                for (sector,_,_),d in zip(skirt_rig._SECTORS,row):
                    pb=bones[tier+'.'+sector]
                    pb.location=pb.bone.matrix_local.to_quaternion().inverted()@(Vector(d)*SCALE)
        else:
            skirt_rig.stride(rig,name,f,pose)
        bpy.context.view_layer.update()
        for i,(side,_) in enumerate(SIDES):
            knee=pose['knees'][i] if drawing else None
            leg_rig.pose(rig,side,*stride['feet'][side][:3],knee=knee)
    else:
        skirt_rig.perform(rig,name,f,*beat['skirt'])
        bpy.context.view_layer.update()
        leg_rig.pose(rig,'L',beat['foot'],beat['pitch'])
        leg_rig.pose(rig,'R')
    sleeve_rig.pose(rig)
    shoulder_rig.pose(rig)
    cape_rig.pose(rig)
    gusset_rig.pose(rig)
    if kinetic:
        # Body-relative clearance only. The world-space solver supplies
        # inertia and drag; do not also apply the legacy delayed hair motion.
        hair_rig.pose(rig)
        if drawing:
            import cuff_pose16
            for key,dx in zip(('HairSweep.R','HairTip.R'),cel16.SWEEP[name]):
                pb=bones[key]
                pb.location+=pb.bone.matrix_local.to_quaternion().inverted() @ Vector((dx*SCALE,0.,0.))
            cuff_pose16.assign(rig,name)
        if moving and stride['heading']:
            root=bones['Root']
            basis=root.bone.matrix_local.to_quaternion()
            spin=Matrix.Rotation(radians(stride['heading']),3,'Z').to_quaternion()
            root.rotation_quaternion=(basis.inverted() @ spin @ basis).normalized()
    else:
        hair_rig.perform(rig,name,f,*beat['hair'])
    bpy.context.view_layer.update()


def skeleton(rig,version):
    return dict(version=version, units='sheet, 2 mm per grid, X right Y back Z up',
                bones=[dict(name=b.name,parent=b.parent.name if b.parent else None,
                            head=list(b.head_local/SCALE),tail=list(b.tail_local/SCALE))
                       for b in rig.data.bones])
