"""A small, editable Blender rig for the two dressed arms, in final metres."""
import bpy
import numpy as np
from mathutils import Vector

from arm_plan import JOINTS, SEGMENTS
from lowpoly import SCALE
from master import ease


def _weights(ob,rig):
    # Distances along the incoming bone, not vertical UV coordinates. Both
    # copies of the entire 40-point stitch are rigidly on the forearm.
    points=np.array([v.co[:] for v in ob.data.vertices])/SCALE
    for sign,side in ((1,'L'),(-1,'R')):
        ids=np.flatnonzero(points[:,0]*sign>0.)
        p=points[ids]*[sign,1.,1.]
        if ob.name=='Cuffs':
            group=ob.vertex_groups.new(name='Forearm.'+side)
            group.add(ids.tolist(),1.,'REPLACE')
            continue
        i,span=(1,22.) if ob.name=='Sleeves' else (2,10.)
        axis=JOINTS[i]-JOINTS[i-1]
        d=(p-JOINTS[i])@(axis/np.linalg.norm(axis))
        w=ease(d,-span,span)
        for name,values in ((SEGMENTS[i-1],1.-w),(SEGMENTS[i],w)):
            group=ob.vertex_groups.new(name=name+'.'+side)
            for index,weight in zip(ids,values):
                if weight>0.:
                    group.add([int(index)],float(weight),'REPLACE')
    ob.parent=rig
    mod=ob.modifiers.new('ArmGuide','ARMATURE')
    mod.object=rig
    # Deform the real surface before producing the optional render hull.
    ob.modifiers.move(len(ob.modifiers)-1,0)


def install(collection):
    data=bpy.data.armatures.new('ArmGuide')
    rig=bpy.data.objects.new('ArmGuide',data)
    collection.objects.link(rig)
    rig.show_in_front=True
    data.display_type='STICK'
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for sign,side in ((1,'L'),(-1,'R')):
        joints=JOINTS*[sign,1.,1.]*SCALE
        previous=None
        for i,name in enumerate(SEGMENTS):
            bone=data.edit_bones.new(name+'.'+side)
            bone.head,bone.tail=map(Vector,joints[i:i+2])
            if previous is not None:
                bone.parent=previous
                bone.use_connect=True
            # Local Z swings the forearm tangentially around the skirt.
            # Axes are pseudovectors under the left/right reflection.
            normal=(-JOINTS[2,0],-sign*JOINTS[2,1],0.) if i<2 else (-1.,0.,0.)
            up=Vector(normal)
            axis=(bone.tail-bone.head).normalized()
            bone.align_roll((up-up.dot(axis)*axis).normalized())
            previous=bone
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in rig.pose.bones:
        b.rotation_mode='XYZ'
    for name in ('Sleeves','Cuffs','Hands'):
        _weights(bpy.data.objects[name],rig)
    bpy.context.view_layer.update()
    return rig
