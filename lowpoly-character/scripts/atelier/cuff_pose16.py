"""Static pressure cut for the paired I00 / I04 holds (standing grids, +Z up)."""
import numpy as np
import hold_cuff16


def local_offsets(delta, axes):
    """Metre translations in cloth_motion.BANDS order. Axes are 32 current
    parent deformation matrices times each carrier bind basis, 3x3 only.
    """
    a = np.asarray(axes,dtype=float).reshape(32,3,3)
    rhs = np.asarray(delta)[:,1:].reshape(32,3,1)
    return .002*np.linalg.solve(a,rhs)[...,0]


def assign(rig,name):
    """Reconstruct the fold on the posed sleeve seams, not the rest wrists."""
    import bpy
    from mathutils import Vector
    from cuff_cage import _controls
    from lowpoly import SCALE

    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    ob=bpy.context.scene.objects['Cuffs'].evaluated_get(graph)
    xyz=np.empty((len(ob.data.vertices),3),'f')
    ob.data.vertices.foreach_get('co',xyz.ravel())
    d=hold_cuff16.solve(name,xyz.astype(float)/SCALE)
    bones=[rig.pose.bones[k] for s in ('L','R') for k,*_ in _controls(s)]
    axes=np.array([np.asarray(pb.matrix.to_3x3()) for pb in bones])
    for bone,delta in zip(bones,local_offsets(d,axes)):
        bone.location+=Vector(delta)
    fit_sleeve(rig,name)


def fit_sleeve(rig,name):
    """Apply once, after shoulder and cuff solves in the static drawing branch."""
    if name not in ('I00','I04'):
        return
    from mathutils import Vector
    from sleeve_rig import _groups
    from lowpoly import SCALE
    bones=rig.pose.bones
    chest=bones['Chest']
    frame=(chest.matrix@chest.bone.matrix_local.inverted()).to_3x3()
    courses=hold_cuff16.PRESS if name=='I00' else hold_cuff16.PRESS_I04
    for i,side in enumerate(('L','R')):
        for station,row in enumerate(courses,5):
            delta=frame@(Vector(((1-2*i)*row[i],row[2],0.))*SCALE)
            for bone,_,_ in _groups(station,side):
                pb=bones[bone]
                parent=pb.parent
                basis=parent.matrix@parent.bone.matrix_local.inverted()@pb.bone.matrix_local
                pb.location+=basis.to_3x3().inverted()@delta
                pb.scale.x*=row[3+i]
                if name=='I04':
                    pb.scale.z*=row[3+i]
