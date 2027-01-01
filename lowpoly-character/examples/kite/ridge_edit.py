"""Make an editable Aster J or B from the unchanged full Aster .blend.

Translate all shape keys equally. Anchor the original UV, pen pressure,
controllers and camera. Preserve the original GLB diagonals on export.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import bpy
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from studio import AXIS,pen,export_rig
from charbuild.ink import silhouette
from cage import head


def vertices(items):
    a=np.empty((len(items),3),np.float32)
    items.foreach_get('co',a.ravel())
    return a


def normals(mesh):
    return np.asarray([v.normal[:] for v in mesh.vertices])@AXIS


def splits(mesh):
    mesh.calc_loop_triangles()
    result=[[] for _ in mesh.polygons]
    for triangle in mesh.loop_triangles:
        result[triangle.polygon_index].append(tuple(sorted(triangle.vertices)))
    return [sorted(row) for row in result]


def check_diagonals(mesh,original):
    """A diagonal switch is a topology change, not a transverse correction."""
    current=splits(mesh)
    changed=[i for i,(a,b) in enumerate(zip(original,current,strict=True)) if a!=b]
    if changed:
        raise ValueError(f'Pin the same diagonals on both exports: {mesh.name}, {changed[:10]}')
    return changed


def edit(scene,plan):
    old=deepcopy(plan)
    cheek='cheek_revision' in old['design']
    old['design'].pop('cheek_revision' if cheek else 'ridge_field')
    layout={}
    base,f,_,_,_=head(old)
    target=head(plan,layout=layout)[0]
    unit=plan['meters_per_unit']
    face=scene.objects['Face']
    shell=scene.objects['Stroke.Face']
    me=face.data
    refs={ob.name:splits(ob.data) for ob in (face,shell)}
    if len(me.vertices)!=len(base) or np.max(abs(vertices(me.vertices)@AXIS/unit-base))>.0002:
        raise ValueError('Not the expected unmodified Aster')
    # Preserve pressure even if the source is the earlier oblique variant.
    chart=deepcopy(old)
    chart['design'].pop('ridge_field',None)
    width,pressure,_=pen('Face',head(chart)[0] if cheek else base,None)
    start,_,ix,_=silhouette(base,f,normals(me),width,pressure)
    stored=vertices(shell.data.vertices)@AXIS/unit
    if start.shape!=stored.shape or np.max(abs(start-stored))>.0002:
        raise ValueError('Original outline or bind normals changed')
    delta=target-base
    if np.any(delta[:,1:]!=0.) or not np.any(delta[:,0]):
        raise ValueError('Expected isolated X changes')
    step=(delta[:,0]*unit).astype(np.float32)
    layers=[me.vertices]+[key.data for key in me.shape_keys.key_blocks]
    before=[vertices(obj) for obj in layers]
    for obj,pts in zip(layers,before):
        pts[:,0]+=step
        obj.foreach_set('co',pts.ravel())
    me.update()
    bpy.context.view_layer.update()
    goal,_,used,_=silhouette(target,f,normals(me),width,pressure)
    if not np.array_equal(used,ix):
        raise ValueError('Pen shell selection changed')
    new=vertices(shell.data.vertices)
    changed=np.max(abs(goal-start),axis=1)>1.e-9
    new[changed]=(goal[changed]@AXIS.T)*unit
    shell.data.vertices.foreach_set('co',new.ravel())
    shell.data.update()
    if cheek:
        for tag,side in (('L',1),('R',-1)):
            active=np.flatnonzero((abs(delta[:,0])>1.e-7)&(base[:,0]*side>0))
            face.vertex_groups.new(name='Edit.Taper.'+tag).add(active.tolist(),1.,'REPLACE')
        return refs
    # Name connected meridians on the working quads. These groups are not bones.
    q=layout['rings'][:,0,1]/layout['rings'][0,0,1]
    for label,j in (('Front',36),('Jaw',58),('Cheek',20)):
        for side,sign in (('L',1),('R',-1)):
            ids=layout['ids'][(q>=0.)&(q<=.982),j*sign]
            ids=ids[ids>=0]
            face.vertex_groups.new(name=f'Edit.{label}.{side}').add(ids.tolist(),1.,'REPLACE')
    return refs


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('candidate',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    if not bpy.app.background or not bpy.data.filepath or scene.frame_end!=97:
        cli.error('Open the original Aster file only in background Blender')
    plan=json.loads(args.candidate.read_text(encoding='utf-8-sig'))
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    scene.frame_set(1)
    original=edit(scene,plan)
    scene.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    rig=scene.objects['Kite']
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'Kite.blend'),relative_remap=False)
    changes={k:check_diagonals(scene.objects[k].data,val) for k,val in original.items()}
    for ob in scene.objects:
        if ob.type=='MESH':
            ob.select_set(True)
    export_rig(out/'Kite.glb')
    for name,data in [('plan',plan),('locked-diagonals',changes)]:
        with (out/(name+'.json')).open('x',encoding='utf8') as fp:
            json.dump(data,fp,ensure_ascii=False,allow_nan=False,indent=2)
    print('Changed quad diagonals:',{k:len(x) for k,x in changes.items()})


if __name__=='__main__':
    main()
