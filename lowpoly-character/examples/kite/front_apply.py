"""Apply a precomputed X correction to the *existing* rejected Aster file.

Preview three strengths in one background session. Export only the selected
one on a separate call. Original file, material charts and motion stay put.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import bpy
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from studio import AXIS,pen,export_rig,setup_camera
from windows import windows
from cage import head
from front_field import anchors
from ridge_edit import vertices,normals,splits
from charbuild.ink import silhouette


def read(path):
    return path.read_text(encoding='utf-8-sig')


class Rail:
    def __init__(self,scene,name,unit,parent,original):
        self.node=scene.objects[name]
        self.stroke=scene.objects['Stroke.'+name]
        self.unit=unit
        me=self.node.data
        self.name=name
        self.layers=[me.vertices]
        if me.shape_keys:
            self.layers+=[k.data for k in me.shape_keys.key_blocks]
        self.before=[vertices(obj) for obj in self.layers]
        self.base=self.before[0].astype(float)@AXIS/unit
        self.topology=splits(me)
        if name=='Face':
            if np.max(abs(self.base-parent))>.0002:
                raise ValueError('Wrong Aster parent')
            self.base=parent
        self.faces=[list(f.vertices)for f in me.polygons]
        paint=me.materials[0].name if len(me.materials)==1 else None
        width,pressure,_=pen(name,original if name=='Face' else self.base,paint)
        self.pen=(width,pressure)
        hull,_,self.ids,_=silhouette(self.base,self.faces,normals(me),*self.pen)
        self.source_hull=vertices(self.stroke.data.vertices)
        if np.max(abs(hull-self.source_hull@AXIS/unit))>.001:
            raise ValueError('Mismatched pen guides: '+name)

    def apply(self,control):
        x=anchors(self.name,self.base,control)
        change=x-self.base
        delta=(change@AXIS.T*self.unit).astype(np.float32)
        for layer,p in zip(self.layers,self.before):
            layer.foreach_set('co',(p+delta).ravel())
        me=self.node.data
        me.update()
        bpy.context.view_layer.update()
        goal,_,ids,_=silhouette(x,self.faces,normals(me),*self.pen)
        if not np.array_equal(ids,self.ids):
            raise ValueError('Outline correspondence changed')
        self.stroke.data.vertices.foreach_set('co',(goal@AXIS.T*self.unit).astype(np.float32).ravel())
        self.stroke.data.update()
        return dict(vertices=int((np.linalg.norm(change,axis=1)>1.e-7).sum()),
                    peak=np.max(abs(change),axis=0).tolist(),
                    changed_diagonals=sum(a!=b for a,b in zip(self.topology,splits(me),strict=True)))


def render(scene,view,folder,label):
    folder.mkdir(exist_ok=True)
    for setting in windows(full=True):
        k=setting['name']
        if k not in ('front','face','yaw-45','yaw+45','left','shut'):
            continue
        scene.frame_set(round(setting['t']*24))
        view(setting)
        for exposed in ([False,True] if k in ('front','yaw-45') else [False]):
            changed=[]
            if exposed:
                for obj in scene.objects:
                    name=obj.name.removeprefix('Stroke.')
                    if obj.type=='MESH' and not obj.hide_render and not name.startswith(('Face','Neck','Cornea.','Globe.')):
                        obj.hide_render=True
                        changed.append(obj)
            code=k+('-bare' if exposed else '')
            scene.render.filepath=str(folder/(label+'-'+code+'.png'))
            bpy.ops.render.render(write_still=True)
            for obj in changed:
                obj.hide_render=False


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('drawing',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',action='store_true')
    mode.add_argument('--choose',choices=['A','B','C'])
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    if not bpy.app.background or not bpy.data.filepath or scene.frame_end!=97:
        cli.error('Open the existing Aster cheek-study file in Blender in background mode')
    source=Path(bpy.data.filepath)
    base=json.loads(read(source.with_name('plan.json')))
    if 'front_fit' in base['design'] or 'cheek_revision' not in base['design']:
        cli.error('Choose the specific parent rejected for breadth')
    plan=deepcopy(base)
    del plan['design']['cheek_revision'],plan['design']['ridge_field']
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    scene.frame_set(1)
    unit=base['meters_per_unit']
    parent=head(base)[0]
    original=head(plan)[0]
    edits=['Face','Neck']+[part+'.'+s for part in ('Hook','Temple','Ear','Tuck','Under') for s in 'RL']
    tracks={k:Rail(scene,k,unit,parent,original) for k in edits}
    if args.preview:
        view=setup_camera(scene,unit)
        render(scene,view,out,'parent')
    for code in ('ABC' if args.preview else args.choose):
        scene.frame_set(1)
        recipe=read(args.drawing/(code+'.json'))
        curr=json.loads(recipe)
        controls=curr['design'].pop('front_fit')
        if curr!=base:
            raise ValueError('The plans have different identities')
        results={k:t.apply(controls) for k,t in tracks.items()}
        with (out/('changes-'+code+'.json')).open('x',encoding='utf8') as f:
            json.dump(results,f,indent=2,allow_nan=False)
        print('Adjustment:',code,results['Face'])
        if args.preview:
            render(scene,view,out,code)
            continue
        with (out/'plan.json').open('x',encoding='utf8') as f:
            f.write(recipe)
        bpy.ops.object.select_all(action='DESELECT')
        rig=scene.objects['Kite']
        bpy.context.view_layer.objects.active=rig
        rig.select_set(True)
        node=tracks['Face'].node
        delta=anchors('Face',parent,controls)-parent
        for label,sign in (('L',1),('R',-1)):
            sel=np.flatnonzero((abs(delta[:,0])>1.e-7)&(sign*parent[:,0]>0.))
            node.vertex_groups.new(name='Edit.Framing.'+label).add(sel.tolist(),1.,'REPLACE')
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'Kite.blend'),relative_remap=False)
        for ob in scene.objects:
            if ob.type=='MESH':
                ob.select_set(True)
        export_rig(out/'Kite.glb')


if __name__=='__main__':
    main()
