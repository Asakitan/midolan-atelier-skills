"""Bake paper-derived eye commands to a separate copy of the calibrated rig.

Usage in background Blender: gaze_keys.py -- cards.json --out NEW_DIRECTORY.
The head and lids stay neutral. This adds eye animation only.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0,str(Path(__file__).resolve().parent))
from studio import AXIS,export_rig
from charfit.eyes import iris_frame
from charfit.camera import rotation


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cards',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    source=json.loads(args.cards.read_text('utf8'))
    scene=bpy.context.scene
    rig=scene.objects.get('Kite')
    if (not bpy.app.background or not bpy.data.filepath or not rig or
            rig.get('source_profile')!='Kite' or scene.frame_end!=97 or
            source['schema']!='aim-study/1' or not source['views']):
        cli.error('Use a background session on the unextended calibrated rig')
    start=97
    scene.frame_set(start)
    previous=np.zeros(2)
    for v in source['views']:
        end=v['glb_frame']
        goal=np.asarray(v['look_deg'])
        if end!=start+10 or not np.isfinite(goal).all() or np.any(abs(goal)>[15.,9.]):
            cli.error('Unregistered eye stop')
        for f in range(start+1,end+1):
            s=(f-start)/(end-start)
            gaze=previous+(goal-previous)*(3.-2.*s)*s*s
            target=iris_frame(rotation(*gaze)[:,2])
            for side in ('R','L'):
                bone=rig.pose.bones['Eye.'+side]
                basis=np.array(bone.bone.matrix_local.to_3x3()).T@AXIS
                bone.rotation_quaternion=Matrix(basis@target@basis.T).to_quaternion()
                bone.keyframe_insert(data_path='rotation_quaternion',frame=f,group='Eye.'+side)
        scene.timeline_markers.new(v['id'],frame=end)
        start,previous=end,goal
    scene.frame_end=start
    scene.frame_set(1)
    args.out.mkdir(exist_ok=False,parents=True)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.wm.save_as_mainfile(filepath=str((args.out/'Gaze.blend').resolve()),relative_remap=True)
    for ob in scene.objects:
        if ob.type=='MESH':
            ob.select_set(True)
    export_rig((args.out/'Gaze.glb').resolve())
    print(len(source['views']),'additional gaze stops through frame',start)


if __name__=='__main__':
    main()
