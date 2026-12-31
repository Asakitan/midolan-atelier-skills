"""Read the accepted rest dimensions from an actual Blender character.

Run with Blender: -b FILE.blend -P measure14.py -- --out FILE.json
Physical dimensions and turnaround readouts have deliberately separate keys.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sculpt  # resolve the drawing kit and shared unit
import ruler14
from lowpoly import SCALE


def rest(name):
    ob=bpy.data.objects[name]
    v=np.empty(3*len(ob.data.vertices),np.float32)
    ob.data.vertices.foreach_get('co',v)
    a=np.array(ob.matrix_world)
    return (v.reshape(-1,3)@a[:3,:3].T+a[:3,3])/SCALE


def cut(name,axis,value):
    """Intersect real triangle edges. Include diagonals, not just ring vertices."""
    me=bpy.data.objects[name].data
    me.calc_loop_triangles()
    faces=np.empty((len(me.loop_triangles),3),np.int32)
    me.loop_triangles.foreach_get('vertices',faces.ravel())
    a=rest(name)[faces]
    b=np.roll(a,-1,axis=1)
    keep=(a[...,axis]>value)!=(b[...,axis]>value)
    a,b=a[keep],b[keep]
    return a+(b-a)*((value-a[:,axis])/(b[:,axis]-a[:,axis]))[:,None]


def hand(p,rig):
    # Positive X: the palm-side wrist crease proxy on ring 4 and the
    # actual welded middle tip. For the open-hand estimate only, unroll
    # the three links along the hand ray (not the camera's vertical).
    a=np.array([rig.data.bones[f'Middle.{j:02}.L'].head_local[:] for j in (1,2,3)])/SCALE
    lengths=np.array([rig.data.bones[f'Middle.{j:02}.L'].length for j in (1,2,3)])/SCALE
    v=a[0]-.5*(p[80]+p[90])
    v/=np.linalg.norm(v)
    tip=a[0]+v*lengths.sum()
    norm=np.linalg.norm
    return dict(rest_chord=norm(p[536]-p[95]),open_estimate=norm(tip-p[95]),
                phalanges=lengths.tolist(),palm_ring_width=norm(p[169]-p[159]),
                fingertip_Z=p[536,2],crease_Z=p[95,2],middle_exposed_estimate=norm(tip-p[423]))


def measure():
    rig=bpy.data.objects['ArmGuide']
    leg=rest('Legs')
    front=leg[(leg[:,0]>0.) & (leg[:,2]<42.)]
    heel,tip=front[:,1].max(),front[:,1].min()
    y=heel-.70*(heel-tip)
    foot=cut('Legs',1,y)
    foot=foot[(foot[:,0]>0.) & (foot[:,2]<=20.)]
    skirt=rest('Skirt').reshape(20,80,3)
    hair=max(rest(n)[:,2].max() for n in ('HairBack','HairFront','Bangs','HairShell','HairSilk'))
    chin,top=rest('Head')[:,2].min(),rest('Head')[:,2].max()
    ground=leg[:,2].min()
    arm=np.array([rig.data.bones[q+'.L'].head_local[:] for q in ('UpperArm','Forearm','Hand')])/SCALE
    shoulder=arm[0,0]-rig.data.bones['UpperArm.R'].head_local[0]/SCALE
    digits=hand(rest('Hands'),rig)
    body=top-ground
    readings=[]
    for z,sheet_x,back,depth in ruler14.ROWS:
        part='Legs' if z<=235. else 'Skirt' if z<585. else 'Torso'
        section=cut(part,2,z)
        if part=='Legs':
            section=section[section[:,0]>0.]
        readings.append(dict(Z=z,part=part,
            visible_drawing=[float(n) if np.isfinite(n) else None for n in (sheet_x,back,depth)],
            isolated_mesh_XY=np.ptp(section[:,:2],axis=0).tolist()))
    result=dict(model=Path(bpy.data.filepath).name,mm_per_grid=1000.*SCALE,
        reference=dict(size=[1774,887],heights=ruler14.SHEET,
                       comparison='Drawing front/back widths and profile depth; not uncovered anatomy.'),
        ground=ground,chin=chin,hair=hair,scalp=top,
        heads_with_hair=(hair-ground)/(hair-chin),heads_anatomical=body/(top-chin),
        shoulder_pivots=shoulder,arm_chain=arm.tolist(),
        belt_top=float(skirt[:2,:,2].max()),belt_edge=float(skirt[4,:,2].mean()),
        hem_min=float(skirt[:,:,2].min()),skirt_width=float(np.ptp(skirt[6:,:,0])),
        hand=digits,hand_open_percent=100.*digits['open_estimate']/body,
        foot=dict(heel=heel,toe=tip,length=heel-tip,station=y,
                  breadth_70=np.ptp(foot[:,0]),length_percent=100.*(heel-tip)/body),
        sections=readings)
    if 'hem_edge_ring' in bpy.data.objects['Skirt']:
        result['front_return']=abs(skirt[16,0,1]-skirt[17,0,1])
        if not (abs(shoulder-95.2)<.001 and abs(heel-tip-86.546258)<.001
                and abs(result['foot']['breadth_70']-33.29)<.005):
            raise ValueError('Check the locked shoulder and foot measurements')
    if rig.get('kinetic_version')==15:
        stand=rest('Collar')
        neck=cut('Neck',2,683.5)
        rim=cut('Collar',0,0.)
        jaw=chin-rim[:,2].max()
        balance=[]
        for z in (579.,595.,610.,625.,640.,652.):
            p=cut('Torso',2,z)
            balance.append(dict(z=z,width=np.ptp(p[:,0]),depth=np.ptp(p[:,1]),
                                caudal=p[:,1].max(),front=p[:,1].min()))
        result['neck_shoulder']=dict(width_at_683_5=np.ptp(neck[:,0]),depth_at_683_5=np.ptp(neck[:,1]),
            standing_tip=stand[:,2].max(),centre_top=rim[:,2].max(),exposed_to_chin=jaw,sections=balance)
        if rig.get('atelier_edition')==16:
            import hymme16
            # H = chin + S*(crown - chin). The cels measure 5.25 and
            # 5.42 incl. hair; preserve the approved face aspect and width ratio.
            from mathutils import Vector
            pupils=[]
            for name in ('EyeLeft','EyeRight'):
                ob=bpy.data.objects[name]
                pupils.append(ob.matrix_world @ Vector((0.,-ob['iris_distance'],0.)))
            span=float((pupils[1]-pupils[0]).length/SCALE)
            result['performance_cels']=dict(head_ratio=[5.25,5.42],scale=hymme16.GAIN,
                IPD=span,foot_to_hem_ratio=result['hem_min']/hair)
            accepted=5.25<=result['heads_with_hair']<=5.45 and abs(span-44.1*hymme16.GAIN)<.02
        else:
            accepted=6.2<result['heads_with_hair']<6.6
        if not (17.<np.ptp(neck[:,0])<19.5 and 7.<jaw<12. and accepted):
            raise ValueError('Reconcile fitted collar, throat, and portrait with drawing')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    data=measure()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False,default=float)+'\n',encoding='utf8')
    print('Measurements:',data['model'],args.out)
