"""Blender background test of the saved Kite rig. Does not change the file."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'lowpoly-character/scripts'),str(PAIR/'anime-character-drawing/scripts'),
              str(PAIR/'anime-character-drawing/examples')]
from charbuild.collide import Surface
from cage import head


def examine(plan):
    scene=bpy.context.scene
    if not bpy.app.background or 'Kite' not in scene.objects:
        raise ValueError("Open the generated Kite.blend in background mode")
    v,f,_,materials,spans=head(plan)
    # Match the boundary where the orbital lining meets its lid, not all
    # coincident vertices. Only the intended eye is allowed to touch.
    skin=set(i for face,m in zip(f,materials) if m=='Lid ink' for i in face)
    lining=set(i for face,m in zip(f,materials) if m.startswith('water') for i in face)
    pairs={}
    for key,(ix,_,_) in spans.items():
        loop=[int(i) for i in ix if i in skin and i in lining]
        n=len(loop)//2
        pairs[key]=list(zip(loop[1:n],loop[-1:n:-1]))
    diagram=plan['design']['guides']
    names=[g['id'] for g in diagram]
    roots=names+['Face','Crown']
    crest={'Barrette.0','Barrette.1'}
    hair=names+['Crown']+sorted(crest)
    base=[ob.name for ob in scene.objects if ob.type=='MESH'
          and not ob.name.startswith('Stroke.') and ob.vertex_groups[0].name=='Base']
    eyes=[kind+side for side in pairs for kind in ('Globe.','Cornea.')]
    front=[g['id'] for g in diagram if g['layer']=='fringe']
    errors=[]
    result=dict(frames=[],attachments={},errors=errors)
    unit=plan['meters_per_unit']
    tolerance=3.e-5*np.ptp(v[:,0])*unit
    cache={}
    for frame in range(1,scene.frame_end+1):
        scene.frame_set(frame)
        context=bpy.context.evaluated_depsgraph_get()
        for k in hair+eyes+['Face']+(base if frame==1 else []):
            cache[k]=Surface(scene.objects[k],context)
        face=cache['Face']
        if frame==1:
            expected=v[:,[0,2,1]]*np.array([1.,-1.,1.])*unit
            if face.p.shape!=expected.shape or np.max(abs(face.p-expected))>tolerance:
                raise ValueError("The editable file is not the planned cage")
            # Prove a path via the intended roots. A hit at a tip is not a root.
            links={k:[] for k in names}
            for name in names:
                for other in roots:
                    if name!=other:
                        j=cache[name].first_ring(cache[other],12)
                        if j is not None and j<=3:
                            links[name].append(other)
            found={'Face'}
            if len(cache['Crown'].hits(face)):
                found.add('Crown')
            for _ in names:
                found.update(k for k,edges in links.items() if found.intersection(edges))
            result['attachments']=links
            if found!=set(roots):
                errors.append(f'Check roots: {sorted(set(roots)-found)}')
            for k in crest:
                if not len(cache[k].hits(cache['Wing'])):
                    errors.append(k+': clip detached')
            for name in hair:
                if len(cache[name].hits(cache[name])):
                    errors.append(name+': inspect self contact')
        expected=[]
        for key,contact in pairs.items():
            if frame==(9 if key=='L' else 43) or frame==31:
                expected.extend(contact)
        self_hits=face.hits(face)
        verified=face.paired_contact(self_hits,expected,tolerance)
        if not verified.all():
            errors.append(f'F{frame}: inspect {int((~verified).sum())} unpaired face hits')
        overlaps={}
        joint=0
        def check(x,y):
            n=len(cache[x].hits(cache[y]))
            if n:
                overlaps[x+' / '+y]=n
        for name in hair+['Face']:
            for other in base:
                if name=='Face' and other=='Neck':
                    joint=len(face.hits(cache[other]))
                else:
                    check(name,other)
            for other in eyes:
                check(name,other)
        for name in front:
            # The top of the crest originates in the cranium. No part of
            # the free hair may pass through the facial zone.
            targets=face.hits(cache[name])
            if len(targets) and v[face.f[targets[:,0]],1].min()<32.:
                errors.append(f'F{frame}: {name} touched the facial zone')
        if overlaps or not joint:
            errors.append(f'F{frame}: look at head / clothes / ocular intersections and neck join')
        result['frames'].append(dict(frame=frame,neck_contacts=joint,possible_crossings=overlaps,
                                     seam_candidates=int(verified.sum()),other_self_hits=int((~verified).sum())))
    result['ok']=not errors
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    result=examine(json.loads(args.plan.read_text('utf8')))
    with args.out.open('x',encoding='utf8') as fp:
        json.dump(result,fp,indent=2)
    print(len(result['frames']),'evaluated keys;',len(result['attachments']),'lock roots;',len(result['errors']),'findings')
    if not result['ok']:
        raise ValueError(result['errors'][:5])
