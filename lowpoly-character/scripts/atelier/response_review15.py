"""Check the three non-default combinations of the playback switches.

Use the fixed triangles, palettes, weld IDs and actual translation residuals
of the exported GLB. The main motion_review.py handles the fully driven case.
Only pairs affected by a switch are queried here, once per distinct state.
"""
import argparse
import json
from itertools import product
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motion_audit as A
import motion_review as Q

LOCKS=('HairFront','HairBack','HairShell','HairSilk')
CLOTH=('Skirt','Cuffs.L','Cuffs.R')


def residuals(motion,sidecar):
    """Each row already incorporates parent motion. Weight it exactly once."""
    names=sidecar['bones']
    influences={}
    for key,(_,skin,_,blends,_) in motion.parts.items():
        for j,rows,w in blends:
            node=motion.skins[skin][0][j]
            joint=motion.doc['nodes'][node]['name']
            if joint in names:
                influences.setdefault(key,[]).append((names.index(joint),rows,w))
    if set(influences)!=set(LOCKS)|{'Skirt','Cuffs'}:
        raise ValueError(f'Unexpected skin membership: {list(influences)}')
    return influences


def check(path,out):
    scene=bpy.context.scene
    for ob in scene.objects:
        for m in ob.modifiers:
            if m.name.startswith('Outline'):
                m.show_viewport=False
    scene.frame_set(1)
    graph=bpy.context.evaluated_depsgraph_get()
    motion=Q.Motion(path)
    side=json.loads(path.with_name(path.stem+'_cloth.json').read_text(encoding='utf8'))
    weights=residuals(motion,side)
    rest=motion.vertices()
    mapping={k:Q.correspond(p,Q.vertices(scene.objects[k],graph)) for k,p in rest.items()}
    pl=Q.ExportAudit(rest,mapping,motion)
    # Parts in 'off' own the same indices and the same bind-side membership.
    off={}
    for tag in (*CLOTH,*LOCKS):
        s=1 if tag.endswith('.L') else -1 if tag.endswith('.R') else 0
        k=tag.split('.')[0]
        off[tag]=A._Part(pl.parts[tag].v,pl.triangles[k],s)
    switched=set(off)
    pairs={(a,b) for a,b in pl.checks.values()
           if (a in switched or b in switched) and
           not ((a in LOCKS and b in CLOTH) or (a in CLOTH and b in LOCKS))}
    pairs.update(product(LOCKS,('Neck','Torso','Jabot','Placket','Collar','Sleeves.L','Sleeves.R')))
    mixed=list(product(CLOTH,LOCKS))
    # Do not count duplicate orientations as extra coverage.
    fixed={frozenset(key):key for key in sorted(pairs)}
    cases=[(a,b,a in switched,b in switched) for a,b in fixed.values()]
    cases.extend((a,b,c,h) for a,b in mixed for c,h in ((True,False),(False,True),(True,True)))
    result=dict(source=path.name,replay_hz=60,queries_per_time=len(cases),samples=0,
                seam_mm=0.,problems=[],counts={},
                scope='Changed inter-part and cloth self pairs only. Both-on is in the clearance report.')
    for take in motion.takes:
        offsets=np.array(side['moves'][take])
        for tick in range(1,240):
            t=tick*.5
            pl.playback(take,t)
            pl._evaluate()
            delta=.5*(offsets[tick//2]+offsets[(tick+1)//2])
            for k,infl in weights.items():
                p=pl.positions[k].copy()
                for j,indices,w in infl:
                    p[indices]-=w*delta[j]
                v=p[mapping[k][1]]*2.
                for label in (('Cuffs.L','Cuffs.R') if k=='Cuffs' else (k,)):
                    off[label].update(v,pl.triangles[k])
            for suffix,(u,v) in pl.stitches.items():
                gap=pl.parts['Sleeves.'+suffix].v[u]-off['Cuffs.'+suffix].v[v]
                result['seam_mm']=max(float(np.linalg.norm(gap,axis=1).max()),result['seam_mm'])
            for a,b,da,db in cases:
                first=off[a] if da else pl.parts[a]
                other=off[b] if db else pl.parts[b]
                hits=A._contacts(first,other,pl.alias.get((a,b)),set(),False)
                if hits['count']:
                    key=a+('-' if da else '+')+'/'+b+('-' if db else '+')
                    counts=result['counts']
                    counts[key]=counts.get(key,0)+1
                    if len(result['problems'])<12:
                        result['problems'].append(dict(take=take,f=t,pair=key,hits=hits))
            result['samples']+=1
        print('SWITCHES',take,result['counts'],flush=True)
    result['ok']=not result['counts'] and result['seam_mm']<.01
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    if not result['ok']:
        raise ValueError('Review switch combinations in '+str(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    check(args.glb,args.out)
