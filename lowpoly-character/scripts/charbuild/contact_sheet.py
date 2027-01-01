"""A closed orbital return needs both continuous clearance and visible coverage.

Usage: python -B contact_sheet.py PLAN GLB --out NEW_DIRECTORY. Input contract
is the generic faceplate/bench case. Readback only; never modifies a project.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]/'anime-character-drawing/scripts')]
from charfit.camera import rotation
from charfit.marks import unpack
from charbuild.lidfit import triangle_bounds, projected_area_minimum
from charbuild.observatory import Edition, EYE, layout, read, save
from charbuild.visibility import aperture_strip,bed_profile,front_map

ANGLES=[(a,0,0) for a in (0,-30,30,-45,45,-60,60,-90,90)]
ANGLES.extend([(0,-23,0),(0,23,0),(-38,15,-9),(38,-15,9)])
FRAMES=(1,12,15,32,42,52,61,69,81)


def bench(e):
    issues=[]
    geo=e.topology
    if geo['unpaired'] or geo['unused'] or geo['euler']!=2:
        issues.append('Face is not a closed continuous skin')
    cfg=e.plan['design']
    eyes=e.plan['eyes']
    d=e.D
    report={}
    # Every independently driven patch stays in the convex hull of its
    # consecutive keys. The AABB of each triangle's swept vertices therefore
    # encloses every interpolation, including opposite-eye winks. Pad for
    # position and morph transport; verify both against the GLB below.
    bottom=e.book.points.copy()
    top=bottom.copy()
    touched=np.zeros(len(top),bool)
    for ids,_,offsets in e.book.keys.values():
        if touched[ids].any():
            raise ValueError('One vertex belongs to several independent eyelid motions')
        touched[ids]=True
        bottom[ids]+=np.minimum(0.,offsets.min(0))
        top[ids]+=np.maximum(0.,offsets.max(0))
    tr=e.bind[e.tri]
    box_low=bottom[tr].min(1)-2.*e.epsilon
    box_high=top[tr].max(1)+2.*e.epsilon
    for name,tag in EYE.items():
        eye,lids,ri,rp=unpack(eyes[name])
        idx,t,delta=e.book.keys[name]
        moving=np.any(np.isin(e.bind[e.tri],idx),axis=1)
        # Include all triangles in the initial bound. A triangle on the other
        # eye may move; check separation of the opposite cup as a budget too.
        ball=eye.radius+cfg['cornea']
        axis_gap=np.maximum(0.,np.maximum(box_low-eye.center,eye.center-box_high))
        lower=np.linalg.norm(axis_gap,axis=1)-ball
        # For a joint sweep use all mouth states independently. Only this
        # eye's tissue should be close enough to require interpolation.
        near=(lower<.015*d)
        other=e.book.keys['R' if name=='L' else 'L'][0]
        away=np.any(np.isin(tr,other),axis=1)
        if np.any(near & away):
            raise ValueError('Left and right support zones no longer separable')
        meshes=[e.p[e.back].copy() for _ in t]
        # Morph deltas are decoded from the exported GLB, not just the source.
        node=e.scene.nodes[e.ids['Face']][0]
        doc=e.scene.source.doc
        targets=doc['meshes'][node['mesh']]['extras']['targetNames']
        max_error=0.
        for i,(level,offset) in enumerate(zip(t[1:],delta),start=1):
            key=targets.index('Seal.%s.%03d'%(name,round(level*100)))
            change=np.vstack([m.get(key,np.zeros_like(p)) for p,_,_,m,_ in e.scene.parts[e.ids['Face']]])/e.u
            want=np.zeros_like(e.book.points)
            want[idx]=offset
            max_error=max(max_error,np.max(abs(change-want[e.bind])))
            meshes[i]+=change[e.back]
        if max_error>e.epsilon:
            issues.append('Mismatched blink geometry '+name)
        gaps=[]
        for a,b in zip(meshes,meshes[1:]):
            lo,hi=triangle_bounds(a,b,tr[near],eye.center,ball,steps=20)
            area,_=projected_area_minimum(a,b,tr[moving & (e.skin==1)])
            # The complement has a separate triangle inequality bound.
            gaps.append(dict(local_lower_U=lo.min(),sample_upper_U=hi.min(),min_area_U2=area.min()))
            if lo.min()<=e.epsilon or area.min()<=0.:
                issues.append('Loss of clearance or fold on '+name)
        rim=meshes[0][e.book.rims[name]]
        shut=meshes[-1][e.book.rims[name]]
        drops=(rim[0,[0,-1],1]-shut[0,[0,-1],1])
        seal=np.max(np.linalg.norm(shut[0]-shut[1],axis=-1))
        if seal>e.epsilon or drops.min()<=0.:
            issues.append('Corners or seal: '+name)
        # The cheek and forehead samples sit outside the measured aperture.
        y=eye.center[1]
        levels=(y-min(rim[1,:,1])+.095*d,max(rim[0,:,1])-y+.095*d)
        style=bed_profile(e.p,e.tri[e.skin==1],eye.center,eye.radius,ri,np.array(eye.mount),levels)
        interval=min(lower[~near].min(),min(x['local_lower_U'] for x in gaps))
        if style['front_excess']+cfg['cornea']>=0:
            issues.append('Check cheek/brow pole excess: '+name)
        report[name]=dict(continuous_gap_U=interval,far_bound_U=lower[~near].min(),
            opposite_box_gap_U=lower[away].min(),near_count=int(near.sum()),
            max_morph_error_U=max_error,seal_gap_U=seal,corner_drop_U=drops,
            iris_chord=e.centres[name],steps=gaps,bed=style)
    return report,issues


def observe(e,issues,density=336):
    rows=[]
    center=np.mean(list(e.centres.values()),axis=0)
    for f in FRAMES:
        parts=e.frame(f)
        face=parts['Face'][0]
        body=e.panel(parts,hair=False)
        after=layout(*[(*parts[k],3) for k in e.hair])
        strips=[]
        covers=[]
        for name,tag in EYE.items():
            a,b=face[e.rims[name]]
            if np.max(np.linalg.norm(a-b,axis=1))>e.epsilon:
                strips.append((*aperture_strip(a,b),tag))
            covers.append((*parts['Cornea.'+name],tag))
        for pose in ANGLES:
            # Bound all candidate rays by the actual globes and socket returns.
            yaw,pitch,roll=pose
            R=rotation(*pose)
            vv=body[0][np.unique(body[1][body[2]>=10])]
            screen=(vv-center)@R.T
            scale=density/e.D
            n,m=np.ceil(abs(screen[:,:2]).max(0)*scale).astype(int)+3
            size=[int(n*2+1),int(m*2+1)]
            def project(bit,cull=False):
                p,g,l=bit
                return front_map((p-center)@R.T,g,l,size,scale,front_only=cull)
            raw,d=project(body)
            _,hair=project(after)
            exposed=np.where(hair>d,3,raw)
            door,dd=project(layout(*strips)) if strips else (raw*0,np.full_like(d,-np.inf))
            caps,h=project(layout(*covers),True)
            widths={}
            details={}
            for name,tag in EYE.items():
                globe=(raw//10==tag//10)
                window=(door==tag)
                shell=(caps==tag)&(h>d)
                seen=exposed//10==tag//10
                occupied=np.flatnonzero(seen.any(0))
                widths[name]=int(np.ptp(occupied)+1) if len(occupied) else 0
                outside=int((globe&~(window&(dd>=d-e.epsilon))).sum())
                tear=int((shell&~(window&(dd>=h-e.epsilon))).sum())
                seal=f==15 or f==(69 if name=='L' else 81)
                far=(name=='R' and yaw<0) or (name=='L' and yaw>0)
                pigment=int((exposed==tag+2).sum())
                if (outside or tear or (seal and (globe.any() or shell.any())) or
                    (abs(yaw)==90 and far and globe.any()) or
                    (not seal and not far and not pigment)):
                    issues.append(f'F{f} {name} {pose}: leak {outside}/{tear}, colour {pigment}')
                details[name]=dict(bare=int(globe.sum()),covered=int((globe&~seen).sum()),
                    skin_stop=int((window & (raw==1)&(d>dd)).sum()),width_D=widths[name]/density,
                    pigment=pigment,outside=outside,clear_outside=tear)
            near,far=('R','L') if yaw>0 else ('L','R')
            ratio=widths[far]/widths[near] if yaw and widths[near] else None
            rows.append(dict(frame=f,yaw=yaw,pitch=pitch,roll=roll,far_over_near=ratio,eyes=details))
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    ed=Edition(read(args.plan),args.glb)
    report,issues=bench(ed)
    rows=observe(ed,issues)
    args.out.mkdir(exist_ok=False,parents=True)
    save(args.out/'orbit.json',dict(unit_m=ed.u,topology=ed.topology,geometry=report,windows=rows,
        errors=issues,scope='Actual head-local GLB. Sphere bounds cover aperture keys, not clothing. Sampled first hits: body, clear shell, then opaque hair; excludes ornamental pen hull.'))
    print('Eye checks:',len(rows)*2,'findings:',len(issues),issues[:4])
    return int(bool(issues))


if __name__=='__main__':
    raise SystemExit(main())
