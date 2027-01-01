"""Independent print and expression diagnostics, not part of either retouched mesh.

Both inputs are enrolled models. Never adjust them here. The oblique A/B delta
is an existing physical width experiment, not estimated from a holdout.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'anime-character-drawing/scripts'),str(PAIR/'lowpoly-character/scripts')]
from reproject import Study,neutral,geometry,iris
from charbuild.gauge import Subject,observed,eye_line,similarity,evaluate,neutral as new_subject
from charbuild.observatory import Edition,layout,read,save
from charfit.camera import Camera
from charfit.corrective import ease,turn_gain,Jaw,registered_pose,common_floor


def kite(a,b):
    _,_,part=a.get(1)
    origin,d=neutral(a)
    raw,_,_=geometry(a,part,origin,d,Camera(),False)
    xyz,tri=part[a.face_id]
    # Real correspondences in head units, before any orthographic camera.
    p=xyz[xyz[:,1]<xyz[:,1].min()+a.eps]
    points={'chin':p.mean(0)}
    for name in ('mouth','nose'):
        uv=raw[name]*[d,-d]+origin[:2]
        from charbuild.gauge import feature
        points[name]=feature(xyz,tri[~a.wall],uv)
    points['tip']=points['nose']
    for s in 'RL':
        points['pupil.'+s]=iris(a,part,s)[0]
        points['in.'+s],points['out.'+s]=xyz[a.aperture[s][0,[0,-1]]]
    groups=a.panels(part)
    body=layout(groups[0],groups[2])
    labels=body[2]
    labels[np.isin(labels,(13,23))]-=1
    if not np.array_equal(body[0][:len(xyz)],xyz):
        raise ValueError('Face must be the first diagnostic surface')
    model=Subject((xyz,tri),body,points,np.zeros(3),d)
    _,_,other=b.get(1)
    delta=other[b.face_id][0][b.ordered][a.bind]-xyz
    zone=np.concatenate([v[0] for v in a.spans.values()])
    keep=np.isin(a.bind,zone)
    if abs(delta[:,1:]).max()>a.eps or abs(delta[keep]).max()>a.eps:
        raise ValueError('This experiment needs the width-only pair, not a retarget')
    return model,dict(guard=keep,neck=part[a.ids['Neck']][0][:,2].max(),
                      delta=delta,parts={k:part[i][0]for k,i in a.ids.items()if i in part})


def gentian(ed):
    m=new_subject(ed)
    if not np.array_equal(m.mesh[0],m.body[0][:len(m.mesh[0])]):
        raise ValueError('Face must be the first diagnostic surface')
    keep=np.isin(ed.bind,np.concatenate([v[0] for v in ed.book.keys.values()]))
    return m,dict(guard=keep,neck=ed.rest['Neck.Stock'][0][:,2].max(),delta=None)


def standing(observation,parts,d,ruler):
    # This is a separate costume. Compare proportions, not the literal hem.
    a,b=[observation['body'][k] for k in ('front','side')]
    v=lambda j:a[j][0][1]
    x=lambda j:b[j][0][0]
    height=.5*(v('sole.R')+v('sole.L'))-v('hair_top')
    w=x('heel')-x('toe')
    floor=parts['Leg.L'][:,1].min()
    cap=parts['Crown'][:,1].max()
    h=cap-floor
    foot=np.ptp(parts['Leg.L'][parts['Leg.L'][:,1]<floor+.62*d,2])
    return dict(source=dict(H_px=height,D_px=ruler,H_per_D=height/ruler,foot_over_H=w/height,
                            foot_over_D=w/ruler,tip_v_H=(v('tip.L')-v('hair_top'))/height,
                            hem_v_H=(v('hem_low')-v('hair_top'))/height),
                model=dict(H_U=h,D_U=d,H_per_D=h/d,foot_over_H=foot/h,foot_over_D=foot/d,
                           tip_v_H=(cap-parts['Glove.L'][:,1].min())/h,
                           hem_v_H=(cap-parts['FlightSkirt'][:,1].min())/h))


def sibling(m,aux,data):
    face,side=[data[k] for k in ('Sf','Ss')]
    d=eye_line(face)[1]
    c=similarity(face,m.eyes())
    at=observed(side,'pupil.L')-Camera(c.scale,(0.,0.),-90.).project(m.markers['pupil.L'])
    t=Camera(c.scale,tuple(at),-90.)
    a=evaluate(m,face,c,d)
    b=evaluate(m,side,t,d,profile=True)
    floors={k:common_floor([(cam,observed(row,k),row['marks'][k][1])
                        for cam,row in [(c,face),(t,side)]])
            for k in ('mouth','chin')}
    return dict(Sf=a,Ss=b,shared_direction_U=floors,standing=standing(side,aux['parts'],m.eye_ruler,d))


def opening(record):
    mid,D,theta=eye_line(record)
    normal=np.array([-np.sin(np.radians(theta)),np.cos(np.radians(theta))])
    h=(observed(record,'chin')-mid)@normal/D
    gap=0.
    if record['marks']['mouth_top'] is not None:
        gap=(observed(record,'mouth_bottom')-observed(record,'mouth_top'))@normal/D
    return dict(down_D=h,gap_D=gap,drive=np.clip(gap/.65,0.,1.))


def seed(pair):
    a,b=(opening(pair[k])for k in ('neutral','open'))
    if a['drive'] or not b['drive']:
        raise ValueError('Expected one neutral and one measurable gape')
    # .65D lever and .14 rad cap are declared priors, not anatomy.
    raw=(b['down_D']-a['down_D'])/(.65*ease(b['drive']))
    return dict(neutral=a,wide=b,proposal_rad=raw,limit_rad=np.clip(raw,0.,.14))


def fit(m,record):
    d=eye_line(record)[1]
    fixed=[key for key in ('in.L','in.R','out.L','out.R','nose') if record['marks'].get(key)]
    anchors=[(m.markers[k],observed(record,k),max(.020*d,record['marks'][k][1]))for k in fixed]
    pair=[observed(record,'pupil.'+s)for s in 'RL']
    cam,diag=registered_pose(m.eyes(),pair,anchors,bounds=([-48.,-16.],[-8.,16.]),
                             prior=([-25.,0.],[12.,8.]),angle_window=12.)
    return cam,fixed,diag


def challenge(m,aux,record,cal):
    original,tri=m.mesh
    d=m.eye_ruler
    _,D,_=eye_line(record)
    cam,anchors,diag=fit(m,record)
    command=opening(record)
    # Expression: rotations of a fixed field below the socket. This does not
    # create a mouth cavity. Its height is an INPUT, never a success criterion.
    deep=aux['neck']+.012*d
    jaw=Jaw((-.13*d,.15*d),(-original[aux['guard'],1].min()+.012*d,
            -.94*original[:,1].min()),(deep,max(deep+.18*d,.90*m.markers['chin'][2])),
            cal['limit_rad'])
    drive=command['drive']
    q=turn_gain(cam.yaw,cam.pitch)
    keys=['rigid','hinge']
    if aux['delta'] is not None:
        keys+=['turn','both']
    answers={}
    for name in keys:
        p=original.copy()
        marks=m.markers.copy()
        if name in ('turn','both'):
            p+=aux['delta']*q
        if name in ('hinge','both'):
            p=jaw.apply(p,drive)
            marks['mouth']=jaw.apply(marks['mouth'],drive)
        # A turn delta only changes a lateral shell. Chin is a support point.
        marks['chin']=p[p[:,1]<p[:,1].min()+1.e-5*d].mean(0)
        body,f,tag=m.body
        xyz=body.copy()
        xyz[:len(p)]=p
        candidate=Subject((p,tri),(xyz,f,tag),marks,m.center,d)
        ex=[*anchors,'mouth']
        result=evaluate(candidate,record,cam,D,anchors=ex)
        # Preserve relative area and orientation in rest triangles. This is
        # not collision certification of an animated jaw or a fitted expression.
        def normal(x):
            i,j,k=x[tri].transpose(1,0,2)
            return np.cross(j-i,k-i)
        a,b=normal(original),normal(p)
        change=np.linalg.norm(p-original,axis=1)
        protect=aux['guard']|(original[:,2]<=aux['neck'])
        turn_only=(name=='turn' or name=='both')
        if turn_only:
            # The existing transverse field has independent lateral support;
            # count contamination of the low anterior neck region separately.
            protect=aux['guard']|((original[:,2]<=aux['neck'])&(abs(original[:,0])<.27*d))
        dot=(a*b).sum(1)
        result['mesh']=dict(peak_U=change.max(),locked_U=change[protect].max(),
                            flips=int((dot<=0.).sum()),
                            min_normal_cos=(dot/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))).min())
        if result['mesh']['flips'] or result['mesh']['locked_U']>1.e-5*d:
            result['failures'].append('guard')
        answers[name]=result
    return dict(registration=anchors,uncertainty=diag,command=command,turn_gain=q,hinge=vars(jaw),
                results=answers)


def run(a,b,g,data):
    m,aux=kite(a,b)
    n,s=gentian(g)
    cal=seed(data['Y'])
    tests=dict(M=challenge(m,aux,data['M'],cal),G=challenge(n,s,data['G'],cal))
    return dict(schema='bound-test/1',source='Actual GLB F1. Turn/hinge are evaluated on copies, not in the export.',
                Y=cal,sibling=sibling(m,aux,data),expressions=tests)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('original_plan',type=Path)
    cli.add_argument('original_glb',type=Path)
    cli.add_argument('width_folder',type=Path)
    cli.add_argument('gentian_folder',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    a=Study(read(args.original_plan),args.original_glb)
    b=Study(read(args.width_folder/'plan.json'),args.width_folder/'Kite.glb')
    g=Edition(read(args.gentian_folder/'plan.json'),args.gentian_folder/'Gentian.glb')
    report=run(a,b,g,read(HERE/'still_checks.json'))
    save(args.out,report)
    items=[(k,k,report['sibling'][k]) for k in ('Sf','Ss')]
    items.extend((k,v,u) for k,s in report['expressions'].items() for v,u in s['results'].items())
    for name,mode,r in items:
        D=r['D_px']
        print(name,mode,'marks/A95/iris (D)',np.round(np.array(
            [r['marks_rms_px'],r['skin']['P95_px'],r['iris_rms_px']],float)/D,5),r['failures'])
    return int(any(r['failures'] for _,_,r in items))


if __name__=='__main__':
    raise SystemExit(main())
