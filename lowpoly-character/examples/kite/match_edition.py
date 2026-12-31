"""Read a calibrated face edition back from delivered animation channels.

The camera controls are never graded as independent points. All limits are
in the projected cross distance of the corresponding drawing. Individual
measurements, failed rows and missing boundaries stay in the output.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from reproject import (Study, neutral, camera, inspect, expression_parts, indexed_frame, save,
                       read, PAIR)
from audit import EYE
from charbuild.visibility import front_map
from charfit.sections import Portrait
from charfit.evidence import evidence
from charfit.inverse import report_view
from charfit.camera import rotation
from series_fit import EDITS, BLIND, DEVELOP, fixed, chord

D=PAIR/'anime-character-drawing/examples'
BAND=.020
LIMIT=.050


def disk_check(study,view,pose,samples,*,per_unit=800,field=None):
    """First intersections along a normally aligned ruler, including foreground.

    Compare the whole colored cap, not just its analytic projected ellipse.
    No attempt to recognize the source character by a hardcoded color.
    """
    if field is None and not any(len(samples.get(k,())) for k in 'RL'):
        return dict(pairs=0,missing=[],rows=[],matched_edge_rms_D=None,matched_edge_rms_px=None,
                    scope='No independently read color rows. No color validation for this drawing.')
    line=chord(view)
    cam=camera(pose)
    if cam.distance:
        raise ValueError('The source did not specify a perspective lens')
    theta=np.rad2deg(np.arctan2(*line.basis[0,::-1]))
    matrix=rotation(0.,0.,-theta)@cam.R
    if not np.allclose(matrix[0,:]@matrix[1,:],0.,atol=1.e-10):
        raise ValueError('The ruler is not orthonormal')
    origin,d=neutral(study)
    half=view.get('closure')==.5
    _,parts=expression_parts(study,indexed_frame(view,study.plan['design']),half)
    body,_,front,pen,_=study.panels(parts)
    extent=np.ceil(np.array([1.12,.39])*per_unit).astype(int)
    w,h=2*extent+1
    centre=extent+line.local(cam.principal)*per_unit
    def stamp(group,cull=False):
        p,f,labels=group
        return front_map(((p-origin)/d)@matrix.T,f,labels,(w,h),
                         per_unit*cam.scale/line.span,centre,front_only=cull)
    tags,body_z=stamp(body)
    _,hair_z=stamp(front)
    _,pen_z=stamp(pen,True)
    seen=tags.copy()
    seen[body_z<np.maximum(hair_z,pen_z)]=0
    rows=[]
    errors=[]
    missing=[]
    columns=[]
    for side in 'RL':
        ink=(seen==EYE[side]+2)|(seen==EYE[side]+3)
        if ink[[0,-1],:].any() or ink[:,[0,-1]].any():
            raise ValueError('Enlarge the calibrated sampling window')
        if field is not None:
            guide=line.local(view['marks']['pupil.'+side][0])
            ruler=view['ruler_px']*line.span
            for x,upper,lower,sd in field[side]:
                column=round((guide[0]+x)*per_unit)+extent[0]
                if not 0<=column<w:
                    raise ValueError('Check vertical cut registration')
                inds=np.flatnonzero(ink[:,column])
                rec=dict(side=side,offset_D=x,read_radius_px=sd,
                         components=1+int((np.diff(inds)>1).sum()) if len(inds) else 0)
                for label,index,obs_px,bias in (('top',0,upper,-.5),('bottom',-1,lower,.5)):
                    pred_px=None if not len(inds) else float(
                        ((inds[index]+bias-extent[1])/per_unit-guide[1])*ruler)
                    delta=None if pred_px is None or obs_px is None else pred_px-obs_px
                    rec[label]=dict(observed_px=obs_px,projected_px=pred_px,
                                    delta_px=delta,delta_D=None if delta is None else delta/ruler)
                columns.append(rec)
        for j,pair in enumerate(samples.get(side,())):
            a,b=line.local(pair)
            if not a[0]<b[0] or abs(a[1]-b[1])>.005:
                raise ValueError('Use two measured edges on a row parallel to the cross chord')
            y=(a[1]+b[1])/2
            iy=round(y*per_unit)+extent[1]
            if not 0<=iy<h:
                raise ValueError('Row is outside the sampling window')
            x=np.flatnonzero(ink[iy])
            ref=np.array([a[0],b[0]])
            row=dict(side=side,station=j,y_D=y,observed_D=ref.tolist(),
                     sampled_y_D=float(iy-extent[1])/per_unit)
            if not len(x):
                missing.append([side,j])
            else:
                span=(x[[0,-1]]+[-.5,.5]-extent[0])/per_unit
                errors.extend((span-ref).tolist())
                row.update(mesh_D=span.tolist(),delta_D=(span-ref).tolist(),
                           components=1+int((np.diff(x)>1).sum()))
            rows.append(row)
    rms=float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    return dict(row_pitch_D=1./per_unit,pairs=len(rows),missing=missing,rows=rows,columns=columns,
                matched_edge_rms_D=rms,matched_edge_rms_px=None if rms is None else rms*view['ruler_px'],
                scope='First-hit colored region excluding forelocks and outline. Missing rays are NOT zero.')


def lateral(data,params):
    """One visible eye and a profile tip set an *inferred*, not observed D."""
    if data.get('schema')!='profile-study/1' or data['register']!=['pupil.L','nose']:
        raise ValueError('Expected one left-facing profile with a skin-tip anchor')
    m=data['marks']
    origin=np.asarray(m['pupil.L'][0],float)
    tip=np.asarray(m['nose'][0],float)
    front=np.array([-params['nose_z'],params['nose_drop']])
    unit=float(np.linalg.norm(tip-origin)/np.linalg.norm(front))
    def normal(x):
        return ((np.asarray(x)-origin)/unit).tolist()
    roll=np.rad2deg(np.arctan2(*(tip-origin)[::-1])-np.arctan2(*front[::-1]))
    pose=[0.,0.,1.,-90.,0.,roll]
    marks={k:[normal(v[0]),v[1]/unit,v[2]] for k,v in m.items() if v}
    traces={}
    for name,row in data['traces'].items():
        points=np.asarray(row['xy'])
        # Never include the registration tip in the free outline score.
        kept=np.linalg.norm(points-tip,axis=1)>2.*m['nose'][1]
        if np.count_nonzero(kept)<2 or np.any(np.diff(np.flatnonzero(kept))!=1):
            raise ValueError('Split visible sections at the registered tip')
        traces[name]=dict(xy=normal(points[kept]),kind='skin',sigma=row['sigma_px']/unit)
    return dict(id=data['id'],size_px=data['size_px'],origin_px=origin.tolist(),ruler_px=unit,
                register=data['register'],role='conditional',pose=pose,marks=marks,traces=traces)


def five_points(view,reg,state):
    """A new conditional test. Never relabel it as the original three-point one."""
    from copy import deepcopy
    from charfit.posing import register_block
    from combined_fit import STOPS

    keys=['pupil.R','pupil.L','nose','chin','mouth']
    v=deepcopy(view)
    # The optimizer receives neither the other clicks, the iris pairs nor the arcs.
    anchors={k:deepcopy(v['marks'][k]) for k in keys}
    _,triplet=fixed(dict(register=v['register'],marks=anchors),reg)
    v['pose']=triplet['pose']
    for k,s in zip(keys,[.035,.035,.040,.020,.035]):
        anchors[k][1]=np.hypot(s,anchors[k][1])
    packet=dict(id=v['id'],pose=v['pose'],bounds=[.18,.18,.23,33.,25.,12.],
                role='test',marks=anchors,traces={})
    data=register_block(state,packet,packet['pose'],controls=keys,horizontal=STOPS,spread=9.)
    data['prior']=triplet['pose']
    v.update(register=keys,look_deg=[data['horizontal_deg'],0.],pose=data['pose'],
             glb_frame=round(61+data['horizontal_deg']/2.5))
    # Keep the complete lines for a second, explicitly conditioned readout.
    v['complete_traces']=deepcopy(v['traces'])
    for seg in v['traces'].values():
        xy=np.asarray(seg['xy'])
        keep=np.linalg.norm(xy-anchors['chin'][0],axis=1)>.09
        if keep.sum()<2 or np.any(np.diff(np.flatnonzero(keep))!=1):
            raise ValueError('Separate visible jaw sections before excluding the anchor neighborhood')
        seg['xy']=xy[keep].tolist()
    return v,data


def prepare(folder,hold,profile=None,*,condition=False):
    plan=read(folder/'plan.json')
    meta=read(folder/'recipe.json')
    solution=read(folder/'solution.json')
    family=meta['edition']
    marks=read(folder/'observations.json')['views']
    training=solution['training']
    if family=='B':
        from combined_fit import BUDGET, RESERVED
        expected_design,expect_tests,extra=list(BUDGET),list(RESERVED),['reverse']
    else:
        expected_design,expect_tests,extra=list(EDITS[family]),list(BLIND[family]),list(DEVELOP[family])
    if condition and (family!='B' or hold is None):
        raise ValueError('Secondary registration requires the new bundle observations')
    if (expected_design!=training or meta['training']!=training or
            meta['reserved']!=expect_tests or
            [v['id'] for v in marks]!=training+extra or
            plan['design']['calibration']['keys']!=solution['stages']['joint']['params']):
        raise ValueError('Mispaired proposal, solution or design split')
    poses=meta['cameras']
    if profile is not None:
        if hold is not None or family!='D':
            raise ValueError('The single-eye secondary profile belongs to D alone')
        v=lateral(read(profile),solution['stages']['joint']['params'])
        marks=[v]
        poses={v['id']:dict(pose=v['pose'],conditional=True)}
    if hold is not None:
        # Primary score: three controls only. Optional second score:
        # use the five controls, never the test contours or the shape solver.
        test=read(hold)
        expected=meta['reserved']
        schema='plate-series/1'
        if family=='B':
            schema='plate-release/1'
        elif family=='D' or test.get('schema')=='plate-confirm/1':
            if family not in ('E','D'):
                raise ValueError('The late cohort is for E and D only')
            schema='plate-confirm/1'
            if family=='E':
                expected=['E23']
        pick=[v for v in test['views'] if v['id'] in expected]
        if (test.get('schema')!=schema or
                any(v['role']!='test' for v in test['views']) or
                set(v['id'] for v in test['views'])&set(poses) or
                [v['id'] for v in pick]!=expected):
            raise ValueError('This is not the reserved observation set')
        marks=[]
        poses={}
        for data in pick:
            if data.get('closed') or data.get('closure') or 'look_deg' in data:
                raise ValueError('This sealed split requires open eyes')
            if condition:
                missing=sorted({'pupil.R','pupil.L','nose','mouth','chin'}-set(data['marks']))
                if missing:
                    poses[data['id']]=dict(unscored='missing controls: '+', '.join(missing))
                    continue
                state=Portrait(solution['stages']['joint']['params'],meta['style'])
                v,reg=five_points(data,meta['conditioning'],state)
            else:
                v,reg=fixed(data,meta['conditioning'])
            marks.append(v)
            poses[v['id']]=reg
    calibrated=read(D/'atelier_measurements.json')['style']
    stages={}
    for key,r in solution['stages'].items():
        model=Portrait(r['params'],calibrated if key=='baseline' else meta['style'])
        scores={}
        stages[key]={}
        for view in marks:
            name=view['id']
            pose=poses[name]['pose']
            points,traces=model.draw(view,camera(pose))
            scores[name]=report_view(view,model,pose)
            stages[key][name]=evidence(view,points,traces,band=BAND)
            if hold is None and profile is None:
                prev=r['scores'][name]
                for prop in ('mark_rms','skin_p95','pose'):
                    if not np.allclose(scores[name][prop],prev[prop],rtol=0.,atol=1.e-7):
                        raise ValueError('Stale solution, reissue the paper: '+name)
        r['scores']=scores
    for view in marks:
        k=view['id']
        if k in DEVELOP.get(family,()):
            view['role']='development'
        if hold is not None:
            view['role']='test'
        if family=='B' and hold is None and k!='reverse':
            # The front-hair peaks and garment collar belong to a different
            # design. Retain their analytic comparison but do not compare
            # a different silhouette to an imaginary corresponding vertex.
            view['design_only']={q:view['marks'].pop(q) for q in ('arc.L','arc.R','collar') if q in view['marks']}
            view['role']='enrolled'
    return family,plan,solution,marks,poses,stages


def measure(subject,marks,solution,extra):
    views=inspect(subject,dict(views=marks),solution,BAND)
    for v in marks:
        k=v['id']
        sample=extra.get(k,v.get('iris',{}))
        score=views['views'][k]
        pose=solution['stages']['joint']['scores'][k]['pose']
        if v['role']=='conditional':
            score['colour']={}
            score['failures']=[]
            score['scope']='One control chord, inferred D. No independent pass label.'
            continue
        score['colour']=disk_check(subject,v,pose,sample)
        # Same physical measurement including the pose inputs. Not a blind statistic.
        score['all_rms_D']=float(np.sqrt(np.mean([a['norm']**2 for a in score['marks'].values()])))
        score['control_max_D']=max(a['norm'] for a in score['marks'].values() if a['pose_anchor'])
        score['failures']=[]
        for name in ('rms','p95'):
            if score[name] is None or score[name]>LIMIT:
                score['failures'].append(name)
        if score['ignored']:
            score['failures'].append('missing mark')
        if score['colour']['missing']:
            score['failures'].append('missing colour samples')
        if not score['n_free']:
            score['failures'].append('no free marks')
    return views


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path,help='Issued edition drawing folder')
    cli.add_argument('glb',type=Path)
    cli.add_argument('--control',type=Path,nargs=2,metavar=('BASE_PLAN','BASE_GLB'))
    cli.add_argument('--unseen',type=Path,help='Only after release of all edition meshes')
    cli.add_argument('--profile',type=Path,help='Separate diagnostic profile, not a binocular score')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--condition',action='store_true',help='B only: secondary five-point camera and look')
    args=cli.parse_args()
    family,plan,solution,marks,poses,stages=prepare(args.study,args.unseen,args.profile,condition=args.condition)
    if family=='B':
        label=('five_point' if args.condition else 'release') if args.unseen else 'bundle'
    elif args.profile:
        label='conditional'
    elif args.unseen:
        label='reserved' if read(args.unseen)['schema']=='plate-series/1' else 'confirmation'
    else:
        label='design'
    if not marks:
        raise ValueError('No views have all required controls')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    if family=='B' and args.unseen:
        from camera_curves import draw_curves
        draw_curves(out,solution['stages']['joint']['params'],read(args.study/'recipe.json')['style'],marks)
    study=Study(plan,args.glb)
    extra=read(D/'ink_rows.json')['views'] if not args.unseen else {}
    report=dict(schema='kite-edition-read/1',edition=family,sample=label,band=BAND,
                threshold_D=LIMIT,poses=poses,stages=stages,roles={q['id']:q['role'] for q in marks},
                mesh=measure(study,marks,solution,extra))
    if args.condition:
        whole=[dict(v,traces=v['complete_traces']) for v in marks]
        report['full_arcs']=inspect(study,dict(views=whole),solution,BAND)['views']
    if args.control:
        old_plan,old_glb=args.control
        report['control']=measure(Study(read(old_plan),old_glb),marks,solution,extra)
        report['control_caption']='Before   /   common head'
    report['unscored']={k:v['unscored'] for k,v in poses.items() if v.get('unscored')}
    save(out/'observed.json',dict(schema='edition-marks/1',views=marks))
    save(out/'report.json',report)
    save(out/'registered.json',report['mesh']['windows'])
    groups=dict(stages)
    if args.control:
        save(out/'control.json',report['control']['windows'])
        groups['common']=report['control']['views']
    groups['mesh']=report['mesh']['views']
    failed=list(report['unscored'])
    with (out/'scores.csv').open('x',encoding='utf8',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['stage','view','role','n_free','rms_px','rms_D','arc_p95_px','arc_p95_D',
                         'arc_iou','iris_pairs','iris_missing','iris_matched_rms_D','max_control_D','flags'])
        for k,reason in report['unscored'].items():
            print(k,reason)
            writer.writerow(['mesh',k,'unscored']+['']*10+[reason])
        for group,data in groups.items():
            for tag,r in data.items():
                c=r.get('colour',{})
                flags=r.get('failures',[])
                writer.writerow([group,tag,report['roles'][tag],r['n_free'],r['rms_px'],r['rms'],
                                 r['p95_px'],r['p95'],r['mean_arc_iou'],c.get('pairs'),
                                 len(c['missing']) if c else '',c.get('matched_edge_rms_D'),
                                 r.get('control_max_D'),' / '.join(flags)])
                if group=='mesh':
                    label='fit (non-gauge)' if report['roles'][tag]=='enrolled' else 'free'
                    print(f"{tag}: {r['n_free']} {label}; RMS {r['rms']:.4f} D; arc {r['p95']:.4f} D; "
                          f"band IoU {r['mean_arc_iou']:.3f}; {flags}")
                    if flags:
                        failed.append(tag)
    if failed:
        # Always retain the failed data for diagnosis and rendering.
        print('Inspect before use: '+', '.join(failed))
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
