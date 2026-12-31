"""Score the additional gaze keys from the actual second export, not paper vertices."""
import argparse
import csv
from pathlib import Path

import numpy as np

from match_edition import BAND,LIMIT,D,disk_check
from reproject import read,save,Study,inspect,rotation
from charfit.eyes import iris_frame
from charfit.inverse import outline_error


def verify_bind(base,extended):
    """Every bind-space vertex and triangle must still come from the fixed head."""
    if base.ids.keys()!=extended.ids.keys():
        raise ValueError('Scene names changed')
    peak=0.
    for name,i in base.ids.items():
        if i not in base.rest:
            continue
        p,f=base.rest[i]
        q,g=extended.rest[extended.ids[name]]
        if not np.array_equal(f,g) or q.shape!=p.shape:
            raise ValueError('Topology changed at '+name)
        peak=max(peak,float(abs(p-q).max())/base.unit)
    if peak>base.eps:
        raise ValueError('Underlying shape changed')
    return peak


def verify_pose(study,v):
    """Test actual per-eye surface commands and the immobile face/hair/body."""
    _,head,parts=study.get(v['glb_frame'])
    aim=iris_frame(rotation(*v['look_deg'])[:,2])
    if not np.allclose(head,np.eye(4),atol=1.e-6):
        raise ValueError('Camera study requires a stationary head')
    high=0.
    for name,i in study.ids.items():
        if i not in study.rest:
            continue
        origin=study.rest[i][0]/study.unit
        if name.startswith(('Globe.','Cornea.')):
            c=study.eyes[name[-1]].center
            origin=c+(origin-c)@aim.T
        high=max(high,float(np.linalg.norm(parts[i][0]-origin,axis=1).max()))
    if high>study.eps:
        raise ValueError(v['id']+': check applied eye rotations and skin')
    return high


def scatter(rows,features):
    values=[row[k] for row in rows for k in features]
    visible=[v for v in values if v['observed_px'] is not None]
    valid=[v for v in visible if v['projected_px'] is not None]
    result=dict(total=len(values),unreadable=len(values)-len(visible),
                missing=len(visible)-len(valid),read=len(valid))
    for unit in ('D','px'):
        err=np.array([r['delta_'+unit] for r in valid])
        result['rms_'+unit]=float(np.sqrt(np.mean(err**2))) if len(err) else None
    result['flags']=(['missing'] if result['missing'] else [])+(
        ['no observations'] if not valid else ['rms'] if result['rms_D']>LIMIT else [])
    return result


def cuts(colour):
    return {k:scatter(colour['columns'],tags) for k,tags in
            [('upper',['top']),('lower',['bottom']),('joint',['top','bottom'])]}


def extra_checks(v,controls,measure):
    """Points not passed to registration. These drawings are already known."""
    ids=set(measure['marks'])-set(controls['input_marks'])
    if not ids or not all(k.startswith(('up.','low.')) for k in ids):
        raise ValueError('Revisit closure profile split')
    values=[measure['marks'][k]['norm'] for k in ids]
    dist=[]
    for k,seg in v['traces'].items():
        samples=np.asarray(seg['xy'])
        used=np.vstack([samples[controls['indices'][k]],v['marks']['chin'][0]])
        gap=np.linalg.norm(samples[:,None]-used[None],axis=-1).min(1)
        err=outline_error(seg,np.array(measure['traces'][k]['curve']))
        dist.extend(abs(err[gap>.09]))
    return dict(marks=sorted(ids),rms_D=float(np.sqrt(np.mean(np.square(values)))),
                n_arc_samples=len(dist),p95_D=float(np.percentile(dist,95)) if dist else None)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('original',type=Path)
    cli.add_argument('cards',type=Path)
    cli.add_argument('gaze_glb',type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    card=read(args.cards)
    sheet=read(D/'series_field.json')
    plan=read(args.study/'plan.json')
    meta=read(args.study/'recipe.json')
    views=card['views']
    names=[v['id'] for v in views]
    if (args.out.exists() or card['schema']!='aim-study/1' or
        card['shape']!=plan['design']['calibration']['keys'] or
        names!=meta['reserved'] or names!=list(sheet['profiles']) or
        sheet['schema']!='art-columns/1'):
        cli.error('Check the shape, held columns, sequence and fresh output path')
    measures=read(D/'series_release.json')['views']
    poses={k:v['check'] for k,v in card['cameras'].items()}
    solution=dict(stages=dict(joint=dict(scores=poses)))
    old=Study(plan,args.original)
    new=Study(plan,args.gaze_glb)
    peak=verify_bind(old,new)
    result=inspect(new,dict(views=views),solution,BAND)
    all_rows=[]
    for v,baseline in zip(views,measures):
        k=v['id']
        row=result['views'][k]
        for key in ('id','origin_px','ruler_px','marks','traces','iris'):
            if v[key]!=baseline[key]:
                raise ValueError('Observation drift: '+k)
        row['pose_error_U']=verify_pose(new,v)
        controls=card['cameras'][k]
        row['remaining']=extra_checks(v,controls,row)
        field=sheet['profiles'][k]
        row['colour']=disk_check(new,v,v['pose'],v['iris'],field=field)
        row['columns']=cuts(row['colour'])
        row['previous_colour']=disk_check(old,baseline,controls['seed'],v['iris'],field=field)
        row['previous_columns']=cuts(row['previous_colour'])
        row['all_rms_D']=float(np.sqrt(np.mean([x['norm']**2 for x in row['marks'].values()])))
        row['failures']=([a for a in ['rms','p95'] if row[a] is None or row[a]>LIMIT]
                         +(['missing horizontal'] if row['colour']['missing'] else []))
        last=row['columns']['joint']
        all_rows.append([k,row['rms'],row['p95'],row['mean_arc_iou'],row['all_rms_D'],
             row['remaining']['rms_D'],row['remaining']['p95_D'],
             row['colour']['matched_edge_rms_D'],row['previous_columns']['joint']['rms_D'],
             row['columns']['upper']['rms_D'],row['columns']['lower']['rms_D'],last['rms_D'],
             last['read'],last['unreadable'],last['missing'],
             ' / '.join(row['failures']),' / '.join(last['flags'])])
        print(k,'registered RMS %.4f, P95 %.4f'%(row['rms'],row['p95']),
              'profile',last['rms_D'],'unreadable',last['unreadable'],'missing',last['missing'])
    out=args.out
    out.mkdir(parents=True)
    save(out/'observed.json',dict(schema='edition-marks/1',views=views))
    save(out/'registered.json',result['windows'])
    save(out/'report.json',dict(schema='gaze-read/1',mesh=result,bind_delta_U=peak,band=BAND,
         threshold_D=LIMIT,controls=card['cameras'],scope=card['scope'],
         uses_horizontal=card.get('uses_horizontal',False),
         profile_scope='New within-drawing vertical pigment cuts. Not an unseen image.'))
    with (out/'scores.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('view rms_D arc_D iou all_marks_D remaining_marks_D remaining_arc_D horizontal_D previous_vertical_D upper_D lower_D vertical_D read absent missing registration_flags profile_flags'.split())
        writer.writerows(all_rows)
    if any(row[-1] or row[-2] for row in all_rows):
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
