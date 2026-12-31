"""Reproject a portrait solution against its external measurements, before meshing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from charfit.evidence import stages, frozen_views
from charfit.sections import Portrait
from charfit.traces import project
from charfit.inverse import anchor_rank, shape_rank


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('observations',type=Path)
    cli.add_argument('solution',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--external',type=Path,help='Test new observations without refitting shape')
    cli.add_argument('--band',type=float,required=True,help='Stroke radius / image ruler')
    cli.add_argument('--max-test-rms',type=float,help='Limit in image rulers; not native pixels')
    cli.add_argument('--max-test-arc',type=float,help='Visible arc P95 / image ruler')
    a=cli.parse_args()
    spec,solution=read(a.observations),read(a.solution)
    if a.external:
        spec,solution=frozen_views(spec,solution,read(a.external))
    limits=[v for v in (a.max_test_rms,a.max_test_arc) if v is not None]
    if any(not np.isfinite(v) or v<=0 for v in [a.band,*limits]):
        cli.error('Positive finite radii and limits only')
    report=stages(spec,solution,band=a.band)
    rows=[]
    failures=[]
    checked=[0,0]
    for stage,d in report.items():
        for view in spec['views']:
            key=view['id']
            r=d[key]
            rows.append([stage,key,view['role'],view['ruler_px'],len(view['register']),r['n_free'],
                         r['rms_px'],r['rms'],r['rms_sigma'],r['p95_px'],r['p95'],r['mean_arc_iou']])
            if view['role']!='test' or stage!='joint':
                continue
            for j,(k,v) in enumerate([('rms',a.max_test_rms),('p95',a.max_test_arc)]):
                if v is None or r[k] is None:
                    continue
                checked[j]+=1
                if r[k]>v:
                    failures.append(f'{key}: {k}={r[k]:.5g} ruler > {v:g}')
    for n,v in zip(checked,[a.max_test_rms,a.max_test_arc]):
        if v is not None and not n:
            failures.append('Requested test measure has no independent observations')

    # Report measured image x and anatomical design depths separately. Only
    # central points are on the midsagittal profile; other X are never depths.
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    if a.external:
        (out/'external-cameras.json').write_text(json.dumps(solution,indent=2,allow_nan=False)+'\n',encoding='utf8')
    with (out/'scores.csv').open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['stage','id','role','px_per_ruler','camera_anchors','free_marks',
                    'rms_px','rms_ruler','rms_reading_units','p95_px','p95_ruler','mean_band_iou'])
        w.writerows(rows)
    with (out/'observed.csv').open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['view','role','id','kind','x_ruler','y_ruler','reading_px',
                    'registration','residual_px','residual_over_reading'])
        for v in spec['views']:
            k=v['id']
            s=v['ruler_px']
            result=report['joint'][k]
            for name,(xy,sd,kind) in v['marks'].items():
                m=result['marks'][name]
                w.writerow([k,v['role'],name,kind,*xy,s*sd,m['pose_anchor'],m['px'],m['sigma']])
            for name,line in v['traces'].items():
                error=[None]*len(line['xy'])
                if line['kind']=='skin':
                    t=result['traces'][name]['curve']
                    error=s*project(line['xy'],t).distance_px
                for i,(q,e) in enumerate(zip(line['xy'],error)):
                    w.writerow([k,v['role'],name+':'+str(i),line['kind'],*q,s*line['sigma'],
                                False,e,None if e is None else e/(s*line['sigma'])])
    model=Portrait(solution['stages']['joint']['params'],spec['style'])
    # Synthetic hidden quantities are retained as model predictions only.
    q=np.unique(np.r_[model.top,np.linspace(-.6,1.,33),model.mouth,model.nose])
    with (out/'sections.csv').open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['down_over_chin_drop','Y_D','halfwidth_D','back_D','split_D','bed_D',
                    'anterior_midsagittal_D','ridge_D','source'])
        for h,(y,_,z,width,f,b) in zip(q,model.section(q)):
            w.writerow([h,y,width/2,z-b,z,z+f,model.front(h),model.ridge(h),'fit / design, not observed'])
    cameras={v['id']:anchor_rank(v,model,solution['stages']['joint']['scores'][v['id']]['pose'])
             for v in spec['views']}
    sensitivity=None
    if not a.external:
        joint=solution['stages']['joint']
        sensitivity=shape_rank(spec['views'],joint['params'],spec['priors'],
                               {k:s['pose'] for k,s in joint['scores'].items()},
                               lambda p:Portrait(p,spec['style']))
    outcome=dict(camera_controls=cameras,shape_observability=sensitivity,schema='portrait-score/1',band=a.band,stages=report,findings=failures,
                 gated_views=dict(rms=checked[0],arc=checked[1]),max_test_rms=a.max_test_rms,
                 max_test_arc=a.max_test_arc,scope='Analytic, before meshing. No shape or artistic acceptance.')
    (out/'metrics.json').write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n',encoding='utf8')
    diagnosis=('report only; no threshold requested' if not limits else f'{len(failures)} threshold findings')
    print(len(rows),'stage/view rows;',diagnosis,*failures,sep=' ')
    if sensitivity:
        print('Fit data, free cameras: shape rank',sensitivity['data_rank'],'/',sensitivity['parameters'])
    for key,rank in cameras.items():
        if rank['nullity']:
            print(key,'pose anchors alone leave',rank['nullity'],'free directions; inspect priors')
    raise SystemExit(int(bool(failures)))


if __name__=='__main__':
    main()
