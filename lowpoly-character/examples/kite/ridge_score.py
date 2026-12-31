"""Matched A/B or A/J. All camera, drawing and animation inputs are read-only.

Use an existing observed.json (calibration or N) or cards.json (H/J or U/V).
No solver or per-shape resize. The returned A-to-B displacement is a different
quantity from either model's error against the visible original arcs.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

from reproject import read, save, Study, inspect, indexed_frame
from match_edition import BAND, D, LIMIT, disk_check
from charfit.inverse import outline_error
from charfit.guides import projected_span, select, distinct_samples
from guided_cards import GAUGE, GAP, GROUPS, RAILS, OBS
from camera_curves import draw_curves
from fiducials import interval, dark_profile
from guided_score import statistics, verify_pose
from lid_widths import aperture


def check_reserved(packet,shape):
    """Rebuild only the observation split from the archived drawings, not poses."""
    if packet['schema']!='aim-study/1':
        return
    groups={k:tuple(v) for k,v in packet['groups'].items()}
    if groups not in (GROUPS,RAILS) or packet['shape']!=shape or packet['gap_D']!=GAP:
        raise ValueError('Expected the original Aster, fixed cohorts and exclusion radius')
    source=read(OBS if groups==GROUPS else OBS.with_name('series_rails.json'))
    if packet['unregistered']!=source.get('unregistered',{}):
        raise ValueError('Keep the original missing observations')
    for i,(src,v) in enumerate(zip(source['views'],packet['views'],strict=True)):
        k=src['id']
        c=packet['cameras'][k]
        allowed=GAUGE|{'chin','mouth','in.R','in.L','out.R','out.L'}
        ctrl,ix=select(src,mark_names=allowed & src['marks'].keys(),
                       arc_fractions={key:(1./3.,) for key in src['traces']})
        kept=distinct_samples(src,ix,shared_marks=['chin'],gap=GAP)
        for line in ctrl['traces'].values():
            line['sigma']=.025  # Fixed weights in pose_cards.fit, not reading uncertainty
        expected=dict(src,role='aligned',register=list(ctrl['marks']),glb_frame=107+10*i,
                      pose=c['pose'],look_deg=c['look_deg'])
        if (v!=expected or c['indices']!=ix or c['kept']!=kept or c['arc_inputs']!=ctrl['traces']
                or c['input_marks']!=expected['register']):
            raise ValueError('Observation, control, or held sample changed: '+k)


def attributed(subject,view,row,control,ink,bounds):
    k=view['id']
    distance=np.concatenate([outline_error(view['traces'][name],item['curve'])
                             for name,item in row['traces'].items()])
    row['arc_rms_D']=float(np.sqrt(np.mean(distance**2)))
    row['arc_count']=len(distance)
    f=indexed_frame(view,subject.plan['design'])
    yaw,pitch=view['pose'][3:5]
    if not view.get('closed'):
        row['exposure']=aperture(subject,f,yaw,pitch)
    if control is None:
        row['colour']=disk_check(subject,view,view['pose'],ink.get(k,view.get('iris',{})))
        row['all_rms_D']=float(np.sqrt(np.mean([a['norm']**2 for a in row['marks'].values()])))
        return
    row['pose_error_U']=verify_pose(subject,view)
    row['guide_indices']=control['indices']
    statistics(row,view,control['kept'],subject)
    m=view['marks']
    if all(u+s in m for u in ('up.','low.') for s in 'RL'):
        row['ink_axis']=dark_profile(subject,view)
    if 'mouth' in m and 'chin' in m:
        row['mouth_to_chin']=projected_span(*bounds,m['mouth'],m['chin'],
                                           max_scale=control['seed'][2]+.21)


def evaluate(subject,cfg,packet,out):
    views=packet['views']
    cameras=packet.get('cameras',{})
    spec={v['id']:dict(pose=v['pose']) for v in views}
    if (not views or len(spec)!=len(views) or (cameras and set(cameras)!=set(spec))
            or any((v['role']=='aligned')!=(v['id'] in cameras) for v in views)):
        raise ValueError('Use the full list of distinct fixed observations')
    for v in views:
        if v['role']=='aligned':
            c=cameras[v['id']]
            if (v['pose']!=c['pose'] or v['look_deg']!=c['look_deg'] or
                    v['register']!=c['input_marks']):
                raise ValueError('Do not reuse re-registered or incompatible guidance data')
    mesh=inspect(subject,packet,dict(stages=dict(joint=dict(scores=spec))),BAND)
    samples=read(D/'ink_rows.json')['views']
    endpoints=interval(subject)
    design=subject.plan['design']
    field=design.get('ridge_field')
    style=cfg['style'].copy()
    if field:
        style['ridge_field']=dict(field,pin=field['pin']/design['calibration']['unit_per_D'])
    for v in views:
        k=v['id']
        row=mesh['views'][k]
        if row['ignored']:
            raise ValueError('Unknown markers: '+k)
        attributed(subject,v,row,cameras.get(k),samples,endpoints)
    out.mkdir()
    save(out/'report.json',dict(schema='frozen-ridge/1',sample='guided' if cameras else 'fixed',
                               mesh=mesh,absent=packet.get('unregistered',{}),field=field))
    save(out/'registered.json',mesh['windows'])
    save(out/'observed.json',dict(schema='edition-marks/1',views=views))
    draw_curves(out,design['calibration']['keys'],style,views)
    return mesh


def record(v,name,r):
    yaw,pitch,roll=v['pose'][3:6]
    h=r.get('held',{})
    col=r['colour']
    width=r.get('exposure',{})
    orient='equal' if abs(yaw)<1.e-6 else ('R' if yaw>0 else 'L')
    raw=r.get('ink_axis',{}).get('scores',{}).get('joint',{})
    bound=r.get('mouth_to_chin',{}).get('endpoint_lower_bound')
    return dict(tag=v['id'],variant=name,role=v['role'],D_px=v['ruler_px'],
        yaw=yaw,pitch=pitch,roll=roll,pose_near=orient,
        arc_samples=r['arc_count'],arc_rms_D=r['arc_rms_D'],arc_p95_D=r['p95'],
        arc_band_iou=r['mean_arc_iou'],free_mark_rms_D=r['rms'],all_rms_D=r['all_rms_D'],
        remaining_marks_D=h.get('rms_D'),remaining_arc_D=h.get('p95_D'),
        missing_rows=len(col['missing']),ink_rows_D=col['matched_edge_rms_D'],
        ink_axis_D=raw.get('rms_D'),ink_axis_missing=raw.get('missing'),anchor_floor_D=bound,
        flags='; '.join(h['failures']) if h else None,
        strict_flags='; '.join(h['strong_failures']) if h else None,
        visible_R_D=width.get('hair_R_width_D'),visible_L_D=width.get('hair_L_width_D'),
        far_near=width.get('hair_far_over_near') if orient!='equal' else None)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path,help='Aster paper and recipe')
    cli.add_argument('glb_a',type=Path)
    cli.add_argument('variant',type=Path,help='J or B plan.json')
    cli.add_argument('glb_b',type=Path)
    cli.add_argument('packet',type=Path,help='Fixed observations or original guide packet')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    cfg=read(args.study/'recipe.json')
    a,b=read(args.study/'plan.json'),read(args.variant)
    cover=b['design'].copy()
    field=cover.pop('ridge_field')
    if dict(b,design=cover)!=a:
        cli.error('The variants differ outside the isolated field')
    packet=read(args.packet)
    if packet.get('schema') not in ('edition-marks/1','aim-study/1'):
        cli.error('Use a frozen edition or guided sample')
    check_reserved(packet,a['design']['calibration']['keys'])
    name='B' if any(field['cheek']['coefficients']) else 'J'
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    before=evaluate(Study(a,args.glb_a),cfg,packet,out/'A')
    after=evaluate(Study(b,args.glb_b),cfg,packet,out/name)
    if before['windows']!=after['windows'] or before['crops']!=after['crops']:
        raise ValueError('Mismatched projection, scale, time or crop')
    results=[]
    for v in packet['views']:
        k=v['id']
        old,new=before['views'][k],after['views'][k]
        if old['marks']!=new['marks']:
            raise ValueError('Check protected markers on '+k)
        for key,r in (('A',old),(name,new)):
            results.append(record(v,key,r))
        print(k,'p95 %.6f -> %.6f, arc IoU %.4f -> %.4f'%
              (old['p95'],new['p95'],old['mean_arc_iou'],new['mean_arc_iou']))
    with (out/'pair.csv').open('x',encoding='utf8',newline='') as fp:
        writer=csv.DictWriter(fp,list(results[0]))
        writer.writeheader()
        writer.writerows(results)
        for k,m in packet.get('unregistered',{}).items():
            writer.writerow(dict(tag=k,flags='missing: '+' '.join(m)))
    save(out/'paired.json',dict(rows=results,threshold_D=LIMIT,band_D=BAND,
         missing=packet.get('unregistered',{}),
         scope='Comparison, not a pass flag. Use both errors, ink coverage, limits and visual review.'))


if __name__=='__main__':
    main()
