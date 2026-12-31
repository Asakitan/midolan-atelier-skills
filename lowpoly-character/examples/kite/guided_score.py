"""Paired sparse/guided cameras on new drawings. Score the same unused readings.

This is a constrained transfer experiment, not a detector or an unassisted
prediction. Do not compare the guided subset with a complete sparse view.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from match_edition import BAND, LIMIT, disk_check
from reproject import Study, inspect, read, save
from gaze_score import verify_bind, verify_pose
from charfit.inverse import outline_error
from guided_cards import CHECK, OBS, SAMPLE, solve


def statistics(row,view,kept,subject):
    # Segment direction/crop only chooses which part of the already projected
    # mesh to interrogate. No registration updates are made here.
    distances=[]
    for name,ix in kept.items():
        line=view['traces'][name]
        residual=outline_error(line,np.asarray(row['traces'][name]['curve']))
        distances.extend(abs(residual[ix]))
    errors={name:mark['norm'] for name,mark in row['marks'].items()}
    column=[errors[k] for k in sorted(CHECK & errors.keys())]
    def rms(values):
        return float(np.sqrt(np.mean(np.square(list(values))))) if len(values) else None
    def limit(q):
        return q is None or q>LIMIT
    all_marks=rms(errors.values())
    withheld=rms(column)
    p95=float(np.percentile(distances,95)) if distances else None
    ink=disk_check(subject,view,view['pose'],view['iris'])
    pigment=ink['matched_edge_rms_D']
    common=[]
    if row['ignored']:
        common.append('ignored')
    if ink['missing'] or not ink['pairs']:
        common.append('ink')
    failed=common+[name for name,bad in [
        ('columns',len(column)!=4), ('arcs',len(kept)<2 or len(distances)<4),
        ('rms',limit(withheld)), ('held p95',limit(p95))] if bad]
    strong=failed+[name for name,bad in [
        ('all rms',limit(all_marks)), ('full p95',limit(row['p95'])),
        ('bilateral pigment',not all(view['iris'].get(k) for k in 'RL')),
        ('pigment rms',limit(pigment))] if bad]
    row.update(colour=ink,all_rms_D=all_marks,held=dict(n_marks=len(column),
        rms_D=withheld,p95_D=p95,n_samples=len(distances),samples=kept,
        failures=failed,strong_failures=strong))
    return [row['rms'],row['p95'],row['mean_arc_iou'],all_marks,
            len(column),withheld,len(distances),p95,ink['pairs'],len(ink['missing']),pigment,
            ' / '.join(failed),' / '.join(strong)]


def evaluate(old,new,card):
    delta=verify_bind(old,new)
    reports={}
    scores={}
    for method,subject in [('sparse',old),('views',new)]:
        views=card[method]
        poses={v['id']:dict(pose=v['pose']) for v in views}
        result=inspect(subject,dict(views=views),dict(stages=dict(joint=dict(scores=poses))),BAND)
        for v in views:
            k=v['id']
            ctrl=card['cameras'][k]
            row=result['views'][k]
            if method=='views':
                row['pose_error_U']=verify_pose(new,v)
                row['guide_indices']=ctrl['indices']
                if CHECK & set(v['register']):
                    raise ValueError('Scored station used in fit')
            scores[k,method]=statistics(row,v,ctrl['kept'],subject)
            if method=='sparse':
                row['standard_pass']=bool(
                    not row['ignored'] and row['n_free'] and row['rms']<=LIMIT
                    and row['p95'] is not None and row['p95']<=LIMIT
                    and row['colour']['pairs'] and not row['colour']['missing'])
        reports[method]=result
    return dict(schema='guide-check/1',sample='guided',mesh=reports['views'],
                sparse=reports['sparse'],controls=card['cameras'],bind_delta_U=delta,
                cohorts=card['groups'],band_D=BAND,threshold_D=LIMIT,gap_D=card['gap_D'],
                scope=card['scope'],absent=card['unregistered']),scores


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('original',type=Path)
    cli.add_argument('cards',type=Path)
    cli.add_argument('gaze_glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    plan=read(args.study/'plan.json')
    shape=plan['design']['calibration']['keys']
    card=read(args.cards)
    # Compare cameras, source readings, eye controls, masks and held index
    # lists with a fresh solve. Do not require bitwise solver diagnostics.
    ref=solve(read(OBS)['views'],shape,read(args.study/'recipe.json'))
    for key in ('schema','shape','unregistered','gap_D','scope'):
        if ref[key]!=card[key]:
            cli.error('Mismatch in '+key)
    if ({k:tuple(v) for k,v in card['groups'].items()}!=ref['groups'] or
            list(card['cameras'])!=list(ref['cameras'])):
        cli.error('Check cohort and shot order')
    for k,c in card['cameras'].items():
        for name in ('indices','input_marks','kept','arc_inputs'):
            if c[name]!=ref['cameras'][k][name]:
                cli.error('Check controls: '+k)
    for branch in ('views','sparse'):
        for actual,expected in zip(card[branch],ref[branch],strict=True):
            a,b=actual.copy(),expected.copy()
            for name in ('pose','look_deg'):
                if not np.allclose(a.pop(name,[]),b.pop(name,[]),rtol=0.,atol=.00001):
                    cli.error('Changed pose: '+actual['id'])
            if a!=b:
                cli.error('Changed observation: '+actual['id'])
    result,scores=evaluate(Study(plan,args.original),Study(plan,args.gaze_glb),card)
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    save(out/'report.json',result)
    save(out/'observed.json',dict(schema='edition-marks/1',views=card['views']))
    save(out/'registered.json',result['mesh']['windows'])
    save(out/'baseline.json',result['sparse']['windows'])
    with (out/'scores.csv').open('x',encoding='utf8',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(('view method free_rms_D full_arc_D iou all_rms_D n_columns columns_D '
                          'n_arc_samples held_p95_D iris_pairs missed iris_D failures stricter').split())
        for k in SAMPLE:
            if k in card['unregistered']:
                writer.writerow([k,'absent']+[None]*11+['control missing']*2)
                continue
            for mode in ('sparse','views'):
                score=scores[k,mode]
                writer.writerow([k,'guided' if mode=='views' else mode,*score])
                print(k,mode,score[5],score[7],score[-2] or 'paired hit',score[-1] or 'strong hit')
    return int(bool(card['unregistered']) or any(s[-1] for (k,m),s in scores.items() if m=='views'))


if __name__=='__main__':
    raise SystemExit(main())
