"""A post-study rigidity bound and a missing-anchor sensitivity experiment.

Never rewrite the sealed records or call an omitted landmark repaired. Read
the original GLB to measure a rigid pair. For incompatible controls, remove
BOTH from the camera packet and read the second delivery with the old mask.
"""
import argparse
from pathlib import Path

import numpy as np

from reproject import Study, inspect, lip, neutral, read, save
from gaze_score import verify_bind, verify_pose, cuts
from guided_score import statistics, LIMIT, BAND
from match_edition import disk_check, chord
from charfit.guides import projected_span
from pose_cards import fit, draw_curves, Portrait
from guided_cards import SAMPLE


def interval(study):
    _,_,parts=study.get(1)
    O,D=neutral(study)
    p=parts[study.face_id][0]
    chin=p[p[:,1]<p[:,1].min()+study.eps].mean(0)
    return (lip(study,p)['mouth']-O)/D,(chin-O)/D


def dark_profile(subject,v):
    """Supplementary check at the RAW measured cross, not at a moving landmark."""
    q=chord(v)
    field={}
    for tag in 'RL':
        a,b=[v['marks'][t+tag] for t in ('up.','low.')]
        heights=q.local([a[0],b[0]])[:,1]-q.local(v['marks']['pupil.'+tag][0])[1]
        field[tag]=[[0.,*(heights*q.span*v['ruler_px']),max(a[1],b[1])*v['ruler_px']]]
    result=disk_check(subject,v,v['pose'],{},field=field)
    return dict(stations=result['columns'],scores=cuts(result))


def reconsider(base,original,guide,cfg):
    if tuple(v['id'] for v in guide['views'])!=SAMPLE or guide['unregistered']:
        raise ValueError('First complete the paired guide study')
    verify_bind(base,original)
    pair=interval(base)
    model=Portrait(guide['shape'],cfg['style'])
    result=dict(schema='aim-study/1',scope='Sensitivity only. No withheld claim.',
                shape=guide['shape'],views=[],testing={},base_pair_D=pair)
    for v in guide['views']:
        key=v['id']
        verify_pose(original,v)
        camera=guide['cameras'][key]
        ceiling=camera['seed'][2]+.21   # fixed scale ceiling from pose_cards
        marks=v['marks']
        row=projected_span(*pair,marks['mouth'],marks['chin'],max_scale=ceiling)
        row.update(max_scale=ceiling,original_ink=dark_profile(original,v))
        result['testing'][key]=row
        if row['endpoint_lower_bound']<=LIMIT:
            continue
        dispute={'chin','mouth'}
        reduced=dict(v,marks={k:p for k,p in marks.items() if k not in dispute})
        c=fit(reduced,cfg['conditioning'],model,use_ink=False,stations=(1./3.,))
        if c['indices']!=camera['indices'] or dispute.intersection(c['input_marks']):
            raise ValueError('Do not change guide locations or reintroduce excluded marks')
        row['controls']=dict(c,kept=camera['kept'])
        result['views'].append(dict(v,pose=c['pose'],look_deg=c['look_deg'],
            glb_frame=107+10*len(result['views']),register=c['input_marks']))
    return result


def score(base,new,packet,out):
    delta=verify_bind(base,new)
    views=packet['views']
    poses={v['id']:dict(pose=v['pose']) for v in views}
    measured=inspect(new,dict(views=views),dict(stages=dict(joint=dict(scores=poses))),BAND)
    for v in views:
        key=v['id']
        ctrl=packet['testing'][key]['controls']
        row=measured['views'][key]
        row['pose_error_U']=verify_pose(new,v)
        row['guide_indices']=ctrl['indices']
        statistics(row,v,ctrl['kept'],new)
        row['exact_ink']=dark_profile(new,v)
        print(key,'full arc',row['p95'],'all marks',row['all_rms_D'],'eye proxy',row['held']['rms_D'])
    save(out/'registered.json',measured['windows'])
    save(out/'observed.json',dict(schema='edition-marks/1',views=views))
    save(out/'report.json',dict(schema='span-check/1',sample='disputed',mesh=measured,
         scope=packet['scope'],bind_delta_U=delta))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('original',type=Path)
    cli.add_argument('folder',type=Path,help='Guided study with cards.json and rig/Gaze.glb')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--measure',type=Path,help='Folder with new cards.json and rig/Gaze.glb')
    args=cli.parse_args()
    plan=read(args.study/'plan.json')
    base=Study(plan,args.original)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.measure:
        packet=read(args.measure/'cards.json')
        if packet['shape']!=plan['design']['calibration']['keys'] or 'testing' not in packet:
            cli.error('Measure the disputed camera packet on its original head')
        return score(base,Study(plan,args.measure/'rig/Gaze.glb'),packet,args.out)
    cfg=read(args.study/'recipe.json')
    packet=reconsider(base,Study(plan,args.folder/'rig/Gaze.glb'),read(args.folder/'cards.json'),cfg)
    save(args.out/'cards.json',packet)
    draw_curves(args.out,packet['shape'],cfg['style'],packet['views'])
    print('Flagged', [v['id'] for v in packet['views']])


if __name__=='__main__':
    main()
