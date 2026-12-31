"""Compare every pair of normalized, open-eye drawings after scoring.

Diagnostic only; does not refit cameras or modify a calibration file.
All supplied views must have visible pupil.R, pupil.L, nose and chin.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from charfit.sight import common_drop,read_band


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('observations',type=Path)
    for k in ('nose-drop','nose-z','chin-z'):
        cli.add_argument('--'+k,type=float,nargs=2,required=True,metavar=('LOW','HIGH'))
    cli.add_argument('--nose-extra',type=float,required=True,help='Additional proxy radius in view units')
    cli.add_argument('--chin-extra',type=float,required=True,help='Additional chin radius in chord units')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    views=json.loads(args.observations.read_text('utf-8-sig'))['views']
    if (min(args.nose_extra,args.chin_extra)<0. or
            any(v.get('closed') or v.get('closure') or 'look_deg' in v for v in views)):
        cli.error('Check neutral frontal assumptions and nonnegative uncertainties')
    result=dict(schema='sight-pairs/1',observations={},tests=[])
    for v in views:
        result['observations'][v['id']]={}
        for k in ('chin','nose'):
            q,tol=read_band(v,k)
            result['observations'][v['id']][k]=dict(cross_axes=q.tolist(),tolerance=tol)
    for nose in sorted({0.,args.nose_extra}):
        rows=deepcopy(views)
        for v in rows:
            v['marks']['nose'][1]+=nose
        for chin in sorted({0.,args.chin_extra}):
            hits=common_drop(rows,args.nose_drop,args.nose_z,args.chin_z,extra=chin,pairwise=True)
            n=sum(a['excluded'] for a in hits)
            result['tests'].append(dict(nose_extra=nose,chin_extra=chin,excluded=n,pairs=hits))
            print(f'additional nose={nose}, chin={chin}: {n}/{len(hits)} pairs excluded')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
