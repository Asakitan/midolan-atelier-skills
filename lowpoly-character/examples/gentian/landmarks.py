"""Test four frozen views and a second print; no picture-specific alignment."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(PAIR/'anime-character-drawing/scripts'),str(PAIR/'lowpoly-character/scripts')]
from charbuild.observatory import Edition, read, save
from charbuild.gauge import neutral, observed, evaluate, similarity, eye_line
from charfit.camera import Camera


def held(edition,records):
    m=neutral(edition)
    marks=m.markers
    a=edition.plan['design']['axes']
    origin=[a['u0'],a['v0']]
    side=[a['side_u0'],a['side_v0']]
    opposite=[observed(records['P4'],'pupil.R')[0]-marks['pupil.R'][2],side[1]]
    cameras={'P1':Camera(1.,origin),'P2':Camera(1.,side,-90.),'P4':Camera(1.,opposite,90.),
             'E':similarity(records['E'],m.eyes())}
    results={}
    for name,cam in cameras.items():
        record=records[name]
        D=eye_line(record)[1] if name=='E' else edition.D
        score=evaluate(m,record,cam,D,profile=name in ('P2','P4'),limited=name in ('P1','P2'))
        if name=='P4':
            # Distinguish the visible extremum from a far edge or the
            # profile appearance of a tiny frontal tint/painted mouth.
            score['diagnostic']={k:np.linalg.norm(score['raw'][k]-observed(record,k))
                                 for k in ('in.R','out.R')}
        results[name]=score
        print(name, 'visible arc P95/D %.4f'% (score['skin']['P95_px']/D),
              'landmarks/D',round(score['marks_rms_px']/D,4) if score['markers'] else '-',
              'ink RMS/D %.4f'%(score['iris_rms_px']/D),'missing',score['missing'],
              'issues',score['failures'])
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    model=Edition(read(args.folder/'plan.json'),args.folder/'Gentian.glb')
    tested=held(model,read(HERE/'verification.json'))
    save(args.out,dict(frozen=True,source='Actual Gentian GLB; P1/P2 = held stations, P4 correlated angle, E separate design.',
                       results=tested))
    return int(any(row['failures'] for row in tested.values()))


if __name__=='__main__':
    raise SystemExit(main())
