"""Solve two separate calibrated key poses, then draw them before scene application."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
D=PAIR/'anime-character-drawing/examples'
sys.path[:0]=[str(HERE),str(D),str(PAIR/'lowpoly-character/scripts'),
              str(PAIR/'anime-character-drawing/scripts')]
from fold_arms import fold_arms
from fold_lower import fold_lower
from kite_pose_board import draw
from charfit.camera import rotation
from kite_calibrated import read,issue


def inputs(data):
    # Physical exclusion of all held marks from both deformation adapters.
    return {k:data[k] for k in ('yaw_deg','head_view','seam','ankles','hem_span','head_registration')}


def cervical(m,solution,figure):
    """Register the drawn eye-line to the torso, without scaling the head.

    Use the current working neck width as an offset budget. A different
    animator's eye spacing or impossible gesture becomes a residual, not
    a stretched neck or another skull. Returns an upper-neck pivot in B.
    """
    reg=m['head_registration']
    pose=solution['scores'][m['head_view']]['pose']
    xy=reg['local_origin_xv_B']+np.asarray(pose[:2])*reg['B_per_image_ruler']
    grid=figure['frame']
    width=figure['evidence']['spans']['neck'][0]
    pivot=np.array([0.,grid['eye']-153.,11.])
    chord=np.array([0.,0.,grid['profile_eye_z']])
    q=rotation(*pose[3:])
    yaw=rotation(m['yaw_deg'])
    predicted=(pivot+q@(chord-pivot))[:2]*[1.,-1.]+[0.,grid['eye']]
    limit=width*np.array([.56,.20])
    delta=np.clip(xy-predicted,-limit,limit)
    shift=yaw.T@np.r_[delta*[1.,-1.],0.]
    return dict(pivot_B=pivot,shift_B=shift,shift_limit_B=limit,ink_center_B=xy,
                registered_center_B=predicted+delta,residual_B=predicted+delta-xy,
                scale_ratio=reg['B_per_image_ruler']*pose[2]/grid['ruler'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('plan',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    solution=read(args.solution)['stages']['joint']
    plan=read(args.plan)
    if plan['design']['calibration']['keys']!=solution['params']:
        cli.error('Supply the original standing calibration for this study')
    marks=read(D/'pose_marks.json')
    figure=plan['design']['figure']
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    records={}
    shapes={}
    for k,d in marks['poses'].items():
        m=inputs(d)
        arm,a=fold_arms(figure,m)
        lower,b=fold_lower(figure,m)
        if arm.keys() & lower.keys():
            raise ValueError('Two deformers assigned to the same node')
        shapes[k]=dict(arm,**lower)
        # The head window already has camera motion baked into its *fit*,
        # not into its geometry. Remove the torso yaw before rotating the head.
        view=m['head_view']
        angles=solution['scores'][view]['pose'][3:]
        local=rotation(m['yaw_deg']).T@rotation(*angles)
        records[k]=dict(arms=a,lower=b,anchors=m,yaw=m['yaw_deg'],
                        closed=(k=='I00'),aim=angles,head_local=local,
                        cervical=cervical(m,solution,figure))
        if k=='I04' and plan['design'].get('diagonals'):
            # Copy a *head-local* gaze, not the rotation of the head.
            records[k]['gaze_sample']=dict(frame=70,angles=plan['design']['diagonals']['70'])
    draw(figure,dict(schema=marks['schema'],poses={k:v['anchors'] for k,v in records.items()}),
         records,out)
    issue(out/'joints.json',dict(schema='kite.postures/1',records=records,
          scope='Two discrete pose proposals; not movement, not hidden joint ground truth.',
          plan=dict(calibration=plan['design']['calibration'],figure=figure)))
    for k,parts in shapes.items():
        np.savez_compressed(out/(k+'.npz'),**parts)
    print('Inspect',out/'poses.png','before applying the pose keys.')


if __name__=='__main__':
    main()
