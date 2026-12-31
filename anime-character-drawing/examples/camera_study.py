"""Camera sensitivity vs design conflict; run on enrollment observations only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from series_fit import collection, draft_camera, fixed, read, issue
from charfit.sight import common_drop, read_band, check_pose, Sight, ocular
from charfit.sections import Portrait
from charfit.inverse import (camera, mark_error, outline_error, report_view)


def lens_scan(view,model):
    """Over-optimistic pose-only comparison; marks and contour ARE fitted.

    Focal length and distance are not independently observable at a single
    subject scale. Scan camera distance / chord while retaining a free image
    magnification. The calibrated projection is still reported separately.
    """
    if view['role']!='fit':
        raise ValueError('Never promote evaluation data to camera controls for this scan')
    p=np.asarray(view['pose'])
    bounds=np.array([.18,.18,.27,22.,18.,12.])
    rows=[]
    for dist in (None,16.,8.,4.):
        def pack(x):
            pose=list(p+bounds*x)
            return pose if dist is None else pose+[dist]
        def f(x):
            marks,curves=model.draw(view,camera(pack(x)))
            e=list(x)
            e.extend(mark_error(view,marks))
            for k,line in view['traces'].items():
                gap=outline_error(line,curves[k])
                e.extend(gap/line['sigma']*np.sqrt(6./len(gap)))
            return np.asarray(e)
        q=least_squares(f,np.zeros(6),bounds=(-1.,1.),loss='soft_l1',ftol=1.e-6)
        if not q.success:
            raise ValueError(q.message)
        r=report_view(view,model,pack(q.x))
        rows.append(dict(distance_D=dist,pose=r['pose'],on_limits=q.active_mask.tolist(),
                         cost=float(q.cost),rms_D=r['mark_rms'],arc_p95_D=r['skin_p95'],
                         controls_D={k:r['marks'][k]['norm'] for k in view['register']}))
    return rows


def exercise():
    """Check the change of chart, not the aesthetics of any portrait."""
    a=Sight.between([31.,412.],[314.,346.])
    points=np.array([[0.,-.23,.41],[-.5,0,0],[.5,0,0],[.23,-.55,.3]])
    checks=[]
    for first,second in product(range(-6,7),range(-4,5)):
        angles=np.deg2rad([first*11.,second*6.])
        nose=ocular(points[0],*angles)@(a.span*a.basis)+a.centre
        inverse=a.solve(nose,.23,.41)
        checks.append([np.max(abs(angles-inverse)),check_pose(a,points,*inverse)])
    if np.max(checks)>1.e-9:
        raise ValueError('Ruler transform failed')
    return dict(n=len(checks),max_radians=float(np.max(checks,axis=0)[0]),
                max_projection_D=float(np.max(checks,axis=0)[1]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    obs,table=collection()
    params=read(args.solution)['stages']['joint']['params']
    style=obs['style']
    camera_design=draft_camera(params,style,'R')
    def bounds(key):
        x=camera_design[key]
        d=camera_design[key+'_step']
        return [x-d,x+d]
    def solve(keys,*,widen=False,extra=0.):
        h,z=(bounds('drop'),bounds('depth'))
        if widen:
            h,z=[.16,.29],[.295,.56]
        return common_drop([table[k] for k in keys],h,z,[-.12,.23],extra=extra)
    sets=['R14','I09']
    state=Portrait(params,style)
    conflict=dict(old_cels=solve(sets),with_extra_chin_tolerance=solve(sets,extra=.05),
                  wide_nose_prior=solve(sets,widen=True),two_stills=solve(['C1','C2']))
    # Two pre-existing shots independently show why there is a difference
    # between a pose-only fit and artwork fidelity.
    cameras={}
    for key in ('turn','hold-turn'):
        view,reg=fixed(table[key],camera_design)
        view['role']='fit'
        measured=report_view(view,state,view['pose'])
        cameras[key]=dict(sparse_registration=reg,
                  sparse_score=[measured['mark_rms'],measured['skin_p95']],
                  using_the_entire_drawing=lens_scan(view,state))
    readings={}
    for key in ('R14','I09','C1','C2'):
        readings[key]={field:dict(observation=q.tolist(),reading_bound_D=e)
                for field in ('nose','chin') for q,e in [read_band(table[key],field)]}
    result=dict(schema='sight-diagnosis/1',chart=exercise(),bands=readings,conditions=conflict,
        lens=cameras,limits=['Exclusion applies only to the stated orthographic neutral-gaze chart.',
          'Changing gaze, perspective, pen placement, tolerance or shape priors changes that claim.',
          'A surviving box is not a solution. The lens scan reuses points for pose and diagnosis.'])
    issue(args.out,result)
    for k,v in conflict.items():
        print(k,'excluded:',v['excluded'],'undecided cells:',v['not_excluded'])


if __name__=='__main__':
    main()
