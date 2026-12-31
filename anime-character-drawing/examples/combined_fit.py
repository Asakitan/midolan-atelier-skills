"""One supervised face, six existing illustrations, one correlated reverse.

The scene geometry is immutable across all cameras. Earlier holdouts I07,
I00 and sheet-front are deliberately RETIRED in this subsequent calibration.
Enrollment consumes no drawings beyond the original seven-window file and
its extra observed pigment chords. A new test requires a different file.
"""
import argparse
import copy
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from charfit.evidence import support_arc
from charfit.eyes import temporal_weight
from charfit.inverse import Inverse, camera, report_view, outline_error
from charfit.posing import register_block, align_iris_pitch
from charfit.sections import Portrait
from series_fit import Plate,priors,draft_camera,fixed,chord
from kite_calibrated import read,issue,design,figure_fit,eye_seat_spec,prepare_pen
from kite_board import draw
from kite_figure import draw as draw_figure


# Relative editing budgets, not measured click uncertainties. Keep the
# strongest correction on the former turn failure without discarding the
# approved frontal portrait or the genuine side drawing.
BUDGET={'portrait':.65,'turnaround':.78,'side':.79,'turn':.63,'hold-turn':.38,'hold-shut':.70}
ANGLES={'hold-turn':52, 'turn':70}
STOPS=np.arange(-15.,15.01,2.5)
RESERVED=('N40','N43','N44','N46','N53','N67','N76','N77','N82','N83')


class Common(Plate):
    def regularize(self):
        d=self.p
        # A sharp turn at the ink tip is intentional. Another one lower
        # down, visible only around 45-60 degrees, usually isn't.
        y=np.linspace(.34,.91,22)
        _,_,z,w,a,_=self.section(y).T
        t=np.deg2rad([35.,45.,60.,68.])[:,None]
        h=z*np.sin(t)+np.hypot(.5*w*np.cos(t),a*np.sin(t))
        bend=np.diff(self.width(np.linspace(.32,.92,34)),n=2)
        angle=np.arctan2(-self.width.derivative()(np.linspace(.10,.94,43)),self.h)
        # A soft cheek banks toward the chin in one turn. A concave
        # pocket on a face with no dimple is still a defect under hair.
        turn=np.diff(angle)
        fair=np.r_[np.minimum(0.,turn)/np.deg2rad(.60),
                   np.diff(turn)/np.deg2rad(1.65)]
        return np.r_[super().regularize(),fair,
                     (np.maximum(0.,np.diff(h,axis=1)+.0004)/.0018).ravel(),bend/.0037,
                     (d['tip_width']-.043)/.019,(d['mouth_z']-d['chin_z']-.20)/.034,
                     (d['mouth_z']-.30)/.035,(d['chin_z']-.106)/.024]


def enrol(original,conditioning,seed):
    """Preserve original observations. Construct a separate design objective."""
    v=copy.deepcopy(original)
    k=v['id']
    if k in ANGLES:
        v,_=fixed(v,conditioning)
    if k=='hold-shut':
        v['pose']=seed['scores'][k]['pose']
    v['role']='fit'
    v['bounds']=([0.]*6 if k in ('portrait','side') else
                 [.023,.030,.043,1.,4.,1.25] if k=='turnaround' else
                 [.15,.13,.18,22.,16.,8.])
    for key,item in v['marks'].items():
        auxiliary=key.split('.')[0] in ('neck','arc','collar','neck_front')
        scale=.25 if auxiliary else (1.7 if item[2]=='tint_proxy' else 1.)
        if key.startswith('pupil.'):
            scale=.70
        item[1]=BUDGET[k]*np.hypot(.40*item[1],.026*scale)
        if k=='turnaround' and key.startswith('pupil.'):
            item[1]=.022
        if auxiliary:
            item[1]=np.hypot(item[1],.070)
    for line in v['traces'].values():
        line.update(sigma=BUDGET[k]*np.hypot(.018,.60*line['sigma']),effective=6.)
    return v


def hinge(model):
    """Bound the depth response, not the opening or globe dimensions.

    Along each sampled station z = z0 + k*w(t)*dy. For dy<0 we get an
    upper bound on k. With k>=0 opening heights above the chord cannot
    lower the minimum. Test the whole discrete construction afterwards.
    """
    t=.5-.5*np.cos(np.linspace(0.,np.pi,257))
    d=model.p
    preferred=d['outer_return']
    safe=preferred
    minimum=np.inf
    for s in (-1,1):
        _,_,a,b=model.corners(s)
        c=model.globe(s)[0]
        for b0 in (0.,1.):
            lip=model.aperture(t,side=s,blink=b0)
            dh=(lip[:,:,1]-(a+(b-a)*t))*temporal_weight(t)
            slack=lip[:,:,2]-c[2]
            minimum=min(minimum,slack.min())
            active=dh<0.
            if active.any():
                safe=min(safe,preferred+np.min((slack[active]-model.style['cup_guard'])/-dh[active]))
    if safe<0.:
        raise ValueError('Rebuild the orbital chart around its own axis')
    return dict(before=preferred,minimum_front_D=minimum,after=safe)


def support_enrol(state,views):
    # Compare a dense *un-cut* projected skin, not the convex hull approximation.
    # Only the two enrolled oblique views have both cheek arcs and visible irises.
    rings=state.rings(np.linspace(.175,1.,81),count=100)
    pts=rings.reshape(-1,3)
    ids=np.arange(len(pts)).reshape(rings.shape[:2])
    edges=np.concatenate([np.stack([ids,np.roll(ids,1,axis=1)],-1).reshape(-1,2),
                          np.stack([ids[:-1],ids[1:]],-1).reshape(-1,2)])
    scores={}
    for v in views:
        cam=camera(v['pose'])
        segments=cam.project(pts)[edges]
        centre=cam.project([0.,.25,-.71])
        errors=[]
        for line in v['traces'].values():
            projected=support_arc(segments,line['xy'],centre,step=.003,pad=.07)
            errors.extend(outline_error(line,projected))
        scores[v['id']]=float(np.sqrt(np.mean(np.square(errors))))
    return scores


def malar_plane(params,style,angles):
    # Same correction at every angle. The apex and profile do not move.
    # Model a wider support under the zygomatic arch up to the oral plane.
    options=[]
    for step in np.linspace(0.,1.,8):
        band=[-.38-.33*step,-.04-.36*step,.22,.58]
        style['brow_plane']['band']=band
        scores=support_enrol(Portrait(params,style),angles)
        cost=sum(v*v for v in scores.values())+(.011*step)**2
        options.append(dict(band=band,rms=scores,cost=cost))
    style['brow_plane']['band']=min(options,key=lambda q:q['cost'])['band']
    return options


def look(model,v,observed):
    eyes=[]
    for k,side in [('R',-1.),('L',1.)]:
        centre,n=model.globe(side)
        eyes.append(dict(center=centre,axis=n,radius=model.p['radius'],iris=model.p['iris'],
            cross=v['marks']['pupil.'+k][0],rows=observed.get(k,[])))
    return align_iris_pitch(camera(v['pose']),chord(v),eyes,yaw_deg=v['look_deg'][0],
              pitches_deg=np.linspace(-9.,9.,145),min_room=.55/v['ruler_px'],
              centre_sigma=.030,edge_sigma=.032,pitch_sigma=8.,prior_weight=.125)


def aperture_rest(model,v):
    """Weighted projection of the frontal ink onto the existing lid motion.

    Endpoints and crest of the upper stroke only. A dark lower pigment
    bound is not a reliable anatomical lid marker. This is one symmetric
    expression on the rig, not a lens-dependent vertex correction.
    """
    if max(abs(x) for x in v['pose'][3:5])>1.e-6:
        raise ValueError('Use the frontal paper view for this expression estimate')
    cam=camera(v['pose'])
    a=model.draw(v,cam)[0]
    b=model.draw(dict(v,closure=1.),cam)[0]
    selected={k:r for k,r in v['marks'].items() if k.split('.')[0] in ('up','in','out')}
    offset=np.concatenate([(a[k]-p)/sd for k,(p,sd,_) in selected.items()])
    direction=np.concatenate([(b[k]-a[k])/sd for k,(_,sd,_) in selected.items()])
    h=float(-offset@direction/(direction@direction))
    if not 0<h<.25:
        raise ValueError('The observed expression is outside the first lid interval')
    return dict(closure=h,used=list(selected),frame=49)


def solve(seed,observed):
    keys=seed['params']
    style=copy.deepcopy(observed['style'])
    style.update(orbital_fan=.70,brow_plane=dict(fullness=.54,band=[-.38,-.04,.22,.58]))
    reg=draft_camera(keys,style,'D')
    pool={q['id']:q for q in observed['views']}
    data=[enrol(pool[k],reg,seed) for k in BUDGET]
    prior=priors(keys,observed)
    prior.update(lip_move=[0.,.046,-.070,.065],tip_move=[0.,.07,-.104,.128],
          cant_deg=[keys['cant_deg'],6.,14.,38.],radius=[keys['radius'],.022,.313,.384],
          out_z=[keys['out_z'],.143,-.28,.018],arch_z=[keys['arch_z'],.084,-.085,.216],
          outer_return=[.60,.10,.45,1.20],in_dx=[0.,.018,-.026,.026],
          out_dx=[0.,.03,-.04,.04],in_lift=[0.,.006,-.011,.011],out_lift=[0.,.012,-.022,.022])
    def make(p):
        return Common(p,style)
    solver=Inverse(data,prior,make)
    fit_keys=('chin_drop mouth_drop tip_move lip_move malar cheek jaw low_jaw round tip_width '
              'split_shift in_x out_x in_y up_y out_y low_y in_z out_z arch_z lower_skew '
              'cant_deg radius iris in_dx out_dx in_lift out_lift').split()
    steps=[]
    for step in range(5):
        model=make(solver.params)
        registrations={}
        for v in data:
            k=v['id']
            r=register_block(model,v,solver.poses[k],horizontal=STOPS if k in ANGLES else None,spread=18.)
            if k in ANGLES:
                v['look_deg']=[r['horizontal_deg'],0.]
            registrations[k]=r
            solver.poses[k]=np.array(r['pose'])
        run=solver.step('bundle',fit_keys,budget=135,loss='linear')
        steps.append(dict(cameras=registrations,iteration=step+1,solve=vars(run),
                          physical=make(solver.params).p))
    params=steps[-1]['physical'].copy()
    guard=hinge(Portrait(params,style))
    params['outer_return']=guard['after']
    views=[]
    for v in data:
        k=v['id']
        row=copy.deepcopy(pool[k])
        row.update(role='fit',pose=solver.poses[k].tolist(),bounds=[0.]*6)
        if k in ANGLES:
            row.update(look_deg=v['look_deg'].copy(),glb_frame=ANGLES[k])
        views.append(row)
    oblique=[v for v in views if v['id'] in ANGLES]
    planes=malar_plane(params,style,oblique)
    direction={}
    strokes=read(HERE/'ink_rows.json')['views']
    model=Portrait(params,style)
    for v in oblique:
        k=v['id']
        direction[k]=look(model,v,strokes[k])
        v['look_deg'][1]=direction[k]['best']['pitch_deg']
    front=next(v for v in views if v['id']=='portrait')
    settle=aperture_rest(model,front)
    front.update(closure=settle['closure'],glb_frame=settle['frame'])
    # This is a correlation check. It was not an input to the bundle.
    views.append(copy.deepcopy(pool['reverse']))
    poses={v['id']:dict(pose=v['pose'],look=v.get('look_deg')) for v in views}
    stages={}
    for name,p,s in [('baseline',keys,observed['style']),('joint',params,style)]:
        est=Portrait(p,s)
        stages[name]=dict(params=p,scores={v['id']:report_view(v,est,v['pose']) for v in views})
    solution=dict(schema='portrait-solution/1',training=list(BUDGET),stages=stages)
    recipe=dict(edition='B',conditioning=reg,cameras=poses,style=style,parameters=prior,
        training=list(BUDGET),reserved=list(RESERVED),development=[],budgets=BUDGET,passes=steps,hinge=guard,
        support_trials=planes,pitch_solve=direction,settle=settle,
        scope='Supervised calibration incl. the old failures; report no original views as blind.')
    return solution,recipe,views


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    obs=read(HERE/'atelier_measurements.json')
    seed=read(args.solution)
    if (args.out.exists() or seed.get('schema')!='portrait-solution/1' or
            seed['training']!=[v['id'] for v in obs['views'] if v['role']=='fit']):
        cli.error('Use the initial measured portrait solution and a new output directory')
    solution,recipe,views=solve(seed['stages']['joint'],obs)
    figure=read(HERE/'uniform.json')
    body=figure_fit(figure)
    plan=design(solution,dict(obs,style=recipe['style']),figure)
    prepare_pen(plan,'quill')
    plan['design']['settle']=recipe['settle']['closure']
    plan['design']['diagonals']={str(v['glb_frame']):v['look_deg'] for v in views if v['id'] in ANGLES}
    args.out.mkdir(parents=True)
    scores=solution['stages']['joint']['scores']
    for key,obj in {'plan':plan,'body-fit':body,'fit':dict(id='Kite',combined=True,views=scores),
                    'seat-config':eye_seat_spec(plan),'solution':solution,'recipe':recipe,
                    'observations':dict(schema='edition-marks/1',views=views)}.items():
        issue(args.out/(key+'.json'),obj)
    from camera_curves import draw_curves
    draw(args.out)
    draw_figure(figure,args.out/'uniform')
    draw_curves(args.out,solution['stages']['joint']['params'],recipe['style'],views)
    for k,q in scores.items():
        print(f"{k}: geometric RMS {q['mark_rms']:.4f} D; arc P95 {q['skin_p95']:.4f} D")


if __name__=='__main__':
    main()
