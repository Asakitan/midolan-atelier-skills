"""Second pass after finding incompatible illustration editions.

Each plate uses a single 3D mesh in all its cameras. A chord and a weak
colour accent register the cameras. Held readings are in a different input
file: construction does not load them. No render-derived target images.
"""
import argparse
import copy
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from charfit.inverse import Inverse, camera, report_view
from charfit.sections import Portrait
from charfit.sight import Sight
from kite_calibrated import read,issue,design,eye_seat_spec,figure_fit,prepare_pen
from kite_board import draw
from kite_figure import draw as draw_figure

# Calibration labels, not a library of universal face ratios. The earlier
# failures are visible in the record. I09/I12 have their own length conflict.
EDITS={'C':('C2','C1'),'R':('hold-turn','R14','I15','I09','I12'),'E':('turn','E04','E31'),
       'D':('R06','R16','R17')}
BLIND={'C':('C3',),'R':('R06','R16'),'E':('E10','E20'),
       'D':('D33','D35','D36','D41','D49','D68','D71','D79')}
DEVELOP={'C':(),'R':('R17',),'E':(),'D':()}


def collection(edition=None):
    data=read(HERE/'atelier_measurements.json')
    pool={q['id']:q for table in (data,read(HERE/'external_checks.json'),
          read(HERE/'series_design.json')) for q in table['views']}
    if edition=='D':
        # Retired observations of the earlier experiment. A separate
        # cohort file is the only valid out-of-sample input for D.
        pool.update({v['id']:v for v in read(HERE/'series_reserve.json')['views']
                     if v['id'] in EDITS['D']})
    return data,pool


def chord(view):
    return Sight.between(*[view['marks'][k][0] for k in ('pupil.R','pupil.L')])


def fixed(view,reg):
    """Map only the three *control* clicks to an orthographic camera."""
    v=copy.deepcopy(view)
    m=v['marks']
    if (set(v['register'])!={'pupil.R','pupil.L','nose'}
            or not all(k in m for k in v['register'])):
        raise ValueError('This chart needs two distinct crosses and a visible nose tint')
    line=chord(v)
    point,sd,_=m['nose']
    d,z=reg['drop'],reg['depth']
    a=line.register(point,d,z,deviation=np.hypot(sd,reg['proxy_sigma']),
                    tilt_prior=reg['tilt_prior'],scale_prior=reg['scale_prior'])
    a['sensitivity']=line.sensitivity(point,d,z,delta_mark=sd,delta_drop=reg['drop_step'],
                                      delta_depth=reg['depth_step'])
    a['pairs']={}
    for k in ('in','out','up','low'):
        l,r=k+'.R',k+'.L'
        if l in m and r in m:
            a['pairs'][k]=line.pair(m[l][0],m[r][0])
    v.update(pose=a['pose'],bounds=[0.]*6)
    return v,a


def edge_controls(model,view,cam,sampled):
    from charfit.camera import rotation
    from charfit.eyes import iris_frame
    line=chord(view)
    radius=model.p['iris']
    pole=np.sqrt(model.p['radius']**2-radius**2)
    errors=[]
    for side,key in ((-1,'R'),(1,'L')):
        if not sampled.get(key):
            continue
        c,n=model.globe(side)
        axis=rotation(*view.get('look_deg',[0.,0.]))@n
        basis=iris_frame(axis)
        u=cam.project(c+pole*axis)
        q=line.local(u)
        a=line.basis@np.diag([1.,-1.])@cam.R[:2]@basis[:,:2]*(cam.scale*radius/line.span)
        cov=a@a.T
        rows=line.local(np.array(sampled[key]))
        t=rows[:,:,1].mean(1)-q[1]
        # Horizontal cross-section of the orthographically projected disc.
        centre=q[0]+cov[0,1]*t/cov[1,1]
        width=np.sqrt(max(0.,np.linalg.det(cov)/cov[1,1])*np.maximum(0.,1.-t*t/cov[1,1]))
        pair=np.stack((centre-width,centre+width),axis=1)
        errors.extend(((pair-rows[:,:,0])*np.sqrt(3./len(rows))/.036).ravel())
        # The centre of each measured row has to be INSIDE the projected aperture.
        # A correct ellipse with the bottom cut away is still a failed read.
        # This local frontal/oblique chart excludes a folded-over far rim.
        aperture=model.aperture(np.linspace(0.,1.,53),side=side)
        uv=line.local(cam.project(aperture))
        for j,sign in [(0,1.),(1,-1.)]:
            rim=uv[j,::side]
            if np.any(np.diff(rim[:,0])<=0):
                raise ValueError('A folded aperture needs a first-hit solve')
            # Interpolate on the lip, not the printed dark contour.
            x=rows[:,:,0].mean(1)
            gap=sign*(np.interp(x,rim[:,0],rim[:,1])-rows[:,:,1].mean(1))
            errors.extend((np.maximum(0.,gap+.006)/.014).ravel())
    return errors

def condition_turn(view,p,style):
    """Calibrate a known three-quarter source with a discrete horizontal look.

    This is a supervised pose fit, never a test camera. The sample times are
    indices of the actual neutral-head eye sweep, not per-eye screen offsets.
    """
    from scipy.optimize import least_squares
    from charfit.inverse import outline_error
    if view['role']!='fit' or view['id']!='turn':
        raise ValueError('Extra pose freedom is reserved for the enrolled three-quarter drawing')
    prior=np.asarray(view['pose'],float)
    limit=np.array([.12,.09,.19,16.,13.,8.])
    model=Portrait(p,style)
    samples=read(HERE/'ink_rows.json')['views'][view['id']]
    records=[]
    for frame in range(55,68):
        angle=(frame-61)*2.5
        proposal=dict(view,look_deg=[angle,0.])
        def residual(x):
            points,lines=model.draw(proposal,camera(prior+limit*x))
            e=list(x)
            for k,(xy,s,typ) in proposal['marks'].items():
                # A common drawing budget, not an assertion that the clicks
                # have this accuracy. Keep the pigment anchor soft.
                unit=s if k=='nose' else (.026 if k in view['register'] else .023)
                e.extend((points[k]-xy)/unit)
            for k,v in proposal['traces'].items():
                d=outline_error(v,lines[k])
                e.extend(d*np.sqrt(5./len(d))/.029)
            e.extend(edge_controls(model,proposal,camera(prior+limit*x),samples))
            return np.asarray(e)
        fit=least_squares(residual,np.zeros(6),bounds=(-1.,1.),ftol=1.e-6)
        if not fit.success:
            raise ValueError(fit.message)
        records.append(dict(frame=frame,look=[angle,0.],pose=(prior+limit*fit.x).tolist(),
                            cost=float(2.*fit.cost+(angle/7.5)**2),bounds=fit.active_mask.tolist()))
    best=min(records,key=lambda q:q['cost'])
    view.update(glb_frame=best['frame'],look_deg=best['look'],pose=best['pose'])
    return records


def draft_camera(p,style,edition):
    # Use the actual location of the small tint on the PAPER chart, not
    # the bridge tip. Its 3D depth is supplied by the profile-informed prior.
    h=15./70.5
    model=Portrait(p,style)
    z=float(model.front(h/p['chin_drop']))
    # In the still and redraw families the pigment moves much more than
    # the observed lid spans support. Test a weak tint and a tighter tilt
    # prior. Keep both the unconstrained and the regularized pose in full.
    wide=edition in ('R','D')
    return dict(drop=h,depth=z,drop_step=.030,depth_step=.065,
                proxy_sigma=.053 if wide else .066,tilt_prior=[24.,11.] if wide else [16.,8.],
                scale_prior=.15 if wide else .094)


def priors(base,obs):
    prior=copy.deepcopy(obs['priors'])
    for k,r in prior.items():
        r[0]=base[k]
    # Allow colour-art editions with a longer lower face, but keep the
    # same upper skull, silhouette limits and working unit as the base.
    for k,(sd,lo,hi) in {
        'chin_drop':(.085,.73,.946),'mouth_drop':(.060,.426,.583),
        'malar':(.046,.817,1.00),'cheek':(.048,.614,.828),
        'jaw':(.071,.374,.660),'low_jaw':(.058,.183,.462),
        'round':(.043,.076,.220),'tip_width':(.028,.020,.097),
        'in_y':(.034,.082,.195),'up_y':(.036,.095,.219),
        'out_y':(.055,.023,.201),'low_y':(.038,-.232,-.142),
        'in_x':(.040,.193,.301),'out_x':(.052,.727,.864),
        'out_z':(.08,-.304,-.061),'arch_z':(.035,.066,.210),
        'in_z':(.036,.129,.241)
    }.items():
        prior[k]=[base[k],sd,lo,hi]
    prior['split_shift']=[0.,.17,-.08,.335]
    return prior


class Plate(Portrait):
    """Small preshaped depth adjustments, retaining the tip and the return."""
    def __init__(self,param,style):
        d=dict(param)
        d['below_nose_z']+=.41*d['lip_move']
        d['mouth_z']+=d['lip_move']
        d['lip_chin_z']+=.56*d['lip_move']+.44*d['tip_move']
        d['chin_arc_z']+=.86*d['tip_move']
        for key in ('chin_z','chin_back_z'):
            d[key]+=d['tip_move']
        d['throat_z']+=.45*d['tip_move']
        del d['lip_move'],d['tip_move']
        super().__init__(d,style)

    def regularize(self):
        terms=super().regularize()
        d=self.p
        # Keep the shallow pencil arch, no triangular dent at the top of
        # the chord or abrupt reverse in the transition to the temple.
        k=(.5-d['in_x'])/(d['out_x']-d['in_x'])
        head=d['up_y']-((1.-k)*d['in_y']+k*d['out_y'])
        prior=np.r_[terms,max(0.,.009-head)/.003,(head-.028)/.022,
                    max(0.,d['chin_arc_z']-d['lip_chin_z']+.010)/.006]
        if 'out_dx' not in d:
            # Reject a good frontal fit that juts out below the oral line
            # at 45-60 degrees. The central nasal relief is excluded here.
            q=np.linspace(.37,.91,19)
            _,_,z,w,a,_=self.section(q).T
            yaw=np.deg2rad([35.,45.,55.,60.,68.])[:,None]
            h=z*np.sin(yaw)+np.hypot(.5*w*np.cos(yaw),a*np.sin(yaw))
            kink=np.maximum(0.,np.diff(h,axis=1)+.0019)
            relief=d['nose_z']-d['chin_z']
            return np.r_[prior,kink.ravel()/.00115,max(0.,.29-relief)/.015]
        extra=[]
        for side in [1,-1]:
            i,o,a,b=self.corners(side)
            k=(.5-i)/(o-i)
            extra.extend([max(0.,(1-k)*a+k*b+.013-d['up_y'])/.002,max(0.,o-.905)/.003])
            if side>0:
                continue
            # No symmetry shortcut for the contralateral eye here.
            c,_=self.globe(side)
            edge=self.aperture(np.linspace(0.,1.,25),side)
            stop=self.aperture(np.linspace(0.,1.,25),side,1.)
            cloud=np.vstack([edge+f*(stop-edge) for f in np.linspace(0.,1.,5)])
            gap=np.linalg.norm(cloud-c,axis=2)-d['radius']
            extra.extend((np.maximum(0.,self.style['clearance']-gap)/.0015).ravel())
        return np.r_[prior,extra]


def feed(view):
    """Measurement noise plus irreducible uncertainty of an artistic proxy."""
    v=copy.deepcopy(view)
    v['role']='fit'
    for k in list(v['marks']):
        xy,s,kind=v['marks'][k]
        if k in v['register']:
            continue
        # C1 depicts a squint. Retain these clicks in scoring, not in the
        # estimate of the OPEN shape.
        if v['id']=='C1' and k.split('.')[0] in ('in','out','up','low'):
            del v['marks'][k]
            continue
        floor=.022 if kind=='visible' else .032
        v['marks'][k][1]=np.hypot(s,floor)
    for arc in v['traces'].values():
        arc['sigma']=np.hypot(arc['sigma'],.021)
        arc['effective']=9 if v['id']=='C2' else 5
    return v


def focus(v):
    """An artistic editing budget, NOT a claim of 1.25% point accuracy.

    Select one turnaround drawing for the long open-lid pose. Keep weaker
    constraints from other production stills. Scoring always uses the
    original data including failed views and original uncertainty radii.
    """
    key=v['id']=='hold-turn'
    for k,q in v['marks'].items():
        if k not in v['register']:
            q[1]=.05/4 if key else 2.7*q[1]
    for line in v['traces'].values():
        line['sigma']=.05/2.5 if key else 3.7*line['sigma']


def fit(edition,base,obs,pool):
    style=copy.deepcopy(obs['style'])
    reg=draft_camera(base,style,edition)
    views=[]; registration={}
    for k in EDITS[edition]+DEVELOP[edition]:
        v,a=fixed(pool[k],reg)
        registration[k]=a
        v['role']='fit' if k in EDITS[edition] else 'test'
        if k=='C1':
            v['closure']=.5
        if k=='turn':
            a['sparse_pose']=a['pose']
            a['enrolled_candidates']=condition_turn(v,base,style)
            a['pose']=v['pose']
            a['known_look_deg']=v['look_deg']
        views.append(v)
    data=[feed(v) for v in views if v['role']=='fit']
    prior=priors(base,obs)
    prior.update(lip_move=[0.,.046,-.070,.065],tip_move=[0.,.07,-.104,.128])
    asymmetric=edition=='R'
    if asymmetric:
        # One immutable shot-specific edition, not a camera-dependent scale.
        # The temporal return and fan are tested shape/mesh choices, not
        # values recovered from a single 2D highlight.
        style.update(brow_plane=dict(fullness=.54,band=[-.38,-.04,.22,.58]),orbital_fan=.70)
        prior.update(in_y=[base['in_y'],.05,.08,.212],out_y=[base['out_y'],.08,.035,.211],
            out_z=[base['out_z'],.143,-.28,-.044],arch_z=[base['arch_z'],.084,-.085,.216],
            out_x=[base['out_x'],.043,.719,.86],in_dx=[0.,.009,-.016,.016],
            out_dx=[0.,.024,-.045,.045],in_lift=[0.,.007,-.014,.014],
            out_lift=[0.,.008,-.012,.012],outer_return=[.57,.1,.45,1.20])
        for v in data:
            focus(v)
    else:
        style['orbital_fan']=.70
    if edition=='D':
        prior['cant_deg']=[base['cant_deg'],6.,14.,38.]
        prior['radius']=[base['radius'],.022,.313,.384]
        # Longitudinal painting conventions are a fitted signal, not
        # a license to enlarge globes until the front looks good.
        class ChordPlate(Plate):
            def regularize(self):
                result=[super().regularize()]
                for v in data:
                    result.append(edge_controls(self,v,camera(v['pose']),v['iris']))
                return np.concatenate(result)
        make=lambda param:ChordPlate(param,style)
    else:
        make=lambda param:Plate(param,style)
    solver=Inverse(data,prior,make)
    runs={}
    def record(label,step=None):
        model=make(solver.params)
        runs[label]=dict(params=model.p.copy(),
            scores={v['id']:report_view(v,model,v['pose']) for v in views},
            solve=None if step is None else vars(step))
    record('baseline')
    jaw='chin_drop mouth_drop tip_move lip_move malar cheek jaw low_jaw round tip_width'.split()
    socket='in_x out_x in_y up_y out_y low_y in_z out_z arch_z lower_skew'.split()
    if edition=='D':
        socket+=['cant_deg','radius','iris']
    options=dict(budget=220,loss='linear') if asymmetric else dict(budget=270)
    record('jaw',solver.step('jaw',jaw+['split_shift'],**options))
    drift=['in_dx','out_dx','in_lift','out_lift'] if asymmetric else []
    record('joint',solver.step('joint',jaw+socket+['split_shift']+drift,**options))
    solution=dict(schema='portrait-solution/1',training=list(EDITS[edition]),stages=runs)
    meta=dict(edition=edition,conditioning=reg,cameras=registration,style=style,
              parameters=prior,training=list(EDITS[edition]),development=list(DEVELOP[edition]),
              reserved=list(BLIND[edition]))
    return solution,meta,views


def build(seed,edition,output):
    obs,pool=collection(edition)
    if (seed.get('schema')!='portrait-solution/1' or
            seed.get('training')!=[v['id'] for v in obs['views'] if v['role']=='fit']):
        raise ValueError('Use the original seven-window portrait calibration as the prior')
    base=seed['stages']['joint']['params']
    solution,meta,views=fit(edition,base,obs,pool)
    # Keep the actual seed, rather than attributing the new aperture and
    # surface priors to the previous mesh.
    initial=Portrait(base,obs['style'])
    solution['stages']['baseline']=dict(params=base,solve=None,scores={
        v['id']:report_view(v,initial,v['pose']) for v in views})
    figure=read(HERE/'uniform.json')
    body=figure_fit(figure)
    plan=design(solution,dict(obs,style=meta['style']),figure)
    prepare_pen(plan,'quill')
    output.mkdir(parents=True,exist_ok=False)
    final=solution['stages']['joint']
    for key,obj in {'plan':plan,'body-fit':body,'fit':dict(id='Kite',edition=edition,views=final['scores']),
                    'seat-config':eye_seat_spec(plan),'solution':solution,'recipe':meta,
                    'observations':dict(schema='edition-marks/1',views=views)}.items():
        issue(output/(key+'.json'),obj)
    draw(output)
    draw_figure(figure,output/'uniform')
    for k,r in final['scores'].items():
        print(f"{k}: free-landmark RMS {r['mark_rms']:.4f} D | arc P95 {r['skin_p95']:.4f} D")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('edition',choices=list(EDITS))
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    build(read(args.solution),args.edition,args.out)


if __name__=='__main__':
    main()
