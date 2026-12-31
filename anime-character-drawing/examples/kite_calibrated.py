"""Kite from measured artwork. The earlier synthetic marks are NOT read as evidence."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from charfit.marks import _serial, unpack
from charfit.eyes import RecessedEye
from charfit.sections import Portrait
from charfit.proportions import proportions, register_heights, estimate_rail
from kite_board import draw
from kite_figure import draw as figure_drawing


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def issue(path, data):
    with path.open('x',encoding='utf8',newline='\n') as fp:
        json.dump(_serial(data),fp,ensure_ascii=False,allow_nan=False,indent=2)
        fp.write('\n')


def figure_fit(figure):
    ev=figure['evidence']
    view=figure['frame']
    metrics=proportions(figure['joint'],ev['joint_boxes'],ev['lengths'],
        floor=view['floor'],crown=view['hair_top'],chin=view['chin'],
        inset=view['cranial_inset_prior'],ruler=view['ruler'])
    metrics['registered_poses']={}
    for k,v in ev['poses'].items():
        heights=v['heights'].copy()
        if k=='I04':
            # A far corner, not the centre V used on the standing sheet.
            heights.pop('belt_lower')
        report=register_heights(ev['sheet_heights'],heights,['crown','floor'])
        report['width_delta_px']=ev['spans']['front_hem'][0]*report['scale']-v['hem_span']
        metrics['registered_poses'][k]=report
    # The paper seam is a lower bound on the clothed torso, not its full span.
    torso=np.asarray(figure['torso'],float)
    skirt=np.asarray(figure['skirt'],float)
    leg=np.asarray(figure['leg'],float)
    evidence={}
    def fit(a,col,rows,sigma,turn,key):
        a[:,col],evidence[key]=estimate_rail(a[:,0],a[:,col],rows,uncertainty=sigma,bend=turn)
    fit(torso,2,[(v,z,z,{226:2.15,240:1.8}.get(v,1.25))
                  for v,z in ev['blouse']],.66,.35,'panel_front')
    fit(torso,1,[(v,w*.5,None,1.25) for v,w in ev['exposure']['inner_sleeves']
                 if torso[0,0]<=v<=torso[-1,0]],.62,.4,'panel_window')
    fit(skirt,1,[(v,a*.5,a*.5,1.35 if v<520 else 1.) for v,a,*_ in ev['garment'] if a and 500<=v<=575],
        .84,.11,'outer_skirt')
    for col,idx,factor,name in ((1,1,1.,'leg_axis'),(3,2,.5,'shank_half_width'),
                                (4,3,1.,'shank_anterior'),(5,4,1.,'shank_posterior')):
        fit(leg,col,[(row[0],factor*row[idx],factor*row[idx],.88)
                     for row in ev['shank'] if row[0]<815 and row[0]%5!=0],
            .42,.34,name)
    leg[3:,2]=.5*(leg[3:,4]+leg[3:,5])
    figure.update(leg=leg.tolist(),skirt=skirt.tolist(),torso=torso.tolist())
    metrics['fit']=evidence
    metrics['observed_spans_D']={k:dict(observation=v/view['ruler'],
                error_allowance=e/view['ruler'],source=t) for k,(v,e,t) in ev['spans'].items()}
    metrics['unavailable']=ev['unavailable']
    return metrics


def eye_depth_targets(obs,sections,D):
    # One artist's profile at the eye line. The front end of the projected
    # disc is only a proxy for the leading pole, NOT a cornea observation.
    side=next(v for v in obs['views'] if v['id']=='side')
    root,sr,_=side['marks']['root']
    inner,si,_=side['marks']['disk_inner.L']
    distance=abs(root[0]-inner[0])
    spread=2.*np.hypot(sr,si)
    style=obs['style']
    rise,sigma=style['rise_over_width']
    width=np.max(sections[:,3])/D
    # Use normalized shape intervals, not the output's observed clearance.
    return dict(profile_gap_ratio=[(distance-spread)/width,(distance+spread)/width],
                front_excess_ratio=[-style['max_setback']/width,-style['setback']/width],
                cap_rise_ratio=[rise-3.*sigma,rise+3.*sigma])


def eye_seat_spec(plan):
    limits=plan['design']['calibration']['eye_ranges']
    return dict(schema='eye-seat/1',meters_per_unit=plan['meters_per_unit'],
                frame=dict(axes_world=np.eye(3),origin_m=[0.,0.,0.]),
                reference=[dict(node='Face',primitives=[0,1])],tissue=[dict(node='Face')],
                max_radial_error_ratio=.00003,
                eyes={tag:dict(globe=[dict(node='Globe.'+tag)],shell=[dict(node='Cornea.'+tag)],
                       iris_radius_u=row['iris'],paint_axis=row['globe']['mount'],
                       bracket_ratio=[.12,.12],ranges=limits) for tag,row in plan['eyes'].items()})


def design(solution,obs,figure):
    if solution.get('schema')!='portrait-solution/1':
        raise ValueError('Run fit_portrait first')
    p=solution['stages']['joint']['params']
    model=Portrait(p,obs['style'])
    # Scale registration is a choice of working units, not a human norm.
    D=70.5
    S=D/figure['frame']['ruler']
    Z=S*figure['frame']['profile_eye_z']
    anchor=[0.,0.,Z]
    template=read(HERE/'kite.json')['design']
    base={k:template[k] for k in ('palette','guides','neck_sections','shoulder_sections',
                                  'cornea_u','target_head_u')}
    base['palette'].update(midnight='292D48',deep='191A2D',crease='151623',sock='F5F2FA',
               sock_fold='DCD9EB',boot='222031',leather='353348',gold_edge='E19C46',blush='E9C8CB')
    base['figure']=figure
    # The middle five stations form the skin window. Preserve its ring count.
    E=model.h*D
    y=np.r_[-E*np.array([1.,.993,.975,.949,.90,.86,.806,.735,.657,.578]),
             -29.,-D*p['nose_drop'],0.,16.,32.,.40*p['skull_rise']*D,
             p['skull_rise']*D*np.array([.54,.68,.77,.9,.949,.988,1.])]
    if not np.all(np.diff(y)>0):
        raise ValueError('The landmark order changed. Re-cut the eye windows for this design.')
    section=model.section(np.clip(-y/E,model.top,1.))*D
    section[:,1:3]+=np.asarray(anchor)[[0,2]]
    section[:,0]=y
    base['head_sections']=section.tolist()
    # Preserve a local central relief through the actual profile samples.
    h=np.linspace(y[0],y[-1],321)
    q=np.clip(-h/E,model.top,1.)
    transfer=p['skull_rise']*D/99.
    for row in base['guides']:
        t=np.array(row['stations'],float)
        x,y1,z=t[:,:3].T
        high=np.clip(y1/63.,0.,1.)
        forward=np.clip(z/67.,0.,1.)
        # Keep the shorter asymmetric bob. Give the longer cranium height
        # at its roots, not additional length under the jaw.
        y1[:]=np.where(y1>0.,y1*transfer,y1)
        z[:]+=forward*(3.+6.5*high)
        x[:]*=1.-.043*np.clip((abs(x)-34.)/36.,0.,1.)
        # Refit the head-specific root and free-tip clearances. These are
        # designed lock rails, not measurements of the other character.
        key=row['id']
        if key=='Nape':
            z[:2]-=[17.,7.]
        if key.startswith('Temple.'):
            x[2:5]+=np.sign(x[2:5])*[3.5,4.3,1.4]
            z[2:5]+=[3.8,4.1,2.4]
        if key.startswith('Tuck.'):
            x[1:3]+=np.sign(x[1:3])*[3.3,1.15]
        if key=='Plume.R':
            x[3:5]-=[2.7,1.4]
            z[3:5]+=[2.8,2.4]
        if key=='Pennant':
            # The free crest is measured separately from the skull.
            y1[:]-=[1.6,5.2,6.8,6.6,4.8,3.8]
        if key in ('Wave','Lift','Pinion','Sail','Wisp','Curl'):
            drop={'Wave':8.0,'Lift':5.6,'Pinion':3.9,
                  'Sail':2.6,'Wisp':2.1,'Curl':4.2}[key]
            y1[-3:]-=drop*np.array([.31,.74,1.])
            z[-2:]-=[.4,.9]
        row['stations']=t.tolist()
    # The old cap of the short study reached 114 U. Update the paper
    # masses separately from the lock directions they surround.
    base['calibration']=dict(unit_per_D=D,unit_per_grid=S,origin=anchor,keys=p,
        cup_layers=12,recession=5.85,eye_ranges=eye_depth_targets(obs,section,D),
        ridge=np.column_stack((h,model.ridge(q)*D,model.relief_width(q)*D)).tolist(),
        mouth=[0.,-p['mouth_drop']*D,p['half_mouth']*D],nose_y=-p['nose_drop']*D)
    # Compose the visible throat in the same unit. Its depth behind the
    # collar is not observed; keep its posterior reach as a design prior.
    width=p['half_neck']*D*2.
    zf=Z+D*p['neck_front_z']
    neck=[]
    for v,k,dz in [(218,1.39,-6.),(190,1.20,-2.2),(178,1.02,-.8),
                   (173.9,1.,0.),(167.,1.02,1.2),(153.,1.31,3.),(145.,1.36,3.)]:
        reach=.58*width*k
        neck.append([S*(135.-v),0.,zf+dz-reach,width*k,reach,reach*1.04])
    base['calibration']['neck']=neck
    if 'brow_plane' in obs['style']:
        row=obs['style']['brow_plane']
        base['brow_plane']=dict(fullness=row['fullness'],band=(np.asarray(row['band'])*D).tolist())
    if 'orbital_fan' in obs['style']:
        base['orbital_fan']=obs['style']['orbital_fan']
    plan=dict(schema='charfit.plan/1',id='Kite',status='measured_candidate',
              meters_per_unit=.001,eyes={},design=base)
    for tag,side in [('R',-1),('L',1)]:
        c,axis=model.globe(side)
        top,low=model.aperture(np.array([0.,.5,1.]),side=side)*D+anchor
        eye,lid,_=RecessedEye.fit(side,top[0],top[2],top[1],low[1],radius=D*p['radius'],
            center=c*D+anchor,margin=obs['style']['cup_guard']*D,mount=axis,
            closed=(D*np.array(obs['style']['shut'])).tolist(),
            outer_return=p.get('outer_return',0.),**model.arch)
        plan['eyes'][tag]=dict(mode='recess',globe=asdict(eye),lids=lid,
                            iris=D*p['iris'],pupil=.51*D*p['iris'])
    return _serial(plan)


def prepare_pen(plan,pen):
    """Register brow, cast and fringe after changing the height of the eye slit.

    Bounds apply only to the illustrated character. The actual moving mesh,
    brow support points and locks are checked again on the exported model.
    """
    costume=plan['design']
    costume['lash_pen']=pen
    if pen=='compass':
        return
    if pen!='quill':
        raise ValueError('Unknown lash style')
    samples=[]
    for record in plan['eyes'].values():
        eye,style,_,_=unpack(record)
        samples.extend(eye.lids(np.linspace(0.,1.,97),**style))
    y=np.vstack(samples)[:,1]
    hi=float(y.max()+.2)
    lo=float(y.min()-.2)
    fade=3.4
    # Stay clear of the seam between the four-row ink chart and the
    # stationary brow chart, including the pressure radius of the pen.
    costume.update(paint_guard=[hi,fade,lo],brow_lift=max(.86,hi+fade+2.65-17.85))
    lip=costume['calibration']['keys']['up_y']*costume['calibration']['unit_per_D']
    for row in costume['guides']:
        pts=np.asarray(row['stations'],float)
        if row['id'].startswith('Hook.'):
            # The fuller orbital plane needs room in front of both return locks.
            shift=costume.get('brow_plane',{}).get('fullness',0.)/.54
            pts[1:5,0]+=shift*np.sign(pts[1:5,0])*[.38,2.4,1.9,.6]
            pts[1:5,2]+=shift*np.array([1.,4.8,4.9,2.7])
            # A forward cheek chord can catch the last inward-facing tip.
            chord=costume['calibration']['keys'].get('split_shift',0.)
            pts[-3:,2]+=30.*max(0.,chord-.19)*np.array([.12,.57,1.])
        if row['id'] in ('Lift','Wave','Wing','Pinion','Curl'):
            pts[-3:,1]+=np.array([.21,.6,1.])*max(0.,lip-9.5)
        row['stations']=pts.tolist()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--pen',choices=('quill','compass'),default='quill')
    args=cli.parse_args()
    solution=read(args.solution)
    obs=read(HERE/'atelier_measurements.json')
    if solution['training']!=[v['id'] for v in obs['views'] if v['role']=='fit']:
        cli.error('Use the measured pose set for this case')
    f=read(HERE/'uniform.json')
    metrics=figure_fit(f)
    plan=design(solution,obs,f)
    prepare_pen(plan,args.pen)
    args.out.mkdir(parents=True,exist_ok=False)
    issue(args.out/'body-fit.json',metrics)
    issue(args.out/'plan.json',plan)
    issue(args.out/'seat-config.json',eye_seat_spec(plan))
    issue(args.out/'fit.json',dict(id='Kite',status=plan['status'],
                       views=solution['stages']['joint']['scores']))
    draw(args.out)
    figure_drawing(f,args.out/'uniform')


if __name__=='__main__':
    main()
