"""Post-failure pose study. Keep the bundle fixed, reserve pigment and lid profiles.

This is a registration study *after* release scores are known, not a fresh
image-level test. No external art or fitted per-camera geometry is required.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from charfit.posing import register_with_gaze,ink_support
from charfit.camera import rotation
from charfit.eyes import iris_frame
from charfit.sections import Portrait
from charfit.inverse import report_view
from camera_curves import draw_curves
from kite_calibrated import read,issue
from series_fit import chord


def pigment(model,shot,cam):
    """Optional use of original HORIZONTAL readings only, never the new columns."""
    terms=[]
    r=model.p['iris']
    depth=np.sqrt(model.p['radius']**2-r**2)
    action=iris_frame(rotation(*shot['look_deg'])[:,2])
    for k,s in (('R',-1.),('L',1.)):
        rows=shot['iris'].get(k,[])
        if not rows:
            continue
        centre,axis=model.globe(s)
        n=action@axis
        p=cam.project(centre+depth*n)
        a=np.diag([1.,-1.])@cam.R[:2]@iris_frame(n)[:,:2]*(r*cam.scale)
        up,low=cam.project(model.aperture(np.linspace(0.,1.,97),side=s))
        ring=np.vstack([up,low[-2::-1]])
        e=ink_support(np.asarray(rows).reshape(-1,2),p,a,ring)
        terms.extend(e*np.sqrt(4./len(rows))/.026)
    return np.asarray(terms)


def fit(view,rule,model,*,use_ink):
    # Do not send center-column eyelid heights, new pigment columns or
    # whole arcs into the optimizer. These are not independent pictures.
    pair=chord(view)
    dot,sd,_=view['marks']['nose']
    prior=pair.register(dot,rule['drop'],rule['depth'],deviation=np.hypot(sd,rule['proxy_sigma']),
                        tilt_prior=rule['tilt_prior'],scale_prior=rule['scale_prior'])
    allowed={'pupil.R','pupil.L','nose','chin','mouth','in.R','in.L','out.R','out.L'}
    packet=dict(pose=prior['pose'],marks={},traces={})
    for k,(p,sd,kind) in view['marks'].items():
        if k in allowed:
            # Relative registration costs, not measured precision.
            d={'disc_centre_proxy':.023,'tint_proxy':.050}.get(kind,.031)
            packet['marks'][k]=[p,d,kind]
    indices={}
    for k,row in view['traces'].items():
        xy=np.asarray(row['xy'])
        ds=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        ids=[int(np.argmin(abs(ds-t*ds[-1]))) for t in (.20,.58)]
        if ids[0]==ids[1] or row['kind']!='skin':
            raise ValueError('Use distinct controls on visible cheek segments')
        indices[k]=ids
        packet['traces'][k]=dict(xy=xy[ids].tolist(),kind='skin',effective=2.,sigma=.025)
    if use_ink:
        packet['iris']=view['iris']
    aligned=register_with_gaze(model,packet,camera_radii=[.17,.16,.21,28.,28.,9.],
                               gaze_radii=[15.,9.],stiffness=.8,support=pigment if use_ink else None)
    aligned.update(seed=prior['pose'],indices=indices)
    return aligned


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('--ink',action='store_true',help='Separate diagnostic with horizontal eye chords')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    cfg=read(args.study/'recipe.json')
    shape=read(args.study/'solution.json')['stages']['joint']['params']
    model=Portrait(shape,cfg['style'])
    observations=read(HERE/'series_release.json')['views']
    if (cfg['edition']!='B' or [v['id'] for v in observations]!=cfg['reserved']
            or set(cfg['training'])&set(cfg['reserved'])):
        cli.error('Expected a fixed B head and its separate post-study drawings')
    cameras={}
    for i,v in enumerate(observations):
        k=v['id']
        data=fit(v,cfg['conditioning'],model,use_ink=args.ink)
        cameras[k]=data
        v.update(look_deg=data['look_deg'],pose=data['pose'],role='aligned',glb_frame=107+10*i)
        data['check']=report_view(v,model,v['pose'])
        print(k,'rank',data['rank'],'limits',data['on_limit'],'gaze',np.round(v['look_deg'],2))
    args.out.mkdir(exist_ok=False,parents=True)
    issue(args.out/'cards.json',dict(schema='aim-study/1',shape=shape,views=observations,cameras=cameras,
        uses_horizontal=args.ink,
        scope=('Retired images. Horizontal ink pairs used; separate vertical cuts for regression only.' if args.ink else
               'Retired images. Upper/lower pigment profile and ink pairs did not set these cameras.')))
    draw_curves(args.out,shape,cfg['style'],observations)


if __name__=='__main__':
    main()
