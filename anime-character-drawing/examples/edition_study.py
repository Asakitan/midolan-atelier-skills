"""Post-test diagnosis: what if the longer-jaw drawings are their own edition?

Do not install this proposal on the original character. Two new mouth and
chin readings now become calibration data. No change to the first solution,
its camera errors, or its exported geometry. Not an independent retest.
"""
import argparse
import copy
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from charfit.evidence import frozen_views, evidence
from charfit.inverse import camera
from charfit.sections import Portrait
from kite_calibrated import read, issue


def rebase(p,x):
    """Three parameters shared by BOTH drawings; continuous sagittal order."""
    h,m,scale=x
    d=dict(p,chin_drop=h,mouth_drop=m)
    for k in ('below_nose_z','mouth_z','lip_chin_z','chin_arc_z','chin_z','chin_back_z'):
        d[k]=p['nose_z']+scale*(p[k]-p['nose_z'])
    d['throat_z']+=.36*(d['chin_z']-p['chin_z'])
    return d


def fit(p,observations):
    prior=np.array([p['chin_drop'],p['mouth_drop'],1.])
    spread=np.array([.15,.08,.36])
    limits=([.75,.483,.30],[1.075,.59,1.22])
    def residual(x):
        d=rebase(p,x)
        terms=list((x-prior)/spread)
        for cam,measured in observations:
            for k,(target,sd,_) in measured.items():
                uv=cam.project([0.,-d[k+'_drop'],d[k+'_z']])
                terms.extend((uv-target)/sd)
        return np.asarray(terms)
    result=least_squares(residual,prior,bounds=limits,loss='soft_l1')
    if not result.success:
        raise ValueError(result.message)
    return result.x,result.active_mask


def test(p,style,cam,view):
    """Score unselected samples only; the ends near the new anchor are removed."""
    v=copy.deepcopy(view)
    v['register']+=['chin','mouth']
    corner=v['marks']['chin'][0]
    for a in v['traces'].values():
        q=np.asarray(a['xy'])
        ok=np.flatnonzero(np.linalg.norm(q-corner,axis=1)>.09)
        if len(ok)<2 or np.any(np.diff(ok)>1):
            raise ValueError('Expected one unbroken arc beyond the anchor region')
        a['xy']=q[ok].tolist()
    model=Portrait(p,style)
    pt,tr=model.draw(v,cam)
    row=evidence(v,pt,tr,band=.020)
    return dict(rms_remaining_px=row['rms_px'],n_remaining=row['n_free'],p95_px=row['p95_px'],
                iou=row['mean_arc_iou'],lower=pt['chin'].tolist(),
                curve=next(iter(tr.values())).tolist(),
                arcs=[t['xy'] for t in v['traces'].values()])


def plate(report,out):
    board=Image.new('RGB',(1424,880),'#f7f4ee')
    g=ImageDraw.Draw(board)
    def label(x,y,s,size=22,c='#233044'):
        g.text((x,y),s,font=ImageFont.load_default(size=size),fill=c)
    label(42,25,'LONG JAW   /   WHY GROUP DRAWINGS?',34)
    label(45,81,'Post-test adaptation of a 3D surface. Not a new blind result, nor a change to the delivered character.',21)
    colors={'before':'#9c4c5c','conditional':'#2b6397'}
    for i,(k,r) in enumerate(report['comparisons'].items()):
        base=42+i*702
        def pix(p):
            return [tuple(q) for q in np.rint([base+324.,202.]+306.*np.asarray(p)).astype(int)]
        label(base,147,k,25)
        for name,color in colors.items():
            row=r[name]
            curve=np.array(row['curve'])
            curve=curve[curve[:,1]>=.05]
            g.line(pix(curve),fill=color,width=4)
            label(base,620+40*list(colors).index(name),
                f"{name.upper():14}   P95  {row['p95_px']:.2f} px    /    IoU {row['iou']:.3f}",22,color)
        for a in r['before']['arcs']:
            for x,y in pix(a):
                g.ellipse((x-3,y-3,x+3,y+3),fill='#007a71')
        for x,y in pix(r['new_controls']):
            g.rectangle((x-5,y-5,x+5,y+5),outline='#a7731c',width=3)
    label(42,747,'Green: unselected arc samples     /     Ochre: mouth and chin now used as controls',21,'#007a71')
    label(42,796,'The depth contraction reaches its design bound. Request a matching profile before transferring this shape.',22)
    board.save(out/'edition.png')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    spec=read(HERE/'atelier_measurements.json')
    extra=read(HERE/'external_checks.json')
    ext,locked=frozen_views(spec,read(args.solution),extra)
    stage=locked['stages']['joint']
    p=stage['params']
    pair={v['id']:v for v in ext['views'] if v['id'] in ('I09','I12')}
    cams={k:camera(stage['scores'][k]['pose']) for k in pair}
    # Only the two inputs named below and the frozen cameras reach the solver.
    x,bounds=fit(p,[(cams[k],{t:v['marks'][t] for t in ('chin','mouth')}) for k,v in pair.items()])
    d=rebase(p,x)
    report=dict(schema='edition-diagnostic/1',role='Post-test, conditional, analytic only',
                coefficients=['chin_drop_D','mouth_drop_D','lower_depth_ratio'],values=x,
                active_bounds=bounds,excluded_radius_in_image_rulers=.09,comparisons={})
    for k,v in pair.items():
        def compare(controls):
            return test(controls,spec['style'],cams[k],v)
        report['comparisons'][k]=dict(before=compare(p),conditional=compare(d),
                new_controls=[v['marks'][n][0] for n in ('chin','mouth')])
    report['caution']='Changed lower face is not released or physically validated. Need new profile, throat and neckline.'
    args.out.mkdir(parents=True,exist_ok=False)
    issue(args.out/'edition.json',report)
    plate(report,args.out)
    print('Conditional [chin drop, mouth drop, relative depth]:',x,'bounds:',bounds)


if __name__=='__main__':
    main()
