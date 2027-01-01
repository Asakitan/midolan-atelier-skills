"""Aster art direction: keep the established eyes, reduce only the lower face.

Use either the fitted Aster or its fixed oblique revision as the baseline.
Compare to the ACTUAL parent, not to an earlier draft with a different gaze.
"""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from reproject import read,save,Study,neutral
from cage import head
from charfit.camera import rotation


def plan(prior,d0,pen):
    if 'cheek_revision' in prior['design']:
        raise ValueError('Use the unmodified parent, never apply the correction twice')
    control={}
    base,_,_,_,keys=head(prior,layout=control)
    rings=control['rings']
    y=rings[:,0,1]
    w=rings[:,36,0]
    h=-y[0]
    ratio=2*pen/np.interp(-.56*h,y,w)
    # Measured cage has 144 sectors and the outer orbital boundary at 26.
    core=np.sin(26*np.pi/72)+1.e-7
    result=deepcopy(prior)
    result['design']['cheek_revision']=dict(axis_x=0.,eye_y=0.,chin_y=-h,
                band=[.055,.40,.672,.99],core=.31*d0,ratio=ratio,shield=[core,29./h,.77])
    geometry={}
    cand=head(result,layout=geometry)[0]
    delta=cand-base
    if np.any(delta[:,1:]!=0.) or any(np.any(delta[ids]) for ids,_,_ in keys.values()):
        raise ValueError('Changed orbital skin, iris control, Y or Z')
    cut=geometry['rings']
    rows=[]
    for theta in (0,15,30,45,60,90):
        v=rotation(theta)[0]
        u=np.ptp(rings@v,axis=1)
        t=np.ptp(cut@v,axis=1)
        rows.append(dict(yaw=theta,peak_width_change_U=max(abs(t-u)),max_fraction=max(1.-t/u)))
    def turning(x):
        a=np.degrees(np.arctan2(np.diff(x),np.diff(y)))
        return max(np.diff(a)[(y[1:-1]<0)&(y[1:-1]>-.90*h)])
    dirs=[turning(r[:,36,0]) for r in (rings,cut)]
    if dirs[1]>max(0.,dirs[0])+1.e-6:
        raise ValueError('Lateral taper introduced a local reversal')
    report=dict(neutral_D=d0,source_half_width=w,Y=y,edited_half_width=cut[:,36,0],
                peak_shift_U=np.max(abs(delta)),angles=rows,
                fixed_socket_vertices=sum(len(v[0]) for v in keys.values()),
                max_positive_turn_deg=dirs,swatch_U=pen)
    return result,report,rings,cut


def paper(out,rings,cut,report):
    sheet=Image.new('RGB',(1580,790),'#F8F6F2')
    p=ImageDraw.Draw(sheet)
    def text(x,y,label,size,color='#29243B'):
        p.text((x,y),label,font=ImageFont.load_default(size),fill=color)
    text(45,31,'KITE    /    ASTER       +       Local cheek direction',35)
    text(45,95,'Uncut ring supports. Same spacing D and unchanged Y, Z. Colour difference at true scale, not magnified.',21)
    p.line([(45,141),(1530,141)],'#393047',2)
    for i,theta in enumerate((0,-45,90)):
        v=rotation(theta)[0]
        x0=282+i*508
        p.line([(x0,213),(x0,551)],'#CDC6C9')
        text(x0-218,168,'%+03d degrees'%theta,21)
        for r,color,width in ((rings,'#C75843',6),(cut,'#156B71',3)):
            y=r[:,0,1]
            m=y<=18
            xp=r@v
            for sign in (-1,1):
                x=np.max(xp*sign,axis=1)*sign
                p.line(list(zip(x0+2.68*x[m],296-2.68*y[m])),color,width,joint='curve')
        text(x0-212,534,'peak span delta     %.3f U'%report['angles'][[0,3,5][i]]['peak_width_change_U'],21)
    p.line([(45,608),(1530,608)],'#B4ACB2',2)
    text(45,634,'PARENT      /      original outline',23,'#C75843')
    text(554,634,'REVISION    /    below the corners',23,'#156B71')
    text(1063,634,'%d tissue vertices protected'%report['fixed_socket_vertices'],23)
    text(45,706,'Only the lateral X support changes. The orbital boundary, lip, nose, and tip of chin stay on the approved chart.',22)
    sheet.save(out/'draft.png')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    p=read(args.plan)
    study=Study(p,args.glb)
    _,D=neutral(study)
    updated,report,rings,cut=plan(p,D,.70)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'plan.json',updated)
    save(args.out/'paper.json',report)
    paper(args.out,rings,cut,report)
    print(report['angles'][0],report['fixed_socket_vertices'],report['max_positive_turn_deg'])
