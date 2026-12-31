"""Isolate two contour rails on the already registered Aster neutral cage.

The only observations used to design the auxiliary cheek are the two enrolled
obliques. A profile and a frontal width do not determine an unseen 3/4 arc.
The width objective is an art-direction prior, not a new reference reading.
"""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, LinearConstraint, least_squares

from reproject import read, save, Study, neutral, expression_parts, indexed_frame, camera
from cage import head
from charfit.inverse import outline_error
from charfit.evidence import support_arc
from charfit.ridges import influence
from charfit.axis_outline import Outline, Sections

HEIGHTS=[.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.735,.80,.85]
ANGLES=[0,30,45,60,90]


def specification(x):
    return dict(pin=6.6,rail_fraction=float(3.*np.sin(np.deg2rad(50.))-2.),
                jaw=dict(band=[.005,.93],coefficients=x[:7].tolist()),
                cheek=dict(band=[.508,.982],coefficients=x[7:].tolist()))


def arguments(conf):
    return dict(pin=conf['pin'],rail_fraction=conf['rail_fraction'],
             **{k:(conf[k]['band'],len(conf[k]['coefficients'])) for k in ('jaw','cheek')})

def components(plan,conf):
    data={}
    X=head(plan,layout=data)[0]
    idx,p=data['ids'],data['rings']
    move=influence(p,p[:,0,1]/p[0,0,1],**arguments(conf))
    active=idx>=0
    if np.any(move[~active]!=0):
        raise ValueError('A rail crosses a removed orbital cell')
    field=np.zeros((len(X),move.shape[-1]))
    field[idx[active]]=move[active]
    return field,p,move


class Lens:
    def __init__(self,study,v,field,ceiling):
        self.v=v
        O,D=neutral(study)
        cam=camera(v['pose'])
        if cam.distance:
            raise ValueError('Use a fixed orthographic camera')
        _,parts=expression_parts(study,indexed_frame(v,study.plan['design']))
        V=parts[study.face_id][0][study.ordered]
        direction=cam.project([1.,0.,0.])-cam.principal
        self.edge=Outline(cam.project((V-O)/D),study.bind[study.tri],direction,field/D,ceiling)
        self.inside=cam.project([0.,.25,-.71])
        self.arcs=[line for line in v['traces'].values() if line['kind']=='skin']
    def sample(self,x):
        edges=self.edge(x)
        return [support_arc(edges,arc['xy'],self.inside,step=.002,pad=.18) for arc in self.arcs]
    def errors(self,x):
        curves=self.sample(x)
        return [outline_error(line,q) for line,q in zip(self.arcs,curves)]

def fairness(p,basis,band,first,last):
    y=p[:,0,1]
    q=y/y[0];valid=(q>=band[0])&(q<=band[1])
    x=p[valid,first:last,0]
    h=np.diff(y[valid])[:,None]
    slopes=np.diff(x,axis=0)/h
    r=np.diff(slopes,axis=0)
    m=np.diff(np.diff(basis[valid,first:last,:],axis=0)/h[:,:,None],axis=0)
    return m.reshape(-1,m.shape[-1]),r.ravel()


def solve_fair(sheet,p,basis,nj,maxj=.205,bend=.005,keep=72):
    # Limit growth of the adjacent ring slopes on each posterior meridian.
    # Early unconstrained trials scored well in width but had a hollow jaw.
    m,d=fairness(p,basis[:,:,:nj],[-.04,.951],36,keep)
    active=np.any(abs(m)>1.e-7,axis=1)
    restriction=LinearConstraint(m[active],lb=-np.inf,ub=np.maximum(-d[active],0.)+bend)
    def axial(x):
        span=sheet(np.r_[x,np.zeros(3)])
        want=np.minimum(sheet.base[:,1:-1],sheet.base[:,:1])
        deviation=span[:,1:-1]-want
        safe=deviation*np.where(sheet.base[:,1:-1]>sheet.base[:,:1],1.,2.5)/.032
        y=np.r_[0.,x,0.]
        return np.sum(np.square(safe))*.005+np.sum((np.diff(y)/.090)**2)*.005+np.sum((x/.19)**2)*.005
    a=minimize(axial,np.zeros(nj),constraints=restriction,method='SLSQP',bounds=[(0.,maxj)]*nj,
             options=dict(maxiter=500,ftol=1.e-10))
    if not a.success:raise ValueError('Check taper constraints: '+a.message)
    return a.x


def select_cheek(jaw,oblique,reg):
    def cheek(x):
        # Use existing measured contours, not the inferred transverse span.
        z=np.r_[jaw,x]
        e=[row for f in oblique for row in f.errors(z)]
        terms=[np.sqrt(12./len(r))*r/.019 for r in e]
        fair=np.diff(np.r_[0.,x,0.])
        return np.concatenate(terms+[reg*x/.14,reg*fair/.11,reg*np.diff(x,2)/.11])
    result=least_squares(cheek,np.zeros(3),bounds=(-.055,.14),ftol=1.e-7)
    if not result.success:raise ValueError('Check cheek fit: '+result.message)
    return result.x

def reversal(p):
    q=p[:,0,1]/p[0,0,1]
    ix=(q[:-1]>=.03)&(q[:-1]<=.96)
    y=np.diff(p[:,0,1])
    slope=np.degrees(np.arctan2(np.diff(p[:,:72,0],axis=0),y[:,None]))[ix][::-1]
    falls=(np.maximum.accumulate(slope,axis=0)-slope).max(0)
    return dict(max_deg=float(falls.max()),column=int(falls.argmax()),
                F_deg=float(falls[36]),J_deg=float(falls[58]),C_deg=float(falls[20]))


def windows():
    def view(name,yaw,tilt=0):
        return dict(name=name,clip=0,t=1./24,yaw=yaw,pitch=tilt,roll=0,
                    anchor=[0.,.001,0.],span=.334,size=[1060,1060])
    yield view('front',0)
    for a in (30,45,60,90):
        for sign in (-1,1):
            yield view('y%+d'%(sign*a),sign*a)
    for sign in (-1,1):
        yield view('p%+d'%(24*sign),0,24*sign)
        yield view('mixed%+d'%(45*sign),45*sign,16*sign)


def design(plan,baseline,enrolled,out):
    if 'ridge_field' in plan['design'] or not plan['design'].get('diagonals'):
        raise ValueError('Use the original Aster study')
    study=Study(plan,baseline)
    controls=read(enrolled)['views']
    if {v['id'] for v in controls if v['role']=='enrolled'}!={
            'portrait','turnaround','side','turn','hold-turn','hold-shut'}:
        raise ValueError('Use only the frozen six-camera calibration, not a release plate')
    O,D=neutral(study)
    field,p,basis=components(plan,specification(np.zeros(10)))
    faces=study.bind[study.tri[~study.wall]]
    cage=(study.xyz[study.ordered]-O)/D
    heights=-np.asarray(HEIGHTS)*plan['design']['calibration']['keys']['chin_drop']
    sheet=Sections(cage,faces,field/D,heights,ANGLES)
    lenses=[Lens(study,v,field,np.full(10,.225)) for v in controls
            if v['id'] in ('turn','hold-turn')]
    jaw=solve_fair(sheet,p,basis,7)
    cheek=select_cheek(jaw,lenses,1.35)
    y=np.r_[jaw,np.zeros(3)]
    x=np.r_[jaw,cheek]
    stages=dict(A=np.zeros_like(x),J=y,B=x)
    info=dict(schema='rail-drawing/1',ruler_U=D,heights=HEIGHTS,yaw=ANGLES,stages={})
    for name,z in stages.items():
        data=deepcopy(plan)
        data['design']['ridge_field']=specification(z)
        moved=head(data)[0]-study.base
        if (not np.allclose(moved[:,0],field@z,rtol=0.,atol=1.e-10)
                or np.any(moved[:,1:]!=0.)):
            raise ValueError('Unexpected deformation outside the affine rail space')
        shape=p.copy()
        shape[:,:,0]+=basis@z
        values={}
        for f in lenses:
            e=np.hstack(f.errors(z))
            values[f.v['id']]=dict(rms_D=float(np.sqrt(np.mean(e*e))),
                                    p95_D=float(np.percentile(abs(e),95)))
        stats=dict(shift_U=float(np.max(abs(moved))),slope=reversal(shape),
                   widths_D=sheet(z),errors=values,field=specification(z))
        info['stages'][name]=stats
        if name!='A':
            save(out/(name+'.json'),data)
        print(name,'max shift U',stats['shift_U'],'turnback',stats['slope'],'arcs',values)
    bad=p.copy()
    raw=influence(p,p[:,0,1]/p[0,0,1],pin=6.6,
                  rail_fraction=specification(x)['rail_fraction'],
                  jaw=([.035,.795],4),cheek=([.508,.982],3))
    bad[:,:,0]+=raw@np.r_[[.157]*4,[0.]*3]
    info['rejected_trial']=dict(shift_U=float(abs(bad-p).max()),slope=reversal(bad))
    save(out/'rail-data.json',info)
    save(out/'views.json',list(windows()))
    from ridge_drawing import draw
    draw(out,study,field,p,basis,stages,bad)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('baseline',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    design(read(args.study/'plan.json'),args.baseline/'Kite.glb',
           args.baseline/'design/observed.json',args.out)


if __name__=='__main__':
    main()
