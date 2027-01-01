"""Aster only: from a judged picture and three calibrated GLBs to reversible local control.

Does not create another character. Censors and candidate/artist choices are
explicit. No fits are made to the original holdouts. The camera is immutable.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path.insert(0,str(HERE))
from reproject import Study,neutral,read,save
from cage import head
from charfit.frontal import frontal,warp
from charbuild.support_shift import support_shift
from charbuild.visibility import section
from charfit.marks import _serial
from front_field import fitted

LEVELS={'A':.76,'B':1.045,'C':1.22}


def fair_outline(y,w,raw,limit,h):
    """Regularize the desired width, not the lips or the drawing's edges.

    Resample at equal spacing before filtering; otherwise the dense chin fan
    and the few brow latitudes have completely different effective radii.
    Minimize error to the coupled profile under the actual orbital constraints.
    """
    from scipy.optimize import LinearConstraint, minimize
    Y=np.linspace(-.916*h,1.18*h,181)
    sampled=PchipInterpolator(y,w-raw)(Y)
    smooth=gaussian_filter1d(sampled,.077*h/(Y[1]-Y[0]))
    k=np.flatnonzero((y>-.79*h)&(y<1.00*h))
    ix=slice(k[0]-1,k[-1]+2)
    level=y[ix]
    v=w[ix]
    goal=np.interp(y[k],Y,smooth)
    # Correct the first/last tangent from the unchanged neighbouring ring.
    d1=np.diff(np.eye(len(v)),axis=0)/np.diff(level)[:,None]
    d2=np.diff(d1,axis=0)
    curvature=np.minimum(.42,.049*(np.diff(level)[:-1]+np.diff(level)[1:])*.5)
    curvature[y[k]<-.52*h]=np.inf
    A=d2[:,1:-1]
    b=d2@np.r_[v[0],np.zeros(len(k)),v[-1]]
    coeff=64.0
    Q=coeff*A.T@A+np.eye(len(k))
    c=goal-coeff*A.T@b
    obj=lambda x:.5*x@Q@x-c@x
    band=np.clip((y[k]+.79*h)/(.10*h),0.,1.)*np.clip((1.*h-y[k])/(.17*h),0.,1.)
    bound=w[k]-np.minimum(limit[k],(h*.22)*band)
    lower=np.clip((y[k]+.8*h)/(.19*h),0.,1.)
    bound=np.maximum(bound,w[k]-np.maximum(0.,raw[k]+.65)*lower**1.4)
    # Permit a subtle temple turn, not the second abrupt widening of a doll.
    solve=minimize(obj,w[k],jac=lambda x:Q@x-c,method='SLSQP',
        bounds=list(zip(bound,w[k])),constraints=LinearConstraint(A,-b-curvature,-b+.012),
        options={'maxiter':380,'ftol':1.e-8})
    if not solve.success:
        raise ValueError('Infeasible cheek curvature: '+solve.message)
    out=np.zeros_like(raw)
    out[k]=w[k]-solve.x
    return out


def rails(data,layout,h,pressure):
    # H is the eye-to-chin length of the actor, held constant.
    row=lambda key:np.array([z['bare_H'] for z in data[key]['rows']])
    q=np.array([z['q'] for z in data['M']['rows']])
    y=layout['rings'][:,0,1]
    w=layout['rings'][:,36,0]
    u=-y/h
    target=(row('M')*.27+row('G')*.58+row('R')*.15)*h*.5
    # Under the free point of the side lock, blend toward the actual
    # exposed lower cheek of M rather than the cranium behind the bob.
    for j in np.flatnonzero((q>=.40)&(q<=.70)):
        t=1.-abs(q[j]-.56)/.21
        target[j]+=max(t,0.)*.69*(data['M']['rows'][j]['connected_H']*h*.5-target[j])
    pick=PchipInterpolator(np.r_[-1.6,-1.,-.68,q,.992,1.002],
              np.r_[np.interp(h*np.array([1.6,1.,.68]),y,w)-[0,.45,2.15],target,3.,0.])
    # Envelope from the Aster blink and temple guards, not a face prior.
    gh=np.array([-1.15,-.44,-.25,-.04,.035,.090,.159,.252,.310,.39,.52,.64,.73,.90])
    xx=np.array([42,56,62.7,63.75,63.7,62.7,59.0,53.7,49.4,44.7,32,22,17,12])
    guard=PchipInterpolator(gh,xx)(np.clip(u,gh[0],gh[-1]))
    guard=np.minimum(w*.93,guard)
    limit=(w-guard)*.795
    dx=np.maximum(0.,w-pick(np.clip(u,-1.58,.992)))
    delta=np.minimum(pressure*dx,limit)
    delta*=np.clip((.80-u)/.16,0,1)*np.clip((u+1.13)/.4,0,1)
    delta=gaussian_filter1d(delta,.87)
    delta=fair_outline(y,w,delta,limit,h)
    return np.c_[y,w,guard,delta]


def fit_field(study,skin,locks,spec):
    x,faces,uv,tag,keys=skin
    tri=study.bind[study.tri]
    D=neutral(study)[1]
    start=warp(x,spec)-x
    dx=start[:,0].copy()
    for name,(idx,levels,deltas) in keys.items():
        near=tri[(~study.wall)&np.isin(tri,idx).any(1)]
        movable=np.zeros(len(x),bool)
        movable[np.unique(near)]=True
        force=np.unique(np.r_[locks,idx[14*2*(study.aperture[name].shape[1]-1):]])
        dx[force]=0.
        movable[force]=False
        movable[abs(x[:,0])<.39*D]=False
        samples=[x]
        for v in deltas:
            new=x.copy()
            new[idx]+=v
            samples.append(new)
        dx=support_shift(dx,near,list(zip(samples,samples[1:])),movable,retain=.105)
    changed=np.flatnonzero(dx!=start[:,0])
    return np.c_[changed,dx[changed]]


def locks(meta,readings,study,h,level):
    # The source is an observation of HAIR framing the face here. It does
    # not justify shrinking an entire bare cranium to its visible outline.
    hood=study.rest[study.ids['Hook.L']]
    q=np.array([r['q'] for r in meta['M']['rows'][:8]])
    widths=[]
    for t in q:
        cut,_=section(hood[0]/study.unit,hood[1],[0.,1.,0.],-t*h)
        widths.append(cut[:,:,0].min())
    target=np.array([.50*a['width_H']+.25*b['width_H']+.25*m['connected_H']
                for a,b,m in zip(readings['f1']['rows'],readings['f2']['rows'],meta['M']['rows'])])[:8]
    # Leave the wider eyelid its original length. Lift from the cheek so the
    # same lock occludes in depth, without a black X decal across the brow.
    correction=np.maximum(0.,np.array(widths)-target*h*.5)
    lateral=correction*np.array([.74,.82,.795,.90,.965,1.,.93,1.42])
    ht=np.r_[-.95,-.68,-.47,q,.60,.71,.82]
    # A low temple drove the ink into the ends on the earlier proof.
    # Keep the brow arc free, retain the little beauty mark below the lash,
    # and smooth the displacement of the *base* so the curl has a tangent.
    pull=np.r_[0.,1.7,3.6,lateral,3.5,0.,0.]
    pull-=.85*np.exp(-((ht+.14)/.14)**2)
    pull-=1.23*np.exp(-((ht-.409)/.109)**2)
    pull=gaussian_filter1d(pull,.65)
    pull[[0,-1]]=0.
    boost=np.array([0.,1.9,4.6,5.,6.,6.65,7.6,8.4,9.2,9.78,9.6,8.,1.,0.])
    bias=1.59*np.exp(-((ht+.08)/.235)**2)
    # The original hidden neck cap intruded into the cup. Keep every exposed
    # station; shorten only this buried soft join, not the neck or bodice.
    recipe=dict(height=h,join=[-41.,-15.691075,-26.5])
    arr=lambda p,q:np.c_[ht,level*p,level*q].tolist()
    # The first depth pass showed an intersection across the entire clip
    # (-.78 U for the right hook, up to -6.89 U at the secondary temples).
    # Move the free hook forward while releasing the adjoining temple in X.
    # Smooth envelope, zero editing of either cornea or the root anchors.
    hook=np.asarray(arr(pull+bias,boost))
    hook[:,2]+=2.70*np.exp(-((ht+.03)/.35)**4)
    recipe['hood_R']=hook.tolist()
    recipe['hood_L']=arr(pull-bias-.65*np.exp(-((ht-.392)/.13)**2),boost)
    free=1.-.34*np.exp(-((ht-.084)/.35)**4)
    recipe['Temple']=arr(pull*.87*free,boost*.72)
    recipe['Tuck']=arr(pull*.50,boost*.25)
    recipe['Under']=arr(pull*.28,boost*.21)
    recipe['Ear']=arr(pull*0.+7.,0.*boost)
    return recipe


def board(path,measurements,book,h,px):
    im=Image.new('RGB',(1740,890),'#faf9f6')
    g=ImageDraw.Draw(im)
    def text(x,y,s,size=18,c='#192937'):
        g.text((x,y),s,fill=c,font=ImageFont.load_default(size=size))
    text(44,30,'ASTER     /     01     Geometry and framing are separate observations',33)
    text(44,86,'Red: original visible edge     /     Teal: master picture     /     Blue: bare candidate     /     Brass: lock guide.  Same H and pupil spacing.',19)
    for i,(name,(model,lock)) in enumerate(book.items()):
        center=308+552*i
        def mapxy(x,q):
            return center+187*x,380+187*q
        for t in (0.,.2,.4,.6,.8,1.):
            g.line((mapxy(-1.16,t),mapxy(1.16,t)),fill='#dfdeda')
        for hand,sign in [('R',-1.),('L',1.)]:
            for tag,color in [('f6','#b85e53'),('f1','#14766f')]:
                seg=[mapxy(v[hand]['x_D']*measurements[tag]['D_over_H'],v['q']) for v in measurements[tag]['rows'] if v[hand]]
                g.line(seg,color,4)
                for x,y in seg:g.ellipse((x-3,y-3,x+3,y+3),color)
            rail=model['design']['front_fit']
            segment=[mapxy(sign*(w-dx)/h,-y/h)for y,w,b,dx in rail['rails'] if -.69<-y/h<=1.]
            g.line(segment,'#385296',3)
            segment=[mapxy(sign*(x-dx)/h,q)for q,x,dx in lock[hand]]
            g.line(segment,'#b08537',3)
            for lid in px[hand]:
                g.line([mapxy(x/h,-y/h)for x,y,_ in lid],'#23232b',2)
        text(center-174,151,name+'   /   strike  %.3f'%LEVELS[name],25)
        text(center-171,651,'Top row guides are partially occluded.',16)
        text(center-171,686,'Do not bridge interrupted jaw strokes.',16)
    text(44,770,'Control: each blink and gaze, both profile directions, nearest surface and motion limits. Do not select from a number alone.',20)
    text(44,812,'Not pixels of the reference. Measured strokes below the eye line, no fit to unrelated expression sheets.',17)
    im.save(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('rulers',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    plan=read(args.source/'plan.json')
    if 'cheek_revision' not in plan['design'] or 'front_fit' in plan['design']:
        cli.error('Expected the rejected small-cheek version, not an original or a repeated warp')
    st=Study(plan,args.source/'Kite.glb')
    if st.errors:
        raise ValueError(st.errors)
    layout={}
    surface=head(plan,layout=layout)
    x,f,_,mt,keys=surface
    h=-x[:,1].min()
    protected=np.unique(np.concatenate([row for row,k in zip(f,mt) if k=='Lid ink']))
    marks=read(PAIR/'anime-character-drawing/examples/front-judgement.json')
    obs={k:frontal(v)for k,v in marks['records'].items()}
    meta=read(args.rulers)
    result={}
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    for name,level in LEVELS.items():
        p=deepcopy(plan)
        spec=rails(meta,layout,h,level)
        guide=locks(meta,obs,st,h,level)
        guide.update(rails=spec,offsets=fit_field(st,surface,protected,spec))
        p['design']['front_fit']=guide
        update=fitted(x,guide)
        if not np.array_equal(x[protected],update[protected]):
            raise ValueError('Moving ink changed')
        lock={}
        for key in 'RL':
            v,t=st.rest[st.ids['Hook.'+key]]
            lock[key]=[(q,np.min(abs(section(v/st.unit,t,[0.,1.,0.],-q*h)[0][:,:,0])),dm)
                       for q,dm,z in guide['hood_'+key] if -.301<=q<=.501]
        result[name]=(p,lock)
        save(out/(name+'.json'),_serial(p))
    save(out/'observations.json',_serial(obs))
    board(out/'diagram.png',obs,result,h,{k:st.xyz[j]for k,j in st.aperture.items()})
    print('Locked ink:',len(protected),'support tables:',list(result))


if __name__=='__main__':
    main()
