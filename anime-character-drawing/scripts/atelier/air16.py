"""Separate the high brushes, show one low flick, and keep the lining clear."""
import numpy as np
from ruler14 import rise as R
from functools import lru_cache
from cascade import back_paths, sweep


@lru_cache(maxsize=1)
def _indices():
    """Signed sweep IDs on the body, including just one point at a collapsed tip."""
    runs=[]
    for lock in back_paths():
        key=(1+int(lock['name'].split('-')[-1]))*lock['side']
        runs.append(np.full(len(lock['s'])*8-7*lock['pointed'],key))
    return np.concatenate(runs)


# The same two lens strokes and their arc fractions in the plate, cut ticket
# and body. Initial rings stay buried. The roots are not new mesh pieces.
_PENS = {
    6: (19, 52., 20., -.08, (105.,160.,322.), (
        (16.,114.,485.), (29.,126.,465.), (55.,145.,448.),
        (85.,154.,435.), (116.,156.,415.), (137.,148.,393.),
        (154.,146.,375.), (169.,153.,369.), (180.,169.,374.))),
    19: (15, 54., 22., -.1, (29.,119.,296.), (
        (4.,115.,467.), (11.,123.,444.), (21.,129.,421.),
        (45.,133.,397.), (72.,133.,374.), (94.,135.,346.),
        (103.,136.,325.), (102.,137.,307.), (96.,140.,286.))),
}


def _redraw(q,source):
    for key,(count,w,d,turn,tip,guide) in _PENS.items():
        def stroke(n):
            p=sweep(guide,w,d,(.32,1.,0.),.67,np.degrees(turn),n)
            t=1.-(1.-np.linspace(0.,1.,n))**1.32
            return p,R(t,.12,.49)[:,None,None]
        if q.ndim==2 and len(q)==len(_indices()):
            keep=_indices()==key
            p,f=stroke(count)
            r=q[keep]
            r[:-1] += ((p[:-1]-r[:-1].reshape(-1,8,3))*f[:-1]).reshape(-1,3)
            r[-1]=p[-1,0]
            q[keep]=r
        elif q.ndim>=3 and q.shape[-2] in (8,3):
            # A stroke's terminal ring has collapsed to one point. Its old
            # tip identifies the brush independently of sample density.
            for r,s in zip(q.reshape(-1,*q.shape[-3:]),source.reshape(-1,*q.shape[-3:])):
                if np.linalg.norm(s[-1,0]-tip)>1.5:
                    continue
                if r.shape[:2]==(5,3):
                    p,f=stroke(count)
                    ids=[0,count//2,-3,-2,-1]
                    r += (p[ids][:,[0,2,4]]-r)*f[ids]
                else:
                    p,f=stroke(len(r))
                    r += (p-r)*f

def reshape(name, points):
    p=np.asarray(points,dtype=float)
    q=p.copy()
    if name!='HairBack':
        return q
    x,y,z=np.moveaxis(p,-1,0)
    u=np.abs(x); side=np.sign(x)
    # Lift the cups but relax their points, which had turned nearly vertical.
    crest=R(u,66.,130.)*R(z,541.,600.)*R(z,667.,634.)
    high=R(u,120.,178.)*R(z,488.,552.)*R(z,618.,566.)
    rim=R(u,145.,187.)*R(z,394.,436.)*R(z,488.,452.)
    q[...,0] -= (15.-9.*side)*crest+(24.-15.*side)*high+9.*rim
    q[...,2] += (10.-.42*(z-602.))*crest-.56*(z-541.)*high-.22*(u-166.)*rim
    # Round the under-turn before each final brush release.
    q[...,2] += 6.*R(x,73.,111.)*R(x,151.,126.)*R(z,544.,596.)*R(z,642.,606.)
    q[...,2] += 5.*R(u,108.,141.)*R(u,182.,152.)*R(z,503.,535.)*R(z,575.,546.)
    q[...,2] -= 4.*R(x,146.,173.)*R(z,527.,560.)*R(z,612.,565.)
    q[...,2] += 7.*R(x,107.,154.)*R(x,190.,169.)*R(z,390.,424.)*R(z,471.,443.)*R(y,102.,137.)
    q[...,2] += 5.*R(x,163.,183.)*R(z,396.,426.)*R(z,449.,427.)
    q[...,1] += 29.*R(-x,147.,204.)*R(y,118.,162.)*R(z,382.,437.)*R(z,497.,451.)
    # Break up the lower bulb. The lining and wrist corridor stay fixed.
    roundoff=R(u,97.,173.)*R(z,330.,383.)*R(z,454.,404.)
    q[...,0] -= (5.+12.*side)*roundoff
    q[...,2] += 7.*roundoff
    # The raised left bank sweeps forward beneath the main wave; keep the
    # backing lock over the split between the new point and the centre mass.
    hook=R(x,55.,102.)*R(x,164.,129.)*R(y,115.,75.)*R(z,310.,352.)*R(z,399.,359.)
    q[...,0] -= 11.*hook
    q[...,1] += 4.*hook
    q[...,2] += 6.*hook
    support=R(x,-38.,24.)*R(x,114.,58.)*R(z,401.,343.)*R(z,279.,316.)
    q[...,0] += (9.+18.*R(y,94.,143.))*support
    q[...,1] += 4.*support
    _redraw(q,p)
    # Keep the lower roots behind the lining and drape the next lock over them.
    x,y,z=np.moveaxis(q.copy(),-1,0)
    band=R(z,362.,411.)*R(z,484.,434.)
    wrap=R(x,17.,55.)*R(x,145.,86.)*R(y,143.,161.)*band
    q[...,2]-=12.*wrap
    stem=R(x,-67.,-6.)*R(x,141.,98.)*R(y,87.,110.)*R(y,147.,123.)*band
    q[...,1]+=(12.-5.*R(abs(x),49.,91.))*stem
    q[...,1]+=6.*R(-x,62.,84.)*R(-x,139.,105.)*R(y,90.,111.)*R(y,139.,121.)*band
    bridge=R(x,36.,86.)*R(x,132.,105.)*R(y,108.,126.)*R(y,166.,147.)
    q[...,1]+=9.*bridge*R(z,319.,365.)*R(z,437.,387.)
    fold=R(x,58.,94.)*R(x,123.,101.)*R(y,119.,135.)*R(z,326.,361.)*R(z,442.,395.)
    q[...,0]+=6.*fold
    q[...,1]+=8.*fold
    core=R(x,6.,39.)*R(x,73.,52.)*R(y,120.,149.)*R(z,360.,399.)*R(z,446.,415.)
    q[...,0]+=4.*core
    q[...,1]+=9.*core
    # Turn the far arc behind the elbow. Return its near tip to the skirt arc.
    x,y,z=np.moveaxis(q.copy(),-1,0)
    flank=R(-x,105.,189.)*R(z,260.,333.)*R(z,600.,520.)
    q[...,0]+=4.5*flank
    q[...,2]+=20.*R(z,439.,350.)*flank
    cusp=R(-x,101.,187.)*R(z,466.,536.)*R(z,612.,563.)
    q[...,0]+=8.*R(y,143.,93.)*cusp
    q[...,1]+=(42.*flank+16.*cusp)*R(y,216.,104.)
    q[...,2]+=(17.-9.*R(-x,214.,235.))*R(-x,164.,198.)*R(y,74.,133.)*R(z,485.,539.)*R(z,599.,578.)
    low=R(-x,164.,203.)*R(y,122.,171.)*R(z,393.,426.)*R(z,498.,449.)
    q[...,0]+=9.*low
    q[...,1]+=6.*low
    tail=R(x,34.,72.)*R(x,179.,135.)*R(y,91.,129.)*R(z,375.,324.)
    q[...,0]+=20.*np.tanh((x-103.)/20.)*(.57+.68*R(z,321.,294.))*tail
    q[...,2]+=(2.+2.1*R(x,96.,109.)*R(z,318.,306.)*R(z,292.,300.))*tail
    # Unroll the last exposed leaf rather than ending it in a block.
    x,y,z=np.moveaxis(q.copy(),-1,0)
    belly=R(x,70.5,76.)*R(y,123.,130.)*R(z,337.,307.)
    edge=R(x,84.,101.)
    tip=R(z,298.,288.)
    curl=-6.+edge*(3.2+9.8*R(z,308.,291.))
    q[...,0]+=belly*((1.-tip)*curl+.5*tip)
    q[...,0]-=2.8*R(x,111.,131.)*R(y,116.,129.)*R(z,337.,328.)*R(z,302.,319.)
    q[...,2]-=2.2*belly*R(z,307.,288.)
    return q
