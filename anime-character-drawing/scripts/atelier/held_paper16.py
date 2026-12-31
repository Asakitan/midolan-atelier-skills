"""Held cels only: project the sewn sleeves, two cuff cages and bent fingers.

All marks are pressure curves on the original drawing charts. The small local
depth field determines visibility only. No mesh, camera render or cel is read.
"""
import numpy as np
import cuff_cage
import figure_sleeve
import hold_cuff16
from master import ease, spline
from occlusion import depth, boundary
from proportions import shape
from ruler14 import carry
from sleeve import panels, _phase


def _move(m,q):
    return q@m[:3,:3].T + m[:3,3]


def _neutral(part):
    q = panels()[int(part=='Cuffs')][0]
    if part=='Cuffs':
        edge,step = q[-1], q[-2]-q[-1]
        back = edge.mean(axis=0)-edge
        q = np.array([*q,edge+.047*back+.10*step,edge+.08*back+.82*step])
    return shape(q.reshape(-1,3),part).reshape(q.shape)


def _arm(page,view,pose,i):
    world = pose['world']
    sign,side = (1.-2*i),'LR'[i]
    U,F = world['UpperArm.'+side],world['Forearm.'+side]
    def project(raw):
        q = page.cut.sleeve(carry(raw,'Sleeves'))
        t = ease(raw[...,2:],562.,506.)
        bent = (1.-t)*_move(U,q)+t*_move(F,q)
        if pose['name'] in ('I00','I04'):
            quarter = pose['name']=='I04'
            press = np.asarray(hold_cuff16.PRESS_I04 if quarter else hold_cuff16.PRESS)
            shift = np.stack((press[:,i]*sign,press[:,2],np.zeros(len(press))),axis=1)
            shift = shift@world['Chest'][:3,:3].T
            a = bent[5:18]
            if a.ndim==3:
                radial = a-a.mean(1,keepdims=True)
                if quarter:
                    axis = np.gradient(bent.mean(axis=1),axis=0)[5:18]
                else:
                    k = t[5:18].mean(axis=1)
                    axis = (1.-k)*U[:3,0] + k*F[:3,0]
                axis /= np.linalg.norm(axis,axis=1,keepdims=True)
                x = np.einsum('ijk,ik->ij',radial,axis)
                along = x[...,None]*axis[:,None,:]
                a += (radial-along if quarter else along)*(press[:,3+i]-1.)[:,None,None]
                shift = shift[:,None]
            a += shift
        return view(bent)
    project.scale = view.scale
    front = view(pose['arms'][i,1])[2] > view(_move(world['Chest'],np.array([0.,0.,530.])))[2]
    layer = -124 if front else -166
    figure_sleeve.draw(page,project,sign,14,layer,parts=(False,))
    q = project(_neutral('Sleeves')*[sign,1.,1.])
    # A pale pressure return separates the black foreground from the skirt.
    if front:
        d = np.gradient(q.mean(1)[:,:2],axis=0)
        v = sign*(q[...,0]*d[:,1,None]-q[...,1]*d[:,0,None])
        rail = q[np.arange(len(v)),v.argmin(1),:2]
        start = 8 if pose['name']=='I00' else 11
        page.ink(14,layer+3.1,spline(rail[start:18],57),'#493b4b',1.02,(0.,.67,.86,.83,.56,.0),alpha=.87)
    return q


def _marks(j):
    # Same irregular fan tucks as ink_sleeve16._cuff, in material units.
    lead = (-.42,-.15,.16,-.37,.34,-.24)[j]
    start = (2.5,7.,3.8,5.1,4.6,2.7)[j]
    bottom = (46.9,39.,47.,46.9,41.,47.)[j]
    turn = (.04,-.08,-.04,.03,.11,.05)[j]
    yield ((lead,start,0.),(turn,24.,1.23),(0.,bottom,1.02))
    yield (((.19,7.,0.),(.07,23.,1.01),(.74,18.,.94),(.47,8.,0.)),
           ((-.62,7.,0.),(-.23,26.,.93),(-.08,30.,.98),(-.74,36.,0.)),
           ((-.15,45.,0.),(-.64,36.,.88),(-.10,29.,1.04),(-.29,23.,0.)))[j%3]
    yield (((.06,43.,0.),(.45,34.,1.02),(.82,32.,0.)) if j in (0,4,5)
           else ((.52,4.,0.),(.65,10.,.88),(.21,14.,0.)))
    yield ((.04,47.,.72),(.42,51.,.84),(.73,49.,0.))


def _lines(q,i):
    levels = np.r_[47.*panels()[1][1],48.7,54.4]
    def path(k,j,knots):
        runs = [np.linspace(a,b,24,endpoint=False) for a,b in zip(knots,knots[1:])]
        x,y,w = np.vstack([*runs,knots[-1]]).T
        t = np.minimum(y/47.,1.)
        phase = (2.*k+1.+(1.-2*(j%2))*x)*np.pi
        a = phase/6.
        for _ in range(5):
            a += (phase-_phase(True,a,t))/6.
        u = 40.*a/(2.*np.pi)
        col = np.floor(u).astype(int)
        r = np.interp(y,levels,np.arange(12))
        row = np.floor(r).astype(int)
        def at(h):
            return q[h,col%40]+(u-col)[:,None]*(q[h,(col+1)%40]-q[h,col%40])
        return at(row)+(r-row)[:,None]*(at(row+1)-at(row)),w

    for k in range(6):
        j = (k+2*i)%6
        for knots in _marks(j):
            yield path(k,j,knots)
    for h,width in ((0,.86),(9,1.)):
        v = np.linspace(0.,40.,321)
        a = v.astype(int)
        yield q[h,a%40]+(v-a)[:,None]*(q[h,(a+1)%40]-q[h,a%40]), np.full_like(v,width)


def _linen(q,columns,edge):
    # A receding shoulder can have a second front-facing patch. Choose
    # the envelope *of the light cloth*, not its first positive Jacobian.
    x = np.clip(columns[None,:],-edge[:,None],edge[:,None])-columns[0]
    j = np.floor(x).astype(int)
    i = np.arange(len(q))[:,None]
    cloth = q[i,j]+(x-j)[...,None]*(q[i,j+1]-q[i,j])
    bias = 1.e-8*np.abs(columns)
    lo = (cloth[...,0]+bias).argmin(1)
    hi = (cloth[...,0]-bias).argmax(1)
    # The folded return is a wash, not another stepped angular sample.
    rows = i[:,0]
    for outer,step in ((lo,2),(hi,-2)):
        lip = cloth[rows,outer]
        inner = cloth[rows,outer+step]
        for _ in range(4):
            inner[1:-1] = .25*inner[:-2]+.5*inner[1:-1]+.25*inner[2:]
        cloth[rows,outer+step] = .56*inner+.44*(.9*lip+.1*cloth[:,len(columns)//2])
    return cloth,lo,hi


def draw(page,view,pose,fingers):
    page.held_linen = _linen
    world = pose['world']
    arms,rigid,hands = [],[],[]
    for i,side in enumerate('LR'):
        sign = [1.-2*i,1.,1.]
        arms.append(_arm(page,view,pose,i))
        c = page.cut.reshape('Cuffs',carry(_neutral('Cuffs')*sign,'Cuffs'))
        rigid.append(_move(world['Forearm.'+side],c))
        palm,rays = fingers(*pose['a']['arms'][side],pose['a']['opposition'][side])
        def glove(q):
            return view(_move(world['Hand.'+side],page.cut.hand(q*sign)))
        hands.append([glove(q) for q in (palm,*rays)])
    controls = hold_cuff16.solve(pose['name'],rigid)
    cuffs = [view(q+cuff_cage.expand(q,d)) for q,d in zip(rigid,controls)]
    pts = np.concatenate([q.reshape(-1,3) for h,c in zip(hands,cuffs) for q in (*h,c)])
    origin = pts[:,:2].min(0)-2.
    scale = 5.
    size = np.ceil((pts[:,:2].max(0)+2.-origin)*scale).astype(int)
    def field(q):
        return depth(q,at=origin,scale=scale,shape=tuple(size[::-1]))
    panels_z = [field(q) for q in cuffs]
    top = np.maximum(*panels_z)
    for sleeve in arms:
        np.maximum(top,field(sleeve),out=top)
    digit = np.zeros_like(top,dtype=np.uint8)
    for j,ring in enumerate((*hands[0], *hands[1]),1):
        z = field(ring)
        front = z>top
        digit[front],top[front] = j,z[front]
    for i,q in enumerate(cuffs):
        for edge in boundary((panels_z[i]==top)&(top>-1.e5),origin,scale):
            page.fill(14,-109,edge,'#faf9f9')
            page.ink(14,-108,edge,'#302433',1.38,(.75,.93,.86,.97,.75))
        for inner in boundary((field(q[9:])==top)&(top>-1.e5),origin,scale):
            page.fill(14,-108.5,inner,'#e9e7ea')
        for path,width in _lines(q,i):
            x,y = ((path[:,:2]-origin)*scale).astype(int).T
            shown = (np.abs(top[y,x]-path[:,2])<1.8) & (top[y,x]==panels_z[i][y,x])
            ids = np.flatnonzero(shown)
            for run in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
                if len(run)<3 or np.linalg.norm(np.diff(path[run,:2],axis=0),axis=1).sum()<2.75:
                    continue
                pressure = width[run]/1.24
                pressure[[0,-1]] *= .42
                page.ink(14,-107,path[run],'#302433',1.4,pressure)
    for j in np.unique(digit[digit>0]):
        for edge in boundary(digit==j,origin,scale):
            page.fill(13,-106,edge,'#fff9f8')
            page.ink(13,-105,edge,'#332839',1.04,(.67,.82,.52,.87,.67))
