"""Ruler, massing, pin joints and visible contour studies. No image inputs."""
import numpy as np

import arm_plan
import bodice
from foot_plan import rails, ANKLE_CUT
from figure_leg import _outline
from hand_form import digit_plan, WRIST
from master import contour, ellipse
from proportions import STANDING, shape
from profile_ink import envelope

INK, GUIDE, PENCIL = '#443b50', '#aa9faf', '#82778c'
RED, TEAL = '#ad4856', '#297c80'
PAPER, HATCH = '#fffdf9', '#c0b4c5'
HIP = np.array([28., 6., 450.])
KNEE = np.array([28., 5., 235.])
ANKLE = np.array([20.6, 15., 31.5])


def joint(p,step,layer,pos,r,tone,**kwargs):
    x,y=pos[:2]
    q=ellipse(x,y,r,r,24)
    p.fill(step,layer,q,'#fff9ef',**kwargs)
    p.ink(step,layer+.1,q,tone,1.62,(1.,),**kwargs)
    p.fill(step,layer+.2,ellipse(x,y,.44*r,.44*r,18),tone,**kwargs)


def circle(c,r,axis=(0.,0.,1.),ratio=1.):
    axis=np.asarray(axis)
    axis=axis/np.linalg.norm(axis)
    # Pick a transverse seed for all three construction planes.
    u=np.cross(axis,[0.,1.,0.] if abs(axis[1])<.9 else [1.,0.,0.])
    u/=np.linalg.norm(u)
    v=np.cross(axis,u)
    a=np.linspace(0.,2*np.pi,65)[:,None]
    return np.asarray(c)+r*(np.cos(a)*u+ratio*np.sin(a)*v)


def hatch(p,step,layer,q,c=HATCH):
    clip=p.clip(q)
    lo,hi=q[:,:2].min(0),q[:,:2].max(0)
    reach=.32*(hi[1]-lo[1])
    for x in np.arange(lo[0],hi[0]+reach,6.8):
        p.ink(step,layer,[[x,lo[1]],[x-reach,hi[1]]],c,.77,(.22,.94,.16),clip=clip,alpha=.58)


def edge(p,step,layer,ring,tone,weight=1.12):
    # The far portion of each teaching ring is dotted, never drawn opaque.
    mid=np.mean(ring[:-1,-1])
    above=(ring[:,2]>=mid)
    cuts=np.r_[0,np.flatnonzero(np.diff(above))+1,len(ring)]
    for i,j in zip(cuts,cuts[1:]):
        front=above[i]
        p.ink(step,layer,ring[i:j+1],tone,weight if front else .85,(1.,),
              alpha=.95 if front else .62,dash=None if front else (3.,3.))


def volume(p,step,layer,sections,tint='#ded8e4',cross=(),key=TEAL):
    q=envelope(np.asarray(sections),smooth=1)
    a,b=q.min(0),q.max(0)
    paint=p.wash([a[0],a[1]],[b[0],a[1]+.091*(b[1]-a[1])],
             [(0.,'#eae6ef'),(.31,'#fffdf9'),(.62,'#fff9f6'),(.64,tint),(1.,'#beb4c8')])
    p.fill(step,layer,q,paint,swatch=tint)
    p.ink(step,layer+.1,q,INK,1.54,(.35,.92,.85,.45,.87,.34))
    for i in cross:
        edge(p,step,layer+.2,sections[i],key)
    return q


def block(p,view,step,layer,top,bottom,colour,*,ghost=False):
    """A tapering construction box. Rank planes by centre depth."""
    rows=[]
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    for x,y,z,w,b in (top,bottom):
        rows.append(view(np.column_stack(((x,y)+corners*[w,b],np.full(4,z)))))
    a,b=rows
    faces=[np.array([a[i-1],a[i],b[i],b[i-1]]) for i in range(4)]+[a,b]
    tones=['#beaeca','#fffcfa','#cdc5d8','#e8e2ed','#fffefd','#c9bccb']
    for i in sorted(range(6),key=lambda i:faces[i][:,2].mean()):
        f=faces[i]
        p.fill(step,layer,f,tones[i],alpha=.10 if ghost else 1.)
        p.ink(step,layer,np.vstack([f,f[:1]]),PENCIL,1.10,(1.,),
              alpha=.64 if ghost else 1.,dash=(4.,3.) if ghost else None)
        if i==2 and not ghost and view.yaw<0.:
            hatch(p,step,layer,f)
    p.ink(step,layer+.1,[a[:2].mean(0),b[:2].mean(0)],colour,1.46,(1.,))
    for q in rows:
        p.ink(step,layer+.2,q[[0,2]],colour,.83,(1.,),dash=(3.,4.),alpha=.74)
        p.ink(step,layer+.2,q[[1,3]],colour,.83,(1.,),dash=(3.,4.),alpha=.74)


def segment(p,view,layer,step,a,b,w,taper):
    vec=b-a
    sections=np.array([view(circle(a+vec*t,w*r,vec,1.12))
                       for t,r in ((.01,.52),(.06,.84),(.22,1.),(.61,.95),
                                   (.90,taper),(.99,.5*taper))])
    volume(p,step,layer,sections,cross=(1,3,4))


def guide_hand(p,view,side,layer,pattern=None):
    plan=digit_plan()
    def xy(q):
        rows=arm_plan.mount_hand(q,WRIST)
        return view(shape(np.array(rows),'Hands')*[side,1,1])
    joints=[xy(q) for q in (plan.thumb,*plan.joints)]
    if pattern is not None:
        joints = view(pattern.fingers*[side,1.,1.])
    for path in sorted(joints,key=lambda a:a[:,2].mean()):
        p.ink(7,layer,path,INK,5.7,(.64,.94,.77,.53))
        p.ink(7,layer+.1,path,PAPER,3.6,(.75,1.,.97,.58))
        for point in path[1:3]:
            p.fill(7,layer+.2,ellipse(*point[:2],1.48,1.48,14),TEAL)
    w=arm_plan.WRIST*[side,1.,1.]
    h=arm_plan.PALM*[side,1.,1.]
    if pattern is not None:
        w,h = pattern.joints[2:]*[side,1.,1.]
    block(p,view,7,layer+.3,(*w,6.,8.),(*(h-[0,0,6.]),6.,13.),TEAL)


def foot(p,view,side,layer,extra,pattern=None):
    rows=(rails(extra) if pattern is None else pattern.legs)*[side,1.,1.]
    foot=rows[rows[:,:,2].mean(axis=1)<=51.01].reshape(-1,3)
    tip=foot[foot[:,1].argmin(),1]
    heel=foot[foot[:,1].argmax(),1]
    # The heel block, instep and oblique metatarsal line are construction
    # planes. The front and back contacts come from the design curves.
    k=side*19.5
    outline=np.array([[heel,1.],[heel,20.],[14.,41.],[-3.,36.],
                      [tip+6.,14.],[tip,5.],[tip+3.,1.],[-13.,.3],[2.,4.],[18.,0.]])
    w=np.array([9.,10.,11.,11.,13.,11.,11.,15.,11.,11.])
    a,b=[view(np.c_[k+s*w,outline]) for s in (-1,1)]
    start=np.argmin(np.abs(rows[:,:,2].mean(1)-ANKLE_CUT))
    shape2=_outline(view(rows[start:]))
    p.fill(8,layer,shape2,'#f3edf1')
    cut=p.clip(shape2)
    p.ink(8,layer+.1,np.vstack([shape2,shape2[:1]]),INK,1.47,(1.,))
    for j in [1,3,4,5]:
        p.ink(8,layer+.2,[a[j],b[j]],TEAL,1.05,(1.,))
    nearest=max([a,b],key=lambda k:k[:,2].mean())
    p.fill(8,layer+.1,nearest,'#d7cedf',clip=cut)
    p.ink(8,layer+.2,np.vstack([nearest,nearest[:1]]),PENCIL,1.14,(1.,),clip=cut)
    p.ink(8,layer+.3,nearest[[0,3,5,0]],RED,1.06,(.8,1.,.54))


class Scaffold:
    """Retire the construction under the two coloured characters."""
    def __init__(self,paper,keep):
        self.page=paper
        self.keep=keep

    def _guide(self,pen,step,layer,*args,**kw):
        # Retire by region. When the rear hair is laid in, it must not
        # replace the grey head or hide the wrist before the costume arrives.
        if self.keep:
            pen(step,layer,*args,**kw)
            return
        end=10
        if step==2:
            layer+=378
            end=16
        elif step==3 and -416.<layer<-414.:
            layer+=263
            end=14
        elif step in (5,7,9):
            layer+=300 if layer<-500 else 246
            end=12 if step==7 else 13
        elif step==1:
            end=9
        pen(step,layer,*args,**kw,until=end)

    def fill(self,*args,**kw):
        self._guide(self.page.fill,*args,**kw)

    def ink(self,*args,**kw):
        self._guide(self.page.ink,*args,**kw)

    def __getattr__(self,item):
        return getattr(self.page,item)


def construct(page,view,extra,keep=False,*,pattern=None):
    p=Scaffold(page,keep)
    def ruled(step,q,tone=GUIDE):
        p.ink(step,-891,view(q),tone,1.36,(.54,1.,.81,.67),dash=(6.,3.))

    shell = STANDING.sheet if pattern is None else lambda x:pattern.portrait(STANDING.sheet(x))
    chest_curve = (lambda x:x) if pattern is None else pattern.shirt
    c=shell([0.,0.,0.])
    radius=STANDING.k*STANDING.radius*(1. if pattern is None else pattern.ratio)
    ruled(1,[c,[0.,0.,671.],[0.,-5.,560.],[0.,6.,450.],[0.,5.,236.],[0.,15.,0.]])
    for mark in (arm_plan.SHOULDER,HIP,KNEE,ANKLE):
        ruled(1,[mark*[-1.,1.,1.],mark])
    # Head sphere and centre band. This is a study dummy, not a traced face.
    lat=np.linspace(-234,221,44)
    az=np.linspace(-np.pi,np.pi,81)
    sections=view(shell(contour(lat[:,None],az)))
    volume(p,2,-410,sections)
    for axis in ((1,0,0),(0,1,0)):
        edge(p,2,-409,view(circle(c,radius,axis)),PENCIL,1.)
    mid=view(shell(contour(lat,0.)))
    p.ink(2,-408,mid,RED,1.77,(.2,.97,.6,.8,.15))
    edge(p,2,-409,view(shell(contour(75.,az))),TEAL,1.74)
    edge(p,2,-409,view(shell(contour(-54.,az))),PENCIL,1.)
    for side in (-1,1):
        anchor=view(shell([side*88.,75.,142.5]))
        if anchor[2]>view(c)[2]:
            joint(p,2,-407,anchor,4.,TEAL)
    for side in (-1,1):
        if side*view.yaw<0.:
            rim=shell([side*158.,84.,0.])
            edge(p,2,-407,view(circle(rim,12.,[1,0,0],.68)),TEAL)

    volume(p,3,-415,[view(circle([0,0,h],r)) for h,r in [(698,15),(677,14),(647,23)]])
    block(p,view,3,-445,(0,0,657,52,29),(0,-2,558,42,35),RED,ghost=True)
    block(p,view,3,-455,(0,2,505,44,31),(0,6,434,54,35),TEAL)
    chest=[view(chest_curve(shape(bodice.section(bodice.design_z(z)),'Torso')))
           for z in (658.,643.,627.,617.,605.,594.,583.,575.,569.)]
    volume(p,4,-450,chest)
    p.ink(4,-448,[q[0] for q in chest],RED,1.9,(.29,.98,.89,.42))
    shells=[view(circle([0.,z*.04-22.,z],r,ratio=.79)) for z,r in
            [(575,39),(535,32),(499,39),(476,40)]]
    volume(p,4,-465,shells,cross=(1,2))
    # Measured clothing section, not the enclosed body's anatomical depth.
    for z in (617.,583.):
        q=view(chest_curve(shape(bodice.section(bodice.design_z(z)),'Torso')))
        edge(p,4,-447,np.vstack([q,q[0]]),RED,1.46)
    for j,side in enumerate(sorted((-1,1),key=lambda s:view([s*30,0,500])[2])):
        flip=np.array([side,1.,1.])
        a,b,w,h=(arm_plan.JOINTS if pattern is None else pattern.joints)*flip
        hip,knee,ankle=np.array([HIP,KNEE,ANKLE])*flip
        z=-530. if not j and abs(view.yaw)>17. else -370.
        ruled(1,[a,b,w,h],RED)
        ruled(1,[hip,knee,ankle],TEAL)
        segment(p,view,z,5,a,b,13.7,.78)
        segment(p,view,z+1,5,b,w,11.6,.6)
        segment(p,view,-495+j*8,6,hip,knee,24.6,.64)
        leg=[view(circle(q.mean(0)*flip,.46*np.ptp(q[:,0]),ratio=1.12))
             for q in (rails(extra) if pattern is None else pattern.legs)[2:16]]
        leg.append(view(circle(ankle,10.8)))
        p.ink(6,-494+j*8,view([hip,knee]),TEAL,1.45,(.62,1.,.54))
        volume(p,6,-493+j*8,leg,cross=(1,5,11))
        p.ink(6,-491+j*8,view([knee,ankle]),TEAL,1.36,(.5,.94,.47))
        for v in (hip,knee,ankle):
            joint(p,6,-490+j*8,view(v),5.7,TEAL)
        guide_hand(p,view,side,z+3,pattern)
        foot(p,view,side,-490+j*8,extra,pattern)
        p.ink(9,z+6,view([a,b,w,h]),RED,2.2,(.64,1.,.91,.37))
        for v in (a,b,w):
            joint(p,9,z+6.5,view(v),5.9,RED)
