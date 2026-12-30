"""Pose keys on the standing drawing ruler, before skinning or modelling."""
import argparse
from pathlib import Path

import cv2
import numpy as np

import arm_plan
import figure_leg
import figure_shirt
import figure_skirt
import figure_sleeve
import motion_plan
from finger_rig import DIGITS, controls, palm_axis
from figure import Board, PHASES, RULE
from figure_camera import Camera
from figure_structure import INK, RED, TEAL, PENCIL, joint
from figure_view import HeadPens, arm
from hand_form import WRIST, digit_plan
from master import M, frame, ellipse, ease, spline
from paper import png
from profile_ink import envelope, ornaments
from proportions import STANDING, shape
from tresses import hair
from visage import visage

TITLES = {'Idle': ('自然待机', 'L'), 'Wave': ('挥手问好', 'R'),
          'Peace': ('手指比耶', 'L'), 'Step': ('提步致意', 'R')}
FLOOR, SCALE = 820., .782
PAPER, SHADE, LINE = '#fffdfb', '#d9c9de', '#332839'


def _unit(v):
    return v/np.linalg.norm(v)


def _chain(j,side,names):
    return np.array([j[name+'.'+side] for name in names.split()])


def _carrier(view,rest,posed):
    """Map the paper curves by their own anchor heights in standing space."""
    change = posed-rest
    def project(q):
        q = np.asarray(q)
        drift = np.stack([np.interp(q[...,2],rest[:,2],c) for c in change.T],axis=-1)
        return view(q+drift)
    project.scale,project.yaw,project.pitch = view.scale,view.yaw,view.pitch
    return project


def _sleeve(view,world,side):
    source = arm_plan.JOINTS
    chain = [world[bone+'.'+side] for bone in arm_plan.SEGMENTS]
    def project(q):
        q = np.asarray(q)
        a,b,c = [q@m[:3,:3].T+m[:3,3] for m in chain]
        elbow = ease(q[...,2],source[1,2]+16.,source[1,2]-16.)[...,None]
        wrist = ease(q[...,2],source[2,2]+12.,source[2,2]-17.)[...,None]
        return view(a+(b-a)*elbow+(c-b)*wrist)
    project.scale,project.yaw = view.scale,view.yaw
    return project


def _head(p,view,j,world):
    # Express the key's head turn in the portrait's downward chart.
    # The lower locks follow the pelvis instead of tilting as a rigid board.
    origin = STANDING.sheet([0.,0.,0.])
    c = motion_plan.transform(world['Head'],origin)
    chart = np.array([[1,0,0],[0,0,-1],[0,-1,0]])
    m = chart@world['Head'][:3,:3]@chart.T
    angles = np.degrees([np.arctan2(-m[2,0],m[2,2]),-np.arcsin(m[2,1]),
                         np.arctan2(-m[0,1],m[1,1])])
    band = M.band(*angles)
    cam = Camera(tuple(view(c)[:2]),view.scale,height=origin[2])
    pens = HeadPens(p,cam)
    rot = frame(band)
    def hanging(q):
        fit = shape(q.reshape(-1,3),'HairBack').reshape(q.shape)
        fixed = STANDING.local(fit)@rot.T
        drift = j['Pelvis']-[0.,4.,435.]
        base = (view(fit+drift)-view(c))/pens.zoom
        return base+(fixed-base)*ease(fit[...,2],311.,660.)[...,None]
    ornaments(pens,band,standing=True)
    skin = visage(pens,band,{'rest':True})
    hair(pens,band,skin,hanging)


def _body(p,view,j,world,motion):
    rest = np.array([[0.,4.,435.],[0.,1.,573.],[0.,1.,654.]])
    torso = _carrier(view,rest,np.array([j[k] for k in ('Pelvis','Chest','Neck')]))
    for sign,side in ((1,'L'),(-1,'R')):
        leg = _chain(j,side,'Ankle Knee Hip')
        source = np.array([[20.6,15.,31.5],[25.,-6.,235.],[28.,6.,450.]])*[sign,1.,1.]
        carry = _carrier(view,source,leg)
        origin = source[0]
        foot = motion_plan.rxyz(x=-motion['pitch'] if sign>0 else 0.)
        def sock(q):
            q = np.asarray(q)
            turn = (q-origin)@(foot-np.eye(3)).T
            return carry(q+turn*ease(q[...,2],66.,31.)[...,None])
        sock.scale,sock.yaw = view.scale,view.yaw
        figure_leg.draw(p,sock,sign,11,-190+sign*4)
    figure_shirt.draw(p,torso,0,11,-146)
    def skirt(q):
        # A first cloth study: the rising knee opens the front, not the back.
        sway,lift,twist = motion['skirt']
        x,y,z = np.moveaxis(q,-1,0)
        gain = ease(z,537.,287.)
        a = np.deg2rad(-lift*gain*ease(y,45.,-59.))
        rise = (y+16.)*np.sin(a)+(z-498.)*(np.cos(a)-1)
        swing = gain*np.deg2rad(sway*(498.-z)-twist*y)
        return torso(np.stack((x+swing,y,z+rise),-1))
    skirt.scale,skirt.yaw = view.scale,view.yaw
    # Behind the raised front panel the rear hem is still visible between
    # the two shins. It belongs behind both legs, not over the stocking.
    a = np.linspace(.72*np.pi,1.28*np.pi,93)
    rear = torso(shape(figure_skirt._cloth(a,212.),'Skirt'))
    top = torso(shape(figure_skirt._cloth(a,280.),'Skirt'))
    p.fill(11,-198,np.vstack([rear,top[::-1]]),'#211a27')
    p.ink(11,-197,rear,'#17131c',1.17,(.12,1.,.78,.1))
    figure_skirt.draw(p,skirt,0,11,-135)
    a = np.linspace(0.,2*np.pi,40)
    neck = torso([np.array([r*np.sin(a),1.-r*np.cos(a),np.full_like(a,z)]).T
                  for z,r in ((706.,15.),(681.,13.),(662.,19.))])
    outline = envelope(neck)
    p.fill(15,-152,outline,'#c8899b')
    p.ink(15,-151,outline,'#70464d',1.07)
    figure_shirt.draw_collar(p,torso,0,15,-88)
    _head(p,view,j,world)


def _mannequin(p,x,j,active):
    """Small, unoccluded joint key next to each wrist study."""
    v = Camera((x,1152.),.223,height=0.)
    q = v([j['Pelvis'],j['Chest'],j['Neck'],j['Head']])
    p.ink(0,0,q,PENCIL,1.5,(.9,1.,.95,.46))
    head = v(.5*(j['Head']+j['Neck']))
    sphere = ellipse(*head[:2],12.6,14.8)
    p.fill(0,1,sphere,'#efebf2')
    p.ink(0,2,sphere,INK,1.05,(.68,.94,.81,.62,.73))
    for side in ('L','R'):
        for chain,centre,tone in [('Shoulder Elbow Wrist Palm','Neck',RED if side==active else PENCIL),
                                  ('Hip Knee Ankle','Pelvis',TEAL)]:
            path = v(np.vstack([j[centre],_chain(j,side,chain)]))
            p.ink(0,2,path,tone,2.6,(.72,.94,.91,.86,.68))
            for point in path[1:]:
                joint(p,0,3,point,2.15,tone)


def _digits(curls,spread):
    """Pose each of the three links in its inherited frame; no model input."""
    angles = controls(curls,spread)
    plan = digit_plan()
    axes = np.vstack([plan.thumb[None],plan.joints])
    rows = arm_plan.mount_hand(axes.reshape(-1,3),WRIST)
    rest = shape(np.asarray(rows),'Hands').reshape(5,4,3)
    posed = rest.copy()
    for i,chain in enumerate(rest):
        carry = np.eye(3)
        for k,rod in enumerate(np.diff(chain,axis=0)):
            local = motion_plan.basis(rod,palm_axis(DIGITS[i],'L',k+1))
            turn = motion_plan.rxyz(x=angles[i][k],z=angles[i][3] if k==0 else 0.)
            carry = carry@local@turn@local.T
            posed[i,k+1] = posed[i,k]+carry@rod
    # Work from the palm ray, with the thumb on the negative transverse side.
    y = _unit(arm_plan.PALM-arm_plan.WRIST)
    x = _unit(np.cross(y,(-1.,.16,0.)))
    basis = np.array([x,y,np.cross(x,y)]).T
    return (posed-arm_plan.WRIST)@basis,np.r_[plan.thumb_radius,plan.radii]*.90


def _glove(p,axes,radii,at,direction,sign,k,layer,*,close=False):
    """A palm plane, then tapered pad arcs ordered by their depth from it."""
    side = sign*np.array([-direction[1],direction[0]])
    def paper(points):
        q = np.array(points)
        return at+k*(q[...,0,None]*side+q[...,1,None]*direction)
    size = np.sqrt(k/1.3)
    palm = spline([(-7.,-1.),(-7.4,11.),(-10.1,21.),(-11.4,29.),(-11.,38.),
                   (-9.,43.),(-2.,44.6),(5.,43.3),(11.,39.),(12.,33.),
                   (10.,23.),(7.,12.),(7.,-1.),(-7.,-1.)],114)
    shade = p.wash(paper([0,7]),paper([0,45]),
                   [(0.,'#aa97b5'),(.34,SHADE),(.63,'#eee1eb'),(.69,PAPER),(1.,PAPER)])
    p.fill(13,layer,paper(palm),shade)
    p.fill(13,layer+.1,paper([[7.,8.],[6.,22.],[8.,27.],[10.,32.],[12.,33.],
                                 [16.,29.]]),SHADE,clip=p.clip(paper(palm)))
    solids = [palm]
    for rank,i in enumerate(sorted(range(5),key=lambda m:axes[m,:,2].mean())):
        # Round each tip on the paper, even where a folded joint turns back
        # over the preceding one. Never scale the width by the projected drop.
        t = np.linspace(0.,3.,54)
        path = spline(axes[i],len(t))
        r = radii[i]*np.interp(t,[0.,.8,1.,1.65,2.,2.6,3.],
                               [1.12,.96,1.,.85,.91,.81,.7])
        theta = np.arange(24)*np.pi/12.
        circles = path[:,None,:2]+r[:,None,None]*np.stack([np.cos(theta),np.sin(theta)],-1)
        contour = envelope(circles,1)
        solids.append(contour)
        spot = np.argmin(np.sum((contour[:,None]-path[None,:,:2])**2,-1),axis=1)
        z = layer+1.+rank
        poly = paper(contour)
        p.fill(13,z,poly,shade)
        weight = ease(t[spot],.04,.77)
        p.ink(13,z+.1,poly,SHADE,3.1*size,weight*ease(contour[:,0]-path[spot,0],0.,1.),
              clip=p.clip(poly))
        p.ink(13,z+.2,poly,LINE,1.12*size,weight)
        if close:
            for j in (1,2):
                centre = axes[i,j,:2]
                v = _unit(axes[i,j+1,:2]-axes[i,j-1,:2])
                u = np.array([v[1],-v[0]])
                turn = np.linspace(-.76,.47,13)[:,None]
                crease = centre+radii[i]*(u*turn+v*(.15-.4*turn**2))
                p.ink(13,z+.3,paper(crease),'#9a7c93',1.04*size,(.0,.95,.6,.0))
    # Extract the outline of the union. Internal finger lines die at the
    # webs, but the thumb root must meet the glove without an open seam.
    origin = np.vstack(solids).min(0)-1.
    extent = np.vstack(solids).max(0)-origin+1.
    grid = np.zeros(np.ceil(8*extent[::-1]).astype(int),np.uint8)
    for path in solids:
        cv2.fillPoly(grid,[np.rint(8*(path-origin)).astype(np.int32)],1)
    loops,_ = cv2.findContours(grid,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.approxPolyDP(max(loops,key=cv2.contourArea),1.3,True)[:,0]/8.+origin
    p.ink(13,layer+7,paper(np.vstack([outline,outline[:1]])),LINE,1.35*size,
          (.85,.96,.74,1.,.83,.95,.85))
    if close:
        crease = spline([(-9.,30.),(-5.,32.),(-3.,37.),(-2.,40.)])
        p.ink(13,layer+.4,paper(crease),'#b09aaa',1.62,(0.,.89,.57,.0))


def _detail(p,cx,j,side,axes,radii):
    sign = 1 if side=='L' else -1
    direction = _unit((j['Palm.'+side]-j['Wrist.'+side])[[0,2]]*[1.,-1.])
    k = 2.72
    at = np.array([cx+37,1045.])-direction*32*k
    n = np.array([direction[1],-direction[0]])
    def q(x,y):
        return at+k*(n*x+direction*y)
    cuff = spline([q(-13,-6),q(-15,1),q(-17,10),q(-8,13),q(0,12),
                   q(8,14),q(17,10),q(14,1),q(12,-6)],66)
    _glove(p,axes,radii,at,direction,sign,k,811,close=True)
    shade = p.wash(q(0,-6),q(0,13),[(0.,'#ac98b4'),(.28,SHADE),(.53,'#f6edf4'),(1.,PAPER)])
    p.fill(14,821,cuff,shade)
    cut = p.clip(cuff)
    p.ink(14,823,cuff,LINE,1.48,(.21,.84,1.,.89,.27))
    for u in (-8,5):
        p.fill(14,821.1,[q(.8*u,-6),q(u-1.,15),q(u+2.6,15),q(u+1.,1)],SHADE,clip=cut)
        p.ink(14,822,[q(.78*u,-5),q(u,12)],'#977f9b',1.94,(0.,.85,.25))
    p.ink(14,823,[q(-13,-6),q(12,-6)],LINE,4.6,(1.,))


def _pose(page,x,key,i):
    name = key['name']
    title,active = TITLES[name]
    j = {name:np.asarray(q,float) for name,q in key['joints'].items()}
    page.caption(x-60,i+1,title)
    page.label(x+54,109,name,17,PENCIL,style='numeral')
    view = Camera((x,FLOOR),SCALE,height=0.)
    page.fill(0,-991,ellipse(x,FLOOR,69.,6.3),RULE,alpha=.44)
    page.rule(0,(x-114,FLOOR),(x+114,FLOOR),RULE,.88)
    tick = motion_plan.POSES[motion_plan.CLIPS.index(name)]
    world,motion,hands = motion_plan.key(name,tick)
    _body(page,view,j,world,motion)
    axes,radii = _digits(*hands[active])
    for sign,side in ((1,'L'),(-1,'R')):
        chain = _chain(j,side,'Shoulder Elbow Wrist Palm')
        carrier = _sleeve(view,world,side)
        if side==active and name in ('Wave','Peace'):
            figure_sleeve.draw_lining(page,carrier,sign,12,785)
            w,h = view(chain[-2:])[:,:2]
            _glove(page,axes,radii,w,_unit(h-w),sign,SCALE,790)
            figure_sleeve.draw(page,carrier,sign,14,800)
        else:
            arm(page,carrier,sign,12,-120)
    _mannequin(page,x-90,j,active)
    _detail(page,x,j,active,axes,radii)
    page.label(x-90,1184,f'第 {tick} 帧',14,TEAL,'center')
    page.label(x+37,1184,('左手' if active=='L' else '右手')+'　掌面',15,PENCIL,'center')


def _sheet(frames):
    page = Board(PHASES)
    page.header('米多岚　／　动作原画','四组关键姿势　　正面同尺　·　腕指分解')
    for x in (339.,640.,941.):
        page.rule(0,(x,88),(x,1193),'#e8e3eb',.93,(3.,5.))
    page.rule(0,(35,856),(1244,856))
    page.label(35,888,'腕指姿态',20,INK,style='serif')
    page.label(1244,887,'掌面转向读图　·　不改变指节长度',16,PENCIL,'right')
    for i,key in enumerate(frames):
        _pose(page,188.+301*i,key,i)
    page.footnote('红线　／　示意侧肩、肘与腕　　青线　／　髋、膝与踝',
                  '站姿设定格　·　1 格 = 2 毫米',0)
    return page


def draw(frames,out):
    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    page = _sheet(frames)
    png(page.svg(),out,page.size,3.)
    return out


if __name__=='__main__':
    from motion_plan import frames
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    print(draw(frames(),parser.parse_args().out))
