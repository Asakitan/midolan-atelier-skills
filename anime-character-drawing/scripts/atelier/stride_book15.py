"""Three pre-rig movement studies on the standing drawing grid.

python -B -X utf8 stride_book15.py --out FOLDER

The figures follow the travelling camera. The studies below put mileage
back into each ankle, so a planted foot has a fixed place on the floor.
Only the drawing curves and continuous motion plan are used.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import drape14
import figure_leg
import figure_shirt
import figure_sleeve
import kinetic15
import lock_fit15
import motion_plan as M
import pattern15
import ruler14 as R
import sole15
import stride_skirt15
from cascade import back_paths, shell_sections
from figure import Board, PHASES, RULE
from figure_camera import Camera
from figure_structure import INK, PENCIL, RED, TEAL, joint
from figure_view import HeadPens
from finger_rig import LITTLE15, DIGITS, controls, palm_axis
from fit_book14 import _glove
from foot_plan import rails
from fringe import sections
from master import M as HEAD, ease, ellipse, spline
from paper import png
from profile_ink import envelope, ornaments
from proportions import STANDING, shape
from ruler_book14 import dress
from tresses import hair, ribbon
from visage import visage


KEYS = {
    'Walk': ('走路', (52, 56, 60, 65), ('脚跟先到', '后足离地', '摆腿过身', '向前送足')),
    'Run': ('跑步', (41, 45, 48, 50), ('单足着地', '屈膝缓冲', '后蹬伸展', '双脚腾空')),
    'Turn': ('转身', (24, 39, 65, 95), ('引肩', '侧身', '背转', '收步')),
}
SIDES = (('L', 1., TEAL), ('R', -1., RED))
CENTRES = (193., 493., 793., 1093.)
FLOOR, SCALE, ANGLE = 745., .697, 82.
PAPER = '#fffdfb'
ANKLE = np.array([20.6, 15., 31.5])
KNEE = np.array([25., -6., 235.])
HIP = np.array([28., 6., 450.])


def _move(m, q):
    return np.asarray(q)@m[:3,:3].T+m[:3,3]


def _mix(a, b, t):
    return a+(b-a)*t[...,None]


def _view(view, pose):
    def lens(q):
        return view(pose(np.asarray(q)))
    lens.scale,lens.yaw,lens.pitch = view.scale,view.yaw,view.pitch
    return lens


def _arrow(p, path, tone, layer=45, width=1.6, size=6.):
    q = np.asarray(path)
    p.ink(0,layer,q,tone,width,(.36,.86,.96,.84))
    d = M.unit(q[-1]-q[-2])
    edge = q[-1]-size*d
    cross = .44*size*np.array([-d[1],d[0]])
    p.fill(0,layer+.1,[edge+cross,q[-1]+.8*d,edge-cross],tone)


def _sole(pose, i):
    """Unroll the ankle to the current flat footprint; toe rotation is separate."""
    side,sign,_ = SIDES[i]
    s = pose['s']
    _,pitch,yaw,plant = s['feet'][side]
    rot = M.rxyz(z=s['heading'])
    turn = M.rxyz(z=s['heading']+yaw)
    ankle = rot@pose['ankles'][i]-[0.,s['distance'],0.]
    flat = ankle-turn@sole15.support(pitch,sign)
    return ankle,flat,turn,plant


@lru_cache(maxsize=1)
def _pattern():
    palm,rays,axes = _glove(True)
    foot = R.legs(rails())
    return foot, R.carry(palm,'Hands'),[R.carry(q,'Hands') for q in rays],R.carry(axes,'Hands')


def _fingers(curls, fan, opposition=0.):
    """Pose the five standing pen sweeps in palm space before mirroring."""
    _,palm,rays,axes = _pattern()
    posed = []
    for digit,chain,ring,angles in zip(DIGITS,axes,rays,controls(curls,fan,opposition)):
        t = np.linspace(.5 if digit=='Thumb' else 0.,3.,len(ring))
        base = ease(t,*LITTLE15) if digit=='Little' else ease(t,-.22,.72 if digit=='Thumb' else .58)
        middle,end = ease(t,.57,1.44),ease(t,1.57,2.44)
        result = ring*(1.-base[:,None,None])
        matrix = np.eye(4)
        for j,weight in enumerate((base-middle,middle-end,end)):
            basis = M.basis(chain[j+1]-chain[j],palm_axis(digit,'L',j+1))
            turn = M.rxyz(x=angles[j],z=angles[3] if j==0 else 0.)
            matrix = matrix@M.about(chain[j],basis@turn@basis.T)
            result += _move(matrix,ring)*weight[:,None,None]
        posed.append(result)
    return palm,posed


def _leg(pose, i):
    """Two transported link frames, then roll the instep about the ankle."""
    side,sign,_ = SIDES[i]
    flip = [sign,1.,1.]
    h,k,a = HIP*flip,KNEE*flip,ANKLE*flip
    hip,knee,ankle = (pose[key][i] for key in ('hips','knees','ankles'))
    thigh = M._transport(k-h,knee-hip)
    shin = M._transport(a-k,ankle-knee)
    _,pitch,yaw = pose['s']['feet'][side][:3]
    sole = M.rxyz(x=-pitch,z=yaw)
    toe = M.axis_angle([1.,sign*.27,0.],np.deg2rad(.24*pitch))
    pattern = _pattern()[0][15:]
    heel = pattern[...,1].max()
    ball = np.array([18.8*sign,heel-.705*(heel-pattern[...,1].min()),8.])
    def move(q):
        x,y,z = np.moveaxis(q,-1,0)
        foot = _mix(q,(q-ball)@toe.T+ball,ease(ball[1]+.27*(sign*x-18.8)-y,-7.,7.))
        foot = (foot-a)@sole.T+ankle
        calf = (q-k)@shin.T+knee
        weight = ease(z+.36*np.minimum(y-a[1],0.),16.,47.)
        return _mix(_mix(foot,calf,weight),(q-h)@thigh.T+hip,ease(z-k[2],-38.,38.))
    return move


def _skirt(name, f, pose, cut=None):
    """Interpolate the eight radial supports at their sewn meridians."""
    knees = kinetic15.pelvis_knees(pose)
    supports = (cut.cel16.flare(name) if 'name' in pose else
                stride_skirt15.panels(name,f,pose['s'],knees))
    cloth = cut.skirt() if cut else drape14.design().copy()
    i,j = np.divmod(np.arange(80),10)
    weights = np.maximum(j-.5,0.)/9.
    curves = _mix(supports[:,i],supports[:,(i+1)%8],weights)
    z = cloth[...,2].mean(1)
    previous = np.zeros((80,3))
    for a,b,shift in zip((6,9,11),(9,11,14),curves):
        cloth[a:b] += _mix(previous,shift,ease(z[a:b],z[a],z[b])[:,None])
        previous = shift
    cloth[14:18] += curves[2]
    cloth[18:] += curves[0]
    return cloth


def _hand(p,glove,sign,layer,pattern):
    """Union the open webs in the lens; never cap a digit in mid-air."""
    palm,rays = pattern
    rings = [glove(q*[sign,1.,1.])[...,:2] for q in (palm,*rays)]
    edge = np.vstack([q.reshape(-1,2) for q in rings])
    lo = edge.min(0)-1.
    mask = np.zeros(np.ceil(12.*(edge.max(0)+1.-lo)).astype(int)[::-1],np.uint8)
    curves = [np.rint(12.*(q-lo)).astype(np.int32) for q in rings]
    def join(*spans):
        cv2.fillConvexPoly(mask,cv2.convexHull(np.vstack(spans)),1)
    for q in curves:
        for a,b in zip(q,q[1:]):
            join(a,b)
    join(curves[0][-1],*(r[1] for r in curves[2:]))
    join(curves[0][3],curves[0][4],curves[1][0])
    loops,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    q = cv2.approxPolyDP(max(loops,key=cv2.contourArea),1.82,True)[:,0]/12.+lo
    for _ in range(2):
        nxt = np.roll(q,-1,axis=0)
        q = np.stack([.78*q+.22*nxt,.22*q+.78*nxt],1).reshape(-1,2)
    outline = np.vstack([q,q[:1]])
    tint = p.wash(rings[0][0].mean(0),rings[0][-1].mean(0),
                  [(0.,'#a28cac'),(.64,'#dfd0df'),(1.,PAPER)])
    p.fill(13,layer,outline,tint)
    cut = p.clip(outline)
    for rod in rings[1:]:
        # Draw only the crease approaching the fingertip, not the return.
        centre = rod.mean(1)
        tangent = centre[len(rod)//2]-centre[0]
        across = sign*np.array([tangent[1],-tangent[0]])
        support = ((rod-centre[:,None])@across).argmin(1)
        rim = rod[np.arange(len(rod)),support]
        tip = max(23,int((centre@tangent).argmax()))
        path = spline(rim[np.linspace(9,tip,6).astype(int)])
        p.ink(13,layer+1,path,'#c5b0ce',2.4*glove.scale,(0.,.62,.51,.0),clip=cut)
        p.ink(13,layer+2,path,'#392c41',1.05*glove.scale,(.0,.55,.84,.18),clip=cut)
    p.ink(13,layer+9,outline,'#332839',1.38*glove.scale,(.94,1.,.84,.94,.89))


def _arm(p, view, pose, i, layer):
    side,sign,_ = SIDES[i]
    upper,lower,hand = [pose['world'][bone+'.'+side] for bone in ('UpperArm','Forearm','Hand')]
    def carrier(raw):
        q = R.carry(raw,'Sleeves')
        if hasattr(p,'cut'):
            q = p.cut.sleeve(q)
        return _mix(_move(upper,q),_move(lower,q),ease(raw[...,2],562.,506.))
    sleeve = _view(view,carrier)
    glove = _view(view,lambda q:_move(hand,p.cut.hand(q) if hasattr(p,'cut') else q))
    figure_sleeve.draw_lining(p,sleeve,sign,12,layer)
    _hand(p,glove,sign,layer+8,_fingers(*pose['a']['arms'][side][-2:],pose['a']['opposition'][side]))
    figure_sleeve.draw(p,sleeve,sign,14,layer+21)


def _portrait(p, view, pose):
    """The original face on its own rotating chart; the nape hangs below it."""
    world = pose['world']
    cut = getattr(p,'cut',None)
    portrait = getattr(cut,'hymme16',R)
    root = portrait.portrait(STANDING.sheet([0.,0.,0.]))
    c = view(_move(world['Head'],root))
    virtual = Camera(tuple(c[:2]),view.scale,height=root[2])
    pens = getattr(p,'head_pens',HeadPens)(p,virtual,ruler=portrait)
    chart = np.array([[1,0,0],[0,0,-1],[0,-1,0]])
    m = chart@M.rxyz(x=view.pitch)@M.rxyz(z=view.yaw)@world['Head'][:3,:3]@chart.T
    yaw,pitch,roll = np.degrees([np.arctan2(-m[2,0],m[2,2]),-np.arcsin(m[2,1]),
                                 np.arctan2(-m[0,1],m[1,1])])
    band = HEAD.band(yaw,pitch,roll)
    def locks(raw, part):
        fit = R.portrait if part=='Bangs' else R.hair
        q = fit(shape(raw.reshape(-1,3),part)).reshape(raw.shape)
        q = cut.locks(part,q) if cut else lock_fit15.reshape(part,q)
        return draped(q,part)
    def draped(q,part):
        moved = _move(world['Head'],q)
        if part in ('HairBack','HairShell'):
            # A kinematic drawing, not the subsequent inertia solve.
            moved = _mix(q+pose['s']['p'],moved,ease(q[...,2],325.,667.))
            if 'name' in pose:
                moved[...,0] += cut.cel16.release(pose['name'],q)
        uv = view(moved)-c
        uv[...,2] *= view.scale
        return uv/pens.zoom
    def hanging(q):
        return locks(q,'HairBack')
    front = abs(yaw)<107.
    ornaments(pens,band,standing=front,recut=getattr(cut,'portrait_recut',None))
    shell_pen = (lambda q:locks(q,'HairShell')) if cut else hanging
    if front:
        if 'name' in pose:
            import hymme_lids16
            gaze=hymme_lids16.gaze(pose['name'],pose['a']['gaze'],pose['a']['blink'])
        else:
            gaze={'rest':True}
        skin = visage(pens,band,gaze)
        hair(pens,band,skin,hanging,temple=lambda q:locks(q,'HairFront'),
             dressed=cut.paper_locks(draped) if cut else None, shell_projection=shell_pen)
        return
    # Looking at the back, the entire crown occludes the bangs and face.
    # Project the rear ribbons in depth order over the shirt and the arms.
    shell = shell_pen(shell_sections(n=53))
    rear = envelope(shell[:,:53],panels=True)
    shade = pens.wash(shell[0,26],shell[9,26],[(0.,'#eeeaf3'),(.6,'#ddd4e5'),(1.,'#9987a4')])
    pens.fill(30,90,rear,shade)
    pens.ink(30,91,rear,'#443b4c',2.1,(.68,.94,.84,.56))
    paths = (cut.paper_locks(draped,('HairBack',)) if cut else
             [(lock,hanging(sections(lock))) for lock in back_paths(42)])
    for j,(lock,q) in enumerate(sorted(paths,key=lambda pair:pair[1][...,2].mean())):
        ribbon(pens,lock,q,92+j*.28,None,standing=True)


def _body(p, view, name, f, pose):
    world = pose['world']
    def torso(q):
        spine = _mix(_move(world['Pelvis'],q),_move(world['Spine'],q),ease(q[...,2],502.,553.))
        return _mix(spine,_move(world['Chest'],q),ease(q[...,2],553.,608.))
    shirt = _view(view,torso)
    legs = sorted((0,1),key=lambda i:view(pose['ankles'][i])[2])
    cut = getattr(p,'cut',None)
    pattern = cut.stocking(_pattern()[0]) if cut else _pattern()[0]
    for rank,i in enumerate(legs):
        figure_leg.draw(p,_view(view,_leg(pose,i)),SIDES[i][1],11,-195+rank*11,pattern=pattern)
    if 'name' in pose:
        import held_paper16
        held_paper16.draw(p,view,pose,_fingers)
    else:
        for i in range(2):
            front = view(pose['arms'][i,0])[2] >= view(pose['arms'][:,0].mean(0))[2] or abs(view.yaw)<10.
            _arm(p,view,pose,i,-118 if front else -179)
    cloth = cut or pattern15
    figure_shirt.draw(p,shirt,0,11,-149,cut=cloth)
    dress(p,shirt,_skirt(name,f,pose,cut))
    q = cloth.throat()[::-1]
    band = view(_mix(_move(world['Chest'],q),_move(world['Head'],q),ease(q[...,2],656.,695.)))
    edge = envelope(band)
    p.fill(15,-152,edge,p.wash(band[0].mean(0),band[-1].mean(0),
                                [(0.,'#efcdd0'),(.8,'#fff5f1'),(1.,'#fff6f2')]))
    p.ink(15,-151,edge,'#774750',1.08)
    figure_shirt.draw_collar(p,shirt,0,15,-87,fit=cloth.cape)
    _portrait(p,view,pose)


def _lens(x, name, pose):
    # Root heading is not in the FK matrices. Rotate only this one chart.
    camera = 0. if name=='Turn' else ANGLE
    yaw = (pose['s']['heading']+camera+180.)%360.-180.
    return Camera((x,FLOOR),SCALE,yaw,height=0.)


def _key(p, name, data, x, f, title):
    pose = data[f]
    view = _lens(x,name,pose)
    p.label(x-17,112,f'f {f:02d}',21,RED,'right','numeral')
    p.label(x-3,111,title,19)
    p.rule(0,(x-143,FLOOR),(x+143,FLOOR))
    _body(p,view,name,f,pose)

    # A short section of the actual tracking-camera wrist path. Mark only
    # the nearer hand so the far wrist never appears through a torso.
    i = np.argmax(view(pose['arms'][:,2])[:,2])
    trace = np.array([_lens(x,name,d)(d['arms'][i,2])[:2] for d in data[f-3:f+4]])
    tone = SIDES[i][2]
    p.ink(0,811,trace,PAPER,3.6,(.1,.85,.88,.08))
    p.ink(0,812,trace,tone,1.53,(.14,.88,.97,.26))
    joint(p,0,813,trace[3],3.,tone)

    contacts = []
    for i,(side,sign,tone) in enumerate(SIDES):
        if not pose['s']['feet'][side][-1]:
            continue
        contacts.append(side)
        foot = _leg(pose,i)(_pattern()[0][15:]*[sign,1.,1.])
        projected = view(foot)
        support = projected[...,0][foot[...,2]<foot[...,2].min()+1.]
        left,right = support.min()-3.,support.max()+3.
        p.ink(0,40,[(left,FLOOR+4),(right,FLOOR+4)],tone,3.8,(1.,))
    mark,tone = {'LR':('双足支撑',INK),'L':('左足支撑',TEAL),'R':('右足支撑',RED),
                 '':('腾空','#a16528')}[''.join(contacts)]
    if name=='Turn':
        mark += f"　{pose['s']['heading']:.0f}°"
    elif not contacts:
        low = min(_sole(pose,i)[1][2] for i in range(2))-ANKLE[2]
        mark += f'　最低点离地 {low:.1f} 格'
    p.label(x,781,mark,17,tone,'center')


@lru_cache(maxsize=1)
def _print():
    """Silhouette of the flat stocking up to the cut above the ankle."""
    return figure_leg._outline(_pattern()[0][15:])-ANKLE[:2]


def _footprint(p, centre, rotation, i, scale, planted):
    _,sign,tone = SIDES[i]
    edge = centre+scale*(_print()*[sign,1.])@rotation.T
    p.fill(0,42,edge,tone,alpha=.66 if planted else .08)
    p.ink(0,43,edge,tone,1.52,(1.,),dash=None if planted else (4.,3.))
    direction = -rotation[:,1]
    _arrow(p,centre+np.array([6.,45.])[:,None]*scale*direction,
           PAPER if planted else tone,44,1.9,5.1)


def _ranges(active):
    """Half-open intervals on the 30 Hz ruler."""
    return np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)


def _step(p, data, plant, ticks):
    # Select the complete left swing crossing this study's representative
    # keys. Keep the takeoff and landing poses as well as the free interval.
    start,end = min(_ranges(~plant[:,0]),key=lambda ab:abs(np.mean(ab)-np.mean(ticks)))
    first = start-1
    act = data[first:end+1]
    ankles,flat = [np.array([_sole(q,0)[j] for q in act]) for j in (0,1)]
    forward = -ankles[:,1]
    clearance = flat[:,2]-ANKLE[2]
    top = int(np.argmax(clearance))
    span = np.ptp(forward)+124.
    scale = min(727./span,146./(ankles[:,2].max()+23.))
    ox = 407.-scale*(.5*(forward[0]+forward[-1])+24.)
    floor = 1028.
    arc = np.column_stack([ox+forward*scale,floor-ankles[:,2]*scale])
    p.label(35,835,'左足摆动　／　侧视',20,INK,style='serif')
    p.label(779,834,f'踝迹 f {first} – {end}　　足底离地峰值 {clearance[top]:.1f} 格',16,TEAL,'right')
    p.rule(0,(35,floor),(779,floor))
    p.rule(0,(805,820),(805,1045))
    # Chronological silhouettes sampled by displacement, not equal frame
    # spacings: two near-identical heel drawings would obscure the takeoff.
    spots = np.interp(np.linspace(forward[0],forward[-1],5),forward,np.arange(len(act)))
    picks = [0,top,*np.rint(spots[2:]).astype(int)]
    for j in sorted(set(picks)):
        pose = act[j]
        rows = _leg(pose,0)(_pattern()[0][15:])
        q = arc[j]+(rows-pose['ankles'][0])[...,[1,2]]*[-scale,-scale]
        edge = figure_leg._outline(q)
        tone = INK if j in (0,len(act)-1) else TEAL
        p.fill(0,33,edge,'#eee6f0' if tone==INK else '#e2f0ef')
        p.ink(0,34,edge,tone,1.68,(.74,.93,.86,.99,.73))
        if j==top:
            bottom = edge[edge[:,1].argmax()]
            p.ink(0,38,[bottom,[bottom[0],floor]],TEAL,1.16,(1.,),dash=(3.,3.))
        else:
            p.ink(0,36,q[0],PENCIL,1.06,(.3,.86,.4))
    smooth = spline(arc,123)
    p.ink(0,39,smooth,PAPER,3.76,(.85,.92,.95,.87))
    p.ink(0,40,smooth,TEAL,1.84,(.38,.92,.93,.65))
    for j in picks:
        joint(p,0,41,arc[j],3.05,TEAL)

    # Restore travelled distance before choosing the *three* flat prints.
    # They are not samples at the three on-screen travelling-camera origins.
    hits = (first, next(j for j in range(start,end) if plant[j,1]), end)
    stamps = [_sole(data[f],i) for f,i in zip(hits,(0,1,0))]
    anchors = np.array([(-q[1],q[0]) for _,q,_,_ in stamps])
    k = 379./(np.ptp(anchors[:,0])+100.)
    p.label(833,835,'足印　／　俯视',20,INK,style='serif')
    p.label(1243,834,f'左足跨距 {np.ptp(anchors[:,0]):.0f} 格',16,PENCIL,'right')
    _arrow(p,[(849.,939.),(1223.,939.)],PENCIL,30,1.38,8.)
    for a,i in zip(anchors,(0,1,0)):
        u = 1034.+k*(a[0]-anchors[:,0].mean()-26.)
        v = 939.+k*a[1]
        _footprint(p,np.array([u,v]),np.array([[0.,-1.],[1.,0.]]),i,k,True)
        p.label(u+25.*k,1018 if i==0 else 877,'左' if i==0 else '右',15,SIDES[i][2],'center')


def _turn(p, data, ticks):
    p.label(35,835,'转步　／　俯视',20,INK,style='serif')
    p.label(1244,834,'外箭头为身体朝向　　实线承重　·　虚线抬脚　·　弧线跟随踝心',16,PENCIL,'right')
    for x,f in zip(getattr(p,'turn_centres',CENTRES),ticks):
        centre = np.array([x,950.])
        k = 1.08
        a = np.deg2rad(data[f]['s']['heading'])
        orbit = ellipse(*centre,81.,81.,96)
        p.ink(0,20,orbit,RULE,1.,(1.,),dash=(3.,4.))
        phi = np.linspace(a-.90,a-.16,41)
        sweep = centre+81.*np.stack([np.sin(phi),-np.cos(phi)],1)
        _arrow(p,sweep,INK,21,2.6,7.5)
        d = np.asarray([np.sin(a),-np.cos(a)])
        _arrow(p,centre+np.array([74.,95.])[:,None]*d,INK,22,2.1,7.)
        for i,(_,_,tone) in enumerate(SIDES):
            _,flat,turn,planted = _sole(data[f],i)
            anchor = centre+k*flat[:2]
            _footprint(p,anchor,turn[:2,:2],i,k,planted)
            trace = np.array([_sole(frame,i)[0][:2] for frame in data[f-6:f+7]])
            path = centre+k*trace
            p.ink(0,47,path,PAPER,3.8,(.16,.96,.86,.12))
            p.ink(0,48,path,tone,1.76,(.23,.9,.87,.16))
            joint(p,0,49,path[6],3.17,tone)


def _timing(p, name, plant):
    """One shared abscissa exposes both double support and true flight."""
    def X(t):
        return 115.+(1210.-115.)*np.clip(t,0.,120.)/120.
    p.rule(0,(35,1060),(1244,1060))
    p.label(35,1091,'足底承重　／　全段',18,INK,style='serif')
    p.label(1243,1091,'金色为双脚腾空' if name=='Run' else '两行重叠时，双足同时支撑',16,PENCIL,'right')
    for lo,hi in _ranges(~plant.any(1)):
        u,v = X(lo-.5),X(hi-.5)
        p.fill(0,20,[(u,1123),(v,1123),(v,1186),(u,1186)],'#f5d59b')
    for t in range(0,121,15):
        x = X(t)
        p.rule(0,(x,1120),(x,1186),RULE,1.03)
        p.label(x,1115,str(t),15,PENCIL,'center','numeral')
    for i,(_,_,tone) in enumerate(SIDES):
        y = 1138.+33.*i
        p.label(82,y+6,'左足' if i==0 else '右足',16,tone,'right')
        p.rule(0,(X(0),y),(X(120),y),'#eee9ef',10.)
        for a,b in _ranges(plant[:,i]):
            u,v = X(a-.5),X(b-.5)
            p.fill(0,21,[(u,y-5),(v,y-5),(v,y+5),(u,y+5)],tone)


def study(name, *, board=Board):
    title,ticks,labels = KEYS[name]
    pen = getattr(board,'cut',kinetic15)
    data = [pen.frame(name,f) for f in range(121)]
    plant = np.array([[d['s']['feet'][side][3] for side,_,_ in SIDES] for d in data],bool)
    p = board(PHASES)
    view = '正面定机　·　转向 360°' if name=='Turn' else f'随行侧前 {ANGLE:g}°　·　向右行进'
    p.header(f'米多岚　／　{title}',f'{name}　　{view}　　同尺原画')
    p.rule(0,(35,802),(1244,802))
    centres=getattr(p,'turn_centres',CENTRES) if name=='Turn' else CENTRES
    for x,f,label in zip(centres,ticks,labels):
        _key(p,name,data,x,f,label)
    if name=='Turn':
        _turn(p,data,ticks)
    else:
        _step(p,data,plant,ticks)
    _timing(p,name,plant)
    route = '原地换步' if name=='Turn' else f"全程 {data[-1]['s']['distance']*.002:.2f} 米"
    p.footnote('青色为左侧，红色为右侧　／　腕心短弧取前后三帧。',
               f'{route}　·　30 帧每秒　·　1 格 = 2 毫米',0)
    return p


def draw(out, *, board=Board):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    for name in KEYS:
        page = study(name,board=board)
        path = out/f'midolan_{name.lower()}.png'
        png(page.svg(),path,page.size,2.5)
        print(path,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    draw(parser.parse_args().out)
