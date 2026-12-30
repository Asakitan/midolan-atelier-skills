"""Fitting sheet from the standing pen curves. No renders or model inputs."""
import argparse
from pathlib import Path

import cv2
import numpy as np

import arm_plan
import drape14
import foot_fit14
import hand_fit14
import ruler14
from figure import Board, PHASES
from figure_camera import Camera
from figure_details import Inset
from figure_leg import _outline
from figure_structure import INK, RED, TEAL, PENCIL, GUIDE, joint
from foot_plan import ANKLE_CUT, _TUCKS, rails
from hand_form import WRIST, digit_plan, digit_sections
from master import ellipse, spline, ease
from profile_ink import envelope
from proportions import shape
from paper import png

DARK, WHITE, FOLD = '#302936', '#fffdfc', '#d4c3d9'
OLD, NOW = '#c96066', TEAL
K = 1.21


def _dash(p,q,z=40):
    p.ink(0,z,q,OLD,1.5,(1.,),dash=(5.,3.6),alpha=.91)


def _prior(p,path,outline):
    """Only mark departures larger than the pen, not a red duplicate contour."""
    dist = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    arc = np.arange(0.,dist[-1],.88)
    q = np.column_stack([np.interp(arc,dist,c) for c in path.T])
    ring = outline.astype('f')
    changed = np.array([abs(cv2.pointPolygonTest(ring,tuple(v),True))>1.64 for v in q])
    for run in np.split(np.arange(len(q)),np.flatnonzero(np.diff(changed))+1):
        if len(run)>8 and changed[run[0]]:
            _dash(p,q[run])


def _dimension(p,a,b,tone):
    p.ink(0,51,[a,b],tone,1.24,(1.,))
    for pt in (a,b):
        p.ink(0,51,[pt-[0.,5.],pt+[0.,5.]],tone,1.74,(1.,))


def _station(rows,y):
    # Intersect both families of pen curves with the same Y plane.
    a = np.concatenate((rows[:-1],rows))
    b = np.concatenate((rows[1:],np.roll(rows,-1,axis=1)))
    hit = (a[...,1]>y)!=(b[...,1]>y)
    a,b = a[hit],b[hit]
    q = a+(b-a)*((y-a[:,1])/(b[:,1]-a[:,1]))[:,None]
    x = q[q[:,2]<=20.,0]
    return np.array([x.min(),x.max()])


def _feet(p,legs):
    base = legs[legs[...,2].mean(1)<=ANKLE_CUT+.01]
    heel,tip = base[...,1].max(),base[...,1].min()
    length = heel-tip
    y = heel-.70*length
    k = 4.12
    p.label(190,696,'04',20,RED,'right','numeral')
    p.label(207,697,'前掌　／　足长七成处横截',19,INK)
    for i,rows in enumerate((base,foot_fit14.reshape(ruler14.calves(base)))):
        cx = 184.+295*i
        tone = NOW if i else OLD
        def view(q):
            return (np.array(q)[...,:2]-[18.8,heel])*[k,-k]+[cx,754.]
        line = _outline(view(rows))
        mask = p.clip(line)
        dye = p.wash((cx,750),(cx,1115),[(0.,'#dbc8df'),(.37,WHITE),(.79,'#fff9f6'),
                                         (.94,'#f5e4ec'),(1.,'#cfb8ce')])
        p.fill(0,1,line,dye)
        for s in (-1,1):
            edge = view(rows[:,s*rows.shape[1]//4])
            weight = np.sin(np.linspace(0.,np.pi,len(edge)))[:,None]**.75
            shadow = np.vstack([edge,(edge+weight*[-s*12.,-2.])[::-1]])
            p.fill(0,2,shadow,FOLD,clip=mask,alpha=.47)
        ankle = view(rows[0])
        p.fill(0,3,ankle,'#f0e9f0')
        p.ink(0,4,ankle,PENCIL,1.14,(1.,),dash=(4.,3.))
        p.label(cx,827,'踝截面',14,PENCIL,'center')
        for q,w,force in _TUCKS:
            j = round(np.arcsin(q)*rows.shape[1]/(2.*np.pi))
            curve = view(rows[-6:,j])
            p.ink(0,4,curve,'#b48799',2.47,(0.,.4,.86,.27),alpha=.68*force,clip=mask)
            p.ink(0,4,curve-[3.,0.],WHITE,2.35,(.05,.92,.44,.03),clip=mask)
        p.ink(0,5,line,DARK,2.1,(.71,.92,.82,1.,.74))
        if i:
            _prior(p,_outline(view(base)),line)
        a,b = _station(rows,y)
        _dimension(p,*view([[a,y],[b,y]]),tone)
        p.label(cx,735,'修形' if i else '原形',16,tone,'center')
        p.label(cx,1149,f'{b-a:.2f} 格',20,tone,'center')
    p.label(330,1185,f'足长 {length:.2f} 格　·　从后跟向前量，取离地 20 格内的横宽',16,PENCIL,'center')


def _mounted(points):
    q = arm_plan.mount_hand(points.reshape(-1,3),WRIST)
    return shape(np.asarray(q),'Hands').reshape(points.shape)


def _glove(fitted):
    plan = digit_plan()
    axes = _mounted(np.vstack([plan.thumb[None],plan.joints]))
    new = hand_fit14.fitted_axes(axes) if fitted else axes
    band = np.array(WRIST,dtype=float)
    angle = np.arange(48)*np.pi/24.
    unit = np.stack([np.sin(angle),-np.cos(angle)],-1)
    glove = np.repeat(band[:,None,[1,2,0]],len(angle),axis=1)
    glove[...,:2] += band[:,None,3:]*np.sign(unit)*np.abs(unit)**(2./2.35)
    palm = _mounted(glove)
    if fitted:
        # Transfer the same radial, dorsal and thenar changes as the cutting
        # pattern, but on the much denser section curves of the paper study.
        frame = hand_fit14._frame(axes)[:2]
        centre = .5*(palm[:,0]+palm[:,24])
        offsets = (palm-centre[:,None])@frame.T
        factors = np.column_stack([hand_fit14.PALM_DEPTH,hand_fit14.PALM_WIDTH])
        u,n = -np.cos(angle),np.sin(angle)
        pad = (.51*np.exp(-((u-.06)/.36)**2)-.87*np.exp(-((u+.66)/.38)**2)
               -.57*np.exp(-((u-.68)/.38)**2))
        delta = offsets*(factors[:,None]-1.)
        support = np.array([0.,0.,0.,0.,.05,.44,.91,1.,.68])
        delta[...,0] += support[:,None]*(.44*np.maximum(n,0.)**1.6+np.maximum(-n,0.)*pad)
        palm += delta@frame
    palm = palm[2:]
    rays = []
    stations = []
    for i,(joints,radius) in enumerate(zip([plan.thumb,*plan.joints],[plan.thumb_radius,*plan.radii])):
        # The first thumb link is a buried opposition bridge, not an exposed
        # cylinder. Offset 15 on this ruler is the actual first loft at t=.50.
        t = np.linspace(0.,3.,91)[15 if i==0 else 0:]
        # Sample the pad by angle, like the final three stations in hand_form.
        # Uniform axial spacing leaves a small triangular point at the pole.
        t[-11:] = 2.64+.36*np.sin(np.linspace(0.,.5*np.pi,11))
        stations.append(t)
        _,ring = digit_sections(joints,radius,(i-1)%5,t,count=32)
        ring = _mounted(ring)
        if fitted:
            # The fitted section turns with its phalanx. Rotate the pen
            # offsets about the two opposite supports, not the paper origin.
            before,a = hand_fit14._path(axes[i],t)
            after,b = hand_fit14._path(new[i],t)
            centre = .5*(ring[:,0]+ring[:,16])
            radial = (ring-centre[:,None])*hand_fit14.radius_scale(i,t)[:,None,None]
            pad = np.interp(t,[0.,.55,1.,1.48,2.,2.50,2.85,3.],[0.,.12,0.,.13,0.,.17,.07,0.])
            inward = ring[:,24]-ring[:,8]
            inward /= np.linalg.norm(inward,axis=1,keepdims=True).clip(1.e-8)
            volar = np.maximum(0.,-np.sin(np.arange(32)*np.pi/16.))
            radial += (pad[:,None]*volar)[...,None]*inward[:,None]
            axis = np.cross(a,b)[:,None]
            turn = np.cross(axis,radial)
            radial += turn+np.cross(axis,turn)/(1.+np.sum(a*b,1))[:,None,None]
            ring = (centre+after-before)[:,None]+radial
        rays.append(ring)
    if fitted:
        import grace
        centre = np.array(arm_plan.PALM)
        seated = hand_fit14.warp(new,new,centre)
        palm = grace.warp(hand_fit14.warp(palm,new,centre),seated)
        rays = [grace.warp(hand_fit14.warp(r,new,centre),seated,j,stations[j])
                for j,r in enumerate(rays)]
        new = grace.refine_axes(seated)
    return palm,rays,new


def _support(q,along=False):
    """Two open flanks, sampled along the projected normal of each section."""
    from figure_hand import _support as sides
    mid = q.mean(1)
    if not along:
        mid[:,0] = mid[0,0]  # measure palm breadth horizontally
    left,right,_ = sides(q,mid)
    if not along:
        return left[:,:2],right[:,:2]
    # Fair the sampled pen coordinates by less than a stroke half-width.
    # Keep both the first attachment and the polar angle samples exact.
    t = np.arange(len(q))
    w = ease(t,1.,6.)*ease(t,len(q)-11.,len(q)-19.)
    def fair(side):
        v = side[:,:2]
        soft = cv2.GaussianBlur(v,(1,15),0,sigmaY=3.4)
        return v+w[:,None]*(soft-v)
    return fair(left),fair(right)


def _palm_line(knots,flank):
    """Join the wrist to the first free tangent, not to a closed ring cap."""
    from master import _slopes, interpolate
    # In this dorsal view screen height is monotone through the palm.
    table = np.vstack([knots,flank[:2]])[:,::-1]
    y = np.linspace(table[0,0],table[-2,0],83)
    x = interpolate(y,table,_slopes(table))[:,0]
    arc = np.column_stack([x,y])
    return np.vstack([arc,flank[1:]]),arc


def _web(a,b,depth):
    # Turn both tangents over one rounded web. There is no horizontal
    # closing line or hard notch where two neighbouring finger roots meet.
    t = np.linspace(0.,1.,23)[:,None]
    slope = lambda q:(q[3]-q[0])/(q[3,1]-q[0,1])
    h = min(a[0,1],b[0,1])-depth
    p = a[0]-slope(a)*(a[0,1]-h)
    q = b[0]-slope(b)*(b[0,1]-h)
    return (1.-t)**3*a[0]+3.*t*(1.-t)*((1.-t)*p+t*q)+t**3*b[0]


def _silhouette(palm,flanks,axes):
    left,right = _support(palm)
    # One travelling contour: wrist, thenar pad, thumb, webs, little edge.
    radial,thumb = _palm_line(left[:4],flanks[0][0][13:])
    ulnar,little = _palm_line(right,flanks[-1][1][16:])
    # Turn over the two corners of the wrist cut; close on the straight.
    centre = .5*(radial[0]+ulnar[0])
    def turn(side):
        t = np.linspace(0.,1.,10)[:,None]
        a,b,c = .91*side[0]+.09*centre,side[0],side[2]
        return (1.-t)**2*a+2.*t*(1.-t)*b+t**2*c
    paths = [[centre],turn(radial),radial[3:]]
    slip = None
    for i in range(4):
        a,b = flanks[i][1],flanks[i+1][0]
        if i==0:
            # The original thumb passes behind the index. Do not open a
            # fictitious gap or draw its hidden return through that finger.
            y = np.linspace(b[0,1],a[-1,1],121)
            gap = np.interp(y,b[:,1],b[:,0])-np.interp(y,a[:,1],a[:,0])
            hidden = np.flatnonzero(gap<0.)
            if len(hidden):
                k = hidden[-1]
                start = np.interp(0.,gap[k:k+2],y[k:k+2])
                seam = np.array([np.interp(start,b[:,1],b[:,0]),start])
                slip = np.vstack([b[b[:,1]<start],seam])
                paths.extend([a[a[:,1]>start][::-1],[seam],b[b[:,1]>start]])
                continue
            a,b = a[38:],b[6:]
            arch = _web(a,b,.62*(a[0,1]-axes[0,1,1]))
        else:
            cut = max(a[0,1],b[0,1])+10.
            a,b = a[a[:,1]>=cut],b[b[:,1]>=cut]
            arch = _web(a,b,10.)
        paths.extend([a[::-1],arch,b])
    paths.extend([ulnar[:2:-1],turn(ulnar)[::-1],[centre]])
    q = np.vstack(paths)
    q = q[np.r_[True,np.linalg.norm(np.diff(q,axis=0),axis=1)>.04]]
    return q,slip,(thumb,little)


def _hands(p):
    p.label(795,696,'05',20,RED,'right','numeral')
    p.label(812,697,'掌弓　／　虎口与五指收锋',19,INK)
    view = Camera((0.,0.),4.58,-76.,height=arm_plan.WRIST_Z)
    anchor = view(arm_plan.WRIST)
    centres = (803.,1094.)
    lengths = []
    for i,x in enumerate(centres):
        def project(points):
            return view(points)-anchor+[x,772.,0.]
        palm,rays,joints = _glove(i)
        # WRIST[4], volar support: the crease proxy, not the rig pivot.
        # This is the hanging chord, not AIST L02 with the fingers extended.
        lengths.append(np.linalg.norm(joints[2,-1]-palm[2,36]))
        axes = project(joints)
        flanks = [_support(project(r),True) for r in rays]
        outline,slip,rails = _silhouette(project(palm),flanks,axes)
        mask = p.clip(outline)
        shade = p.wash([x,752],[x,1110],[(0.,'#ccb8d1'),(.28,'#e9dce8'),
                                        (.49,'#f4eaf0'),(.57,WHITE),(1.,'#fff8fa')])
        p.fill(0,1,outline,shade)
        # The thenar turn is a pressure accent inside the mitten, not a
        # second perimeter. It stops before the thumb-index cleft.
        if i:
            q = axes[0,:,:2]
            pad = spline([q[0]+[11.,-15.],q[0]+[22.,6.],q[1]+[31.,0.],q[1]+[21.,14.]])
            p.ink(0,2,pad,'#bc9eb7',16.,(.0,.81,.53,.0),alpha=.39,clip=mask)
            p.ink(0,2,pad+[3.,0.],PENCIL,1.65,(.0,.83,.48,.0),clip=mask)
        for j,(left,right) in enumerate(flanks):
            q = axes[j,:,:2]
            if i:
                # On the closing side of a joint, taper to a comma rather
                # than scoring straight across the entire finger.
                start = 36 if j==0 else 7
                t = np.linspace(0.,1.,len(right)-start)
                weight = np.sin(np.pi*t)**.78*(.13+.12*t)
                edge = right[start:]+(left-right)[start:]*weight[:,None]
                p.fill(0,2,np.vstack([right[start:],edge[::-1]]),FOLD,alpha=.64,clip=mask)
                if j:
                    centre = .5*(left[0]+right[0])
                    across = right[0]-left[0]
                    height = np.array([-across[1],across[0]])
                    arc = spline([centre-.24*across-.25*height,centre-.19*across-.33*height,
                                  centre+.04*across-.35*height])
                    p.ink(0,3,arc,'#ad8fa5',1.16,(.03,.73,.47,.0),alpha=.83,clip=mask)
                for knuckle in ((45,) if j==0 else (30,60)):
                    a,b = left[knuckle],right[knuckle]
                    tangent = b-a
                    down = np.array([-tangent[1],tangent[0]])
                    fold = spline([a+.18*tangent,a+.39*tangent+.069*down,a+.67*tangent])
                    p.ink(0,3,fold,'#997788',1.52,(.0,.82,.0),clip=mask)
            else:
                p.ink(0,5,q,TEAL,1.22,(.31,.9,.96,.63),clip=mask)
                for c in q[1:3]:
                    joint(p,0,6,c,2.8,TEAL)
        if slip is not None:
            p.ink(0,3,slip,DARK,1.78,(.05,.62,.96,.89))
        if i:
            # The overlay only compares the palm. Old finger paths would
            # cross the new web spaces and look like extra cuts in the cloth.
            for flank in previous:
                _prior(p,flank+[x-centres[0],0.],outline)
        else:
            previous = [a[a[:,1]<axes[0,1,1]] for a in rails]
            p.ink(0,4,axes[1:,0],TEAL,1.35,(1.,),dash=(5.,3.))
            for ring in palm[::2]:
                p.ink(0,5,project(ring),TEAL,1.32,(.12,.84,.61,.0),clip=mask,alpha=.83)
        y = outline[:,1]
        width = .97-.27*ease(y,axes[2,0,1]-5.,axes[2,1,1])
        width += .16*ease(y,axes[2,1,1],axes[2,2,1])
        for a,b in zip(flanks[1:-1],flanks[2:]):
            high = max(a[1][0,1],b[0][0,1])
            centre = .5*(np.interp(high,a[1][:,1],a[1][:,0])+np.interp(high,b[0][:,1],b[0][:,0]))
            width *= 1.-.4*np.exp(-((outline[:,0]-centre)/6.)**2-((y-high-4.)/22.)**2)
        p.ink(0,6,outline,DARK,2.12,width)
        p.label(x,735,'修形' if i else '原形与关节',16,NOW if i else OLD,'center')
    p.label(945,1149,'腕缘过渡　·　鱼际与拇指连成一弧',19,TEAL,'center')
    p.label(945,1185,f'静垂时腕褶至中指尖　·　直距 {lengths[0]:.1f} → {lengths[1]:.1f} 格',16,PENCIL,'center')


def _near(q):
    """From left support to right support along the actual facing arc."""
    x = q[:,0]
    i,j = x.argmin(),x.argmax()
    return q[np.arange(i,j+(len(q) if j<i else 0)+1)%len(q),:2]


def _pleats(p,q,view,mask):
    # Clip each pressure plane to its own front meridian range. The taper is
    # measured on the dress pattern; no row of straight vertical gloss bars.
    n = q.shape[1]
    t = drape14.T[5:drape14.HEM+1]
    rows = q[5:drape14.HEM+1,:,:2]
    centre = -np.radians(view.yaw)
    def stroke(phase):
        u = phase/10.
        for _ in range(7):
            u += (phase-drape14.fold(u,t))/10.
        u = np.clip(u,centre-np.pi/2.,centre+np.pi/2.)*n/(2*np.pi)
        a = np.floor(u).astype(int)
        at = np.arange(len(a))
        path = rows[at,a%n]+(rows[at,(a+1)%n]-rows[at,a%n])*(u-a)[:,None]
        return spline(path,84)
    for j in range(-6,8):
        phase = np.full_like(t,j*np.pi)
        mid = stroke(phase)
        hollow = j%2
        half = (.23+.70*t if hollow else .33+.94*t)
        half *= 1.+.18*np.cos(j*1.6+t*3.3)
        a,b = stroke(phase-half),stroke(phase+half)
        if np.linalg.norm(a[-1]-b[-1])<1.:
            continue
        tone = '#15121a' if hollow else '#5a5358'
        dye = p.wash(mid[0],mid[-1],[(0.,tone,0.),(.44,tone,.52),
                    (.81,tone,.92),(.99,tone,.42)])
        strength = .78 if hollow else .60+.29*np.cos(1.38*j)
        p.fill(0,11,np.vstack([a,b[::-1]]),dye,clip=mask,alpha=strength)
        if hollow:
            p.ink(0,12,mid[17:78],'#171519',1.18,(.0,.78,.41,.0),clip=mask)
        else:
            p.ink(0,12,a[37:74],'#a1959c',2.4,(.0,.58,.49,.0),alpha=.46,clip=mask)


def _skirt(p,x,old,new,legs,tilt):
    view = Camera((x,335.),K,-12. if tilt else 0.,tilt,height=415.)
    q = view(new)
    front = [_near(a) for a in q]
    left,right = [np.array([row[j] for row in front]) for j in (0,-1)]
    hem = drape14.HEM
    lip = front[hem]
    # The back hem and lining are behind the calves. The facing leaf returns
    # to its own lower edge; never take a hull through the interior opening.
    lining = q[hem,:,:2]
    p.fill(0,-12,lining,'#211b27')
    p.ink(0,-11,np.vstack([lining,lining[0]]),DARK,1.89,(1.,))
    inside = p.wash(lining.min(0),lining.max(0),[(0.,'#1f1a25'),(.46,'#39323c'),(1.,'#201c28')])
    p.fill(0,-10,q[17,:,:2],inside,clip=p.clip(lining))
    p.ink(0,-9,np.vstack([q[17,:,:2],q[17,:1,:2]]),'#6d6072',1.34,(.54,.97,.82,.68))
    for side in (-1,1):
        leg = _outline(view(legs[:9]*[side,1.,1.]))
        fabric = p.wash((x,435),(x,582),[(0.,'#aa91ae'),(.5,'#decedd'),(1.,'#fff8fc')])
        p.fill(0,-8,leg,fabric)
        p.ink(0,-7,leg,INK,1.19,(1.,))
    edge = np.vstack([spline(left[5:hem+1],74),lip[1:-1],
                      spline(right[5:hem+1][::-1],74)])
    cloth = np.vstack([front[5],edge[::-1]])
    mask = p.clip(cloth)
    p.fill(0,10,cloth,p.wash((x,190),(x,558),[(0.,'#201c26'),(.38,'#353035'),(1.,'#25212a')]))
    _pleats(p,q,view,mask)
    p.ink(0,13,edge,'#211a24',1.95,(.94,.78,1.,.78,.94))
    p.ink(0,14,front[15],'#8e808d',1.52,(.05,.9,.54,.8,.09),alpha=.78,clip=mask)
    belt = np.vstack([front[1],right[2:5],front[5][::-1],left[4:0:-1]])
    p.fill(0,16,belt,p.wash(left[3],right[3],[(0.,'#19161d'),(.65,'#3c353f'),(1.,'#201b26')]))
    p.ink(0,17,belt,'#1c1820',1.7,(.72,.97,.82,1.,.72))
    p.ink(0,17,front[4],'#b7a4ad',1.26,(.14,.97,.85,.18))
    for c in (-6,6):
        for t in (.27,.68):
            pt = (1.-t)*q[2,c,:2]+t*q[4,c,:2]
            p.fill(0,18,ellipse(*pt,3.36,3.57,24),'#1c1721')
            p.ink(0,19,ellipse(*pt,2.2,2.4,24),'#cdbfc9',1.16,(1.,))
    if not tilt:
        former = [_near(a) for a in view(old)]
        for j in (0,-1):
            _dash(p,spline([row[j] for row in former[5:19]],107))
        _dash(p,former[18])


def _section(p,old,new):
    # True centre-front sagittal cut at the same standing heights. Measure
    # the inward run along Y, not cloth thickness or the length of the seam.
    view = Camera((658.,503.),4*K,90.,height=old[18,0,2])
    front = view(new[:,0])[:,:2]
    prior = view(old[:,0])[:,:2]
    hem = drape14.HEM
    clip = Inset(p,845,143,1235,533)
    for z in (250.,270.,290.,310.):
        y = view([0,0,z])[1]
        p.rule(0,(893.,y),(1228.,y),'#ded7df',1.,(4.,5.))
        p.label(874,y+5,f'{z:g}',14,PENCIL,'right','numeral')
    outer = spline(front[10:hem+1],97)
    inner = front[hem+1:]
    clip.fill(0,10,np.vstack([outer,inner]),'#eae5ee')
    clip.ink(0,12,outer,DARK,3.34,(.82,1.,.86))
    clip.ink(0,13,front[hem:],TEAL,2.2,(1.,))
    _dash(clip,spline(prior[10:19],133))
    for path,name,y,tone in ((outer,'外幅',243.,DARK),(inner[::-1],'暗衬',357.,TEAL)):
        a = np.interp(y,path[:,1],path[:,0])
        p.ink(0,60,[(974.,y),(a,y)],tone,1.08,(.75,.83,.31))
        joint(p,0,61,(a,y),3.4,tone)
        p.label(965,y+5,name,16,tone,'right')
    joint(p,0,55,prior[18],3.6,OLD)
    joint(p,0,55,front[hem],3.6,DARK)
    inward = old[18,0,1]-old[6:19,0,1].min()
    turn = new[hem+1,0,1]-new[hem,0,1]
    p.label(1042,556,f'旧边内收 {inward:.2f} 格',17,OLD,'center')
    p.label(1042,587,f'新边折入 {turn:.2f} 格',19,TEAL,'center')


def _sheet():
    page = Board(PHASES)
    page.header('米多岚　／　衣摆与手足修形','站姿原画　·　新旧同尺　　红虚线标出原形')
    old,new = drape14.original(),drape14.design()
    legs = rails()
    for x in (436.,830.):
        page.rule(0,(x,94),(x,620))
    page.rule(0,(35,645),(1244,645))
    page.rule(0,(640,666),(640,1185))
    page.caption(143,1,'平视　／　短腰封与弧摆')
    page.caption(531,2,'仰视　／　薄边与暗衬')
    page.caption(942,3,'前中纵剖　／　放大四倍')
    for x,tilt in ((230.,0.),(630.,-16.)):
        _skirt(Inset(page,x-189,121,x+189,584),x,old,new,ruler14.calves(legs),tilt)
    width = [np.ptp(q[6:,:,0]) for q in (old,new)]
    page.label(230,613,f'最大横宽　{width[0]:.2f} → {width[1]:.2f} 格',17,TEAL,'center')
    page.label(630,613,'仰角 16°　·　前摆自然落下',17,TEAL,'center')
    _section(page,old,new)
    _feet(page,legs)
    _hands(page)
    page.footnote('原画设计线　／　红色为原形，青色为新折线与量尺，非实模测量。','站姿设定格　·　1 格 = 2 毫米',0)
    return page


def draw(out):
    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    page = _sheet()
    png(page.svg(),out,page.size,3.)
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    print(draw(parser.parse_args().out))
