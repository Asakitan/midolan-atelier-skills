"""Four 30 Hz acting studies in world sheet units. No mesh or Blender input.

Fixed-length arm transport uses the plane of elbow flexion. Pronating the
forearm carries the glove; the wrist supplies only the last few degrees.
"""
from math import atan2, cos, pi, radians, sin, sqrt

import numpy as np

from arm_plan import JOINTS
from finger_acting import gesture
from step_track import step

CLIPS = ('Idle', 'Wave', 'Peace', 'Step')
POSES = (57, 57, 62, 57)
RATE, PERIOD = 30, 120
AXES = np.eye(3)
CORE = {
    'Root': ((0,0,0),(0,0,100),None),
    'Pelvis': ((0,4,435),(0,1,505),'Root'),
    'Spine': ((0,1,505),(0,1,573),'Pelvis'),
    'Chest': ((0,1,573),(0,1,654),'Spine'),
    'Neck': ((0,1,654),(0,1,690),'Chest'),
    'Head': ((0,1,690),(0,1,797),'Neck'),
}


def unit(v):
    return v / np.linalg.norm(v)


def axis_angle(axis, angle):
    x,y,z = unit(np.asarray(axis,dtype=float))
    k = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return AXES + sin(angle)*k + (1.-cos(angle))*(k@k)


def rxyz(x=0.,y=0.,z=0.):
    return (axis_angle(AXES[2],radians(z)) @ axis_angle(AXES[1],radians(y))
            @ axis_angle(AXES[0],radians(x)))


def partial(matrix, amount):
    skew = matrix - matrix.T
    v = np.array([skew[2,1],skew[0,2],skew[1,0]])
    mag = np.linalg.norm(v)
    if mag < 1.e-10:
        return AXES
    return axis_angle(v, amount*atan2(mag,np.trace(matrix)-1.))


def basis(along,roll):
    y = unit(along)
    x = unit(np.cross(y,roll))
    return np.column_stack([x,y,np.cross(x,y)])


def about(point,rotation,move=(0.,0.,0.)):
    m=np.eye(4)
    m[:3,:3]=rotation
    m[:3,3]=np.asarray(point)+move-rotation@point
    return m


def transform(m,p):
    return m[:3,:3]@p + m[:3,3]


def ramp(x,a,b):
    u=min(1.,max(0.,(x-a)/(b-a)))
    return u*u*u*(10.+u*(-15.+6.*u))


def window(f,a,b,c,d):
    return ramp(f,a,b)*ramp(f,d,c)


def nod(f,start,peak,end):
    return window(f,start,peak,peak,end)


def eyelids(f,peak):
    # Asymmetric closure, close in three frames and reopen over five.
    return float(np.interp(f-peak,np.arange(-3,6),[0.,.26,.79,1.,.86,.49,.2,.05,0.]))


def beat(name,f):
    """Keep identical endpoints. Pelvis units are grid steps, angles degrees."""
    breath=nod(f,0,53,120)
    b=window(f,0,23,98,120)
    s=sin(2.*pi*(f-9.)/120.)*b
    p=np.array([1.65*s,.46*s,-.65*breath])
    tilt=np.array([0.,.25*s,.7*s])
    spine=np.array([-.6*breath,.26*s,-.45*s])
    chest=np.array([-.93*breath,.22*s,.3*s])
    neck=np.array([.4*breath,-.42*s,.8*s])
    head=np.array([1.3*breath,-.36*s,.64*s])
    brows=0.
    gaze=np.array([0.,0.])
    foot=np.zeros(3)
    pitch=0.
    skirt=np.array([-.37*s,0.,-.42*s])
    hair=np.array([-.42*s,.32*breath,-.31*s])
    if name=='Idle':
        glance=window(f,14,47,64,101)
        neck+=[-.9*glance,-1.15*glance,-2.36*glance]
        head+=[-2.05*glance,-2.*glance,-4.4*glance]
        gaze+=[-4.7*window(f,12,21,45,70)+2.35*window(f,66,75,86,105),1.6*glance]
        brows=eyelids(f,30)+eyelids(f,101)
        hair+=[.86*window(f,24,61,74,111),0.,.6*glance]
    elif name=='Wave':
        open_=window(f,6,36,82,113)
        wind=nod(f,0,13,28)
        beats=window(f,31,42,83,94)*sin(2*pi*(f-36.)/22.)
        p+=[6.*open_-1.2*wind,0.,-1.8*wind-.6*open_-1.7*nod(f,91,103,117)]
        tilt+=[.2*open_,.75*open_,1.9*open_]
        spine+=[.7*wind,-.72*open_,-1.0*open_]
        chest+=[.7*open_,1.35*open_,-3.2*open_]
        neck+=[.93*open_,1.8*open_,1.6*open_]
        head+=[-2.9*open_+3.7*nod(f,43,55,72),3.6*open_+.58*beats,3.25*open_]
        gaze+=[-2.*open_-3.4*nod(f,2,13,31),.7*open_]
        brows=eyelids(f,13)+eyelids(f,94)
        skirt+=[.53*open_,-.3*open_,.83*open_]
        hair+=[.86*nod(f,13,47,89)-.38*beats,.65*open_,.75*open_]
    elif name=='Peace':
        pop=window(f,9,43,84,113)
        anticipate=nod(f,0,17,33)
        spring=nod(f,35,47,61)
        lean=window(f,27,56,74,106)
        p+=[-5.2*pop,.45*pop,-1.75*anticipate-.38*pop-1.1*nod(f,91,103,118)]
        tilt+=[0.,-.55*pop,-1.6*pop]
        spine+=[1.1*anticipate,.45*lean,1.55*pop]
        chest+=[1.55*pop,-.85*lean,3.6*pop]
        neck+=[.83*pop,2.4*lean,-1.56*pop]
        head+=[1.6*lean-2.6*spring,5.9*lean-1.95*anticipate,-5.*lean]
        gaze+=[3.6*nod(f,12,23,46)+2.1*lean,-2.55*lean]
        brows=eyelids(f,21)+eyelids(f,97)
        skirt+=[-.52*pop,0.,-.83*pop]
        hair+=[-1.1*window(f,34,62,77,110),.9*pop,-.65*pop]
    elif name=='Step':
        weight=window(f,2,35,79,118)
        lift=window(f,30,56,61,88)
        dip=nod(f,21,60,96)
        p=np.array([-15.7*weight, -1.2*weight,-2.65*weight-1.6*nod(f,5,17,31)-1.8*nod(f,81,90,104)])
        tilt=np.array([.75*weight,-1.*weight,-2.1*weight])
        spine=np.array([2.1*dip,-.6*weight,1.35*weight])
        chest=np.array([4.1*dip,-.58*weight,3.8*weight])
        neck=np.array([1.85*dip,.38*weight,-1.1*weight])
        head=np.array([2.45*dip,1.45*weight,-2.3*weight])
        foot,pitch=step(f)
        gaze+=[1.9*weight,-3.3*dip]
        brows=eyelids(f,48)+eyelids(f,99)
        skirt=np.array([.51*weight,19.1*sqrt(lift)+3.7*weight,-.32*weight])
        hair=np.array([.72*weight,1.86*dip,.85*weight])
    else:
        raise ValueError(name)
    # Lead the gesture with weight, then let chest, eyes and skull arrive at
    # different instants. The quiet hand should never freeze at the hem.
    if name=='Idle':
        look=nod(f,28,60,104)
        p += [2.2*s,-1.2*look,-.52*look]
        torso=nod(f,5,40,91)-.42*nod(f,77,96,117)
        tilt[2]+=.88*torso
        chest[2]-=1.48*torso
        head+=[1.34*nod(f,67,83,105),-.95*look,.92*nod(f,83,99,119)]
        gaze[0]+=2.1*nod(f,39,53,73)
    elif name=='Wave':
        recoil=nod(f,88,104,119)
        chest+=[-1.48*nod(f,7,26,44),.82*beats,-1.28*open_]
        neck[2]+=1.15*open_
        head+=[1.46*wind+.98*recoil,-1.27*recoil,1.38*wind-1.24*beats]
        p[0]+=1.65*open_-1.42*recoil
    elif name=='Peace':
        wink=nod(f,54,67,81)
        head+=[1.83*wink,-1.05*wink,-1.14*wink]
        p[0]-=1.7*anticipate
        chest[0]-=1.8*spring
    else:
        greet=nod(f,24,55,88)
        chest+=[1.74*greet,.58*weight,1.15*greet]
        head+=[2.25*nod(f,34,61,86)-1.4*nod(f,84,101,119),-.78*greet,1.2*greet]
        gaze[1]-=2.1*greet
    return dict(p=p,tilt=tilt,spine=spine,chest=chest,neck=neck,head=head,
                blink=brows,gaze=gaze,foot=foot,pitch=pitch,skirt=skirt,hair=hair,
                breath=breath,side=s)


def lift_arm(name,f,sign,points):
    """Rotate each flexion plane, with a small wrist lag and a free palm."""
    a0,b0,c0=np.diff(points,axis=0)
    def direction(x,y,z):
        return unit(np.array([x*sign,y,z],float))
    if name=='Wave':
        peak=window(f,31,40,79,93)
        wave=sin(2*pi*(f-38)/22.)*peak
        fan=sin(2*pi*(f-40)/22.)*peak
        a=direction(.708,-.59,-.398+.042*nod(f,23,38,58))
        b=direction(.157+.205*wave,-.343,.929)
        c=direction(.14+.397*fan,-.19,.971)
        amounts=(window(f,9,38,83,113),window(f,12,39,85,112),window(f,15,42,87,111))
    else:
        spring=nod(f,33,46,65)
        a=direction(.585,-.64,-.489+.082*spring)
        b=direction(-.264+.066*spring,-.308,.897)
        c=direction(-.115+.165*spring,-.157,.977)
        amounts=(window(f,12,44,81,113),window(f,15,45,83,111),window(f,18,46,84,111))
    neutral=np.array([-1.,0.,0.])
    axis=unit(np.cross(a,b))
    u=basis(a,axis) @ basis(a0,neutral).T
    palm_axis=direction(.06,-1.,-.02)*sign
    h=basis(c,palm_axis) @ basis(c0,neutral).T
    twist=unit(.14*axis+.86*h@neutral)
    lower=basis(b,twist) @ basis(b0,neutral).T
    p,q,r=amounts
    U=partial(u,p)
    F=U@partial(u.T@lower,q)
    H=F@partial(lower.T@h,r)
    return U,F,H,p


# Elevation, protraction, elbow swivel, upper and forearm roll (degrees),
# then the world-space displacement of the wrist (drawing units).
_POLES = {
    'Wave': (-1.88, 2.52, -10.36, 8., -2., -8.76, -6.48, -3.52),
    'Peace': (-2.16, 5.18, -13.52, 5., -3., 0., 0., 0.),
}


def _transport(u, v):
    """Parallel transport: shortest swing without twisting around the limb."""
    a, b = unit(u), unit(v)
    axis = np.cross(a, b)
    if axis @ axis < 1.e-20:
        return AXES
    return axis_angle(axis, atan2(np.linalg.norm(axis), a @ b))


def _swing(sign,points,Q,U,F,H,p,controls,state):
    """Parallel-transport the elbow pole; solve the two-sphere circle at fixed reach."""
    t=p*p*(3.-2.*p)
    if not t:
        return Q,U,F,H
    rise,forward,sweep,bearing,pronate,dx,dy,dz=controls
    h=t*sign
    V=rxyz(0.,-rise*h,-forward*h)@Q
    root=np.array([10.*sign,1.,652.])
    a,b,c,_=points
    u=Q@U@(b-a)
    v=Q@F@(c-b)
    ref=u+v
    trunk=rxyz(*state['tilt'])@rxyz(*state['spine'])@rxyz(*state['chest'])
    reach=ref+(Q-V)@(a-root)+t*(trunk.T@np.array([sign*dx,dy,dz]))
    k=unit(reach)
    w=(reach@reach+u@u-v@v)/(2.*np.linalg.norm(reach))
    height=np.sqrt(u@u-w*w)
    n=unit(u-(u@ref)/(ref@ref)*ref)
    pole=axis_angle(k,radians(sweep*h))@_transport(ref,reach)@n
    x=k*w+height*pole
    y=reach-x
    # Parallel transport and suppress humeral roll at the held gesture.
    # The palm, not the shoulder silhouette, should conduct each beat.
    init=_transport(u,x)@Q@U
    stable=axis_angle(x,radians(sign*bearing))@_transport(b-a,x)
    upper=init@partial(init.T@stable,t)
    lower=axis_angle(y,radians(pronate*h))@_transport(v,y)@Q@F
    # Follow 63% of the corrected forearm on Wave to avoid clipping the
    # flared cuff. Peace retains the exact original XYZ and orientation.
    palm=Q@H
    if sign<0:  # R = Wave, L = Peace
        palm=partial(lower@(Q@F).T,.63)@palm
    return V,V.T@upper,V.T@lower,V.T@palm


def _wave_release(f,hand_axis):
    """Let the glove clear the wide return on the way up and down."""
    # Same local X as the original hand rig: Y along the palm, Z towards
    # the projected -X reference. The fingers keep their own rest curl.
    inward=unit(np.cross(hand_axis,(-1.,0.,0.)))
    lift=sum(a*cos(.5*pi*(f-peak)/width)**2
             for a,peak,width in ((26.,25,15),(15.,93,17)) if abs(f-peak)<width)
    return axis_angle(inward,radians(lift))


def arms(name,f,side,beat_):
    sign=1 if side=='L' else -1
    points=JOINTS*[sign,1.,1.]
    a,b,c,d=points
    active=(name=='Wave' and side=='R') or (name=='Peace' and side=='L')
    breath,s=beat_['breath'],beat_['side']
    free=.58*breath+.19*s*sign
    curls=np.array([.12,.07,.11,.15,.21])*free
    spread=0.
    if active:
        U,F,H,p=lift_arm(name,f,sign,points)
        # Shoulder leads the elbow up; on the return the clavicle trails.
        leading=window(f,6 if name=='Wave' else 9,28,89,116)
        Q=rxyz(0.,-sign*(2.3*p+2.8*leading),-sign*(1.5*p+2.2*leading))
        Q,U,F,H=_swing(sign,points,Q,U,F,H,p,_POLES[name],beat_)
        if name=='Wave':
            H=H@_wave_release(f,d-c)
            spread=window(f,20,42,82,105)*.79
            curls+=window(f,6,17,19,36)*np.array([.14,.17,.2,.24,.28])
            curls+=window(f,87,95,96,115)*np.array([.15,.14,.16,.2,.23])
        else:
            spread=window(f,30,49,81,102)
            close=window(f,9,29,89,113)
            two=window(f,32,40,90,99)
            curls=np.array([.73*close,.48*(close-two),.55*(close-two),.94*close,.98*close])
            curls=np.maximum(0.,curls)
    else:
        support=window(f,6,35,80,115) if name!='Idle' else 0.
        stride=window(f,17,51,68,107) if name=='Step' else 0.
        wave=nod(f,11,20,32) if name=='Wave' else 0.
        free_x=.98*s+.52*sign*breath
        breathe=nod(f,5,57,119)
        Q=rxyz(0.,-sign*(1.1*breathe+.42*s),sign*.74*breathe)
        U=rxyz(free_x+(.7 if sign<0 else -.35)*support-5.*stride,
               -sign*(1.35*breath+2.2*support+5.6*stride),-1.05*s)
        F=U@rxyz(-1.62*breath-1.6*support-3.2*wave-(17. if sign<0 else 7.)*stride,
                 .49*s,0.)
        H=F@rxyz(.98*breath,sign*.8*support,sign*(3.*support+1.4*s))
        if name=='Step':
            # Step on the left, soften the right arm in a shallow forward
            # arc. The other hand floats out in counterbalance.
            receive=window(f,23,53,65,100)
            trail=window(f,30,59,68,106)
            U=rxyz(free_x-(12. if sign<0 else 4.)*stride,
                   -sign*(1.1*breath+3.*support+(5. if sign<0 else 8.)*stride),
                   -1.15*s)
            F=U@rxyz(-(31. if sign<0 else 8.)*receive,
                     .52*s,sign*(10. if sign<0 else 6.)*receive)
            H=F@rxyz(6.*trail,-sign*4.5*trail,sign*(12.*trail+1.8*s))
        else:
            drifting=sin(2*pi*(f-(21 if sign>0 else 8))/120.)*window(f,0,28,102,120)
            H=H@rxyz(.84*drifting,-1.15*drifting,4.2*sign*drifting)
        curls+=np.array([.08,.04,.09,.12,.15])*support
    shoulder=np.array([10.*sign,1.,652.])
    clav=about(shoulder,Q)
    upper=clav@about(a,U)
    forearm=upper@about(b,U.T@F)
    hand=forearm@about(c,F.T@H)
    return (clav,upper,forearm,hand),curls,spread


def key(name,f):
    beat_=beat(name,f)
    world={'Root':np.eye(4)}
    for bone,channel in zip(('Pelvis','Spine','Chest','Neck','Head'),
                            ('tilt','spine','chest','neck','head')):
        start,_,parent=CORE[bone]
        shift=beat_['p'] if bone=='Pelvis' else (0.,0.,0.)
        world[bone]=world[parent]@about(np.array(start),rxyz(*beat_[channel]),shift)
    hands={}
    for sign,side in [(1,'L'),(-1,'R')]:
        chain,curls,fan=arms(name,f,side,beat_)
        for bone,m in zip(('Clavicle','UpperArm','Forearm','Hand'),chain):
            world[bone+'.'+side]=world['Chest']@m
        hands[side]=gesture(name,f,side,curls,fan)
    return world,beat_,hands


def leg_guide(hip,ankle,sign):
    """Exact two-link side lengths; the middle guide projects towards the toe."""
    lengths=[np.linalg.norm(v) for v in ((-3.,-12.,-215.),(-4.4,21.,-203.5))]
    r=np.linalg.norm(ankle-hip)
    u=(ankle-hip)/r
    x=(r*r+lengths[0]**2-lengths[1]**2)/(2.*r)
    rest=unit(np.array([-7.4*sign,9.,-418.5]))
    mid=np.array([-3.*sign,-12.,-215.])
    axis=np.cross(rest,u)
    near=unit(mid-(rest@mid)*rest)
    # Carry the knee pole with the hip-to-ankle swing; do not aim at a screen pixel.
    near+=np.cross(axis,near)+np.cross(axis,np.cross(axis,near))/(1.+rest@u)
    return hip+x*u+sqrt(max(0.,lengths[0]**2-x*x))*near


def frames():
    result=[]
    for name,f in zip(CLIPS,POSES):
        world,motion,_=key(name,f)
        joints={n:transform(world[n],CORE[n][0]) for n in ('Pelvis','Chest','Neck')}
        joints['Head']=transform(world['Head'],CORE['Head'][1])
        for sign,side in [(1,'L'),(-1,'R')]:
            for tag,bone,p in zip(('Shoulder','Elbow','Wrist','Palm'),
                                 ('UpperArm','Forearm','Hand','Hand'),JOINTS*[sign,1.,1.]):
                joints[tag+'.'+side]=transform(world[bone+'.'+side],p)
            hip=transform(world['Pelvis'],(28.*sign,6.,450.))
            ankle=np.array([20.6*sign,15.,31.5])
            if sign>0:
                ankle+=motion['foot']
            joints['Hip.'+side]=hip
            joints['Knee.'+side]=leg_guide(hip,ankle,sign)
            joints['Ankle.'+side]=ankle
        result.append(dict(name=name,joints={k:v.tolist() for k,v in joints.items()}))
    return result
