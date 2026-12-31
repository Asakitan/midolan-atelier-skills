"""One orthographic reconstruction of the two user-supplied performance cels.

The character stays free to orbit. Camera, feet, rib cage and each pair of
sleeves are separate controls, in standing units, never a flattened cutout.
"""
import numpy as np

import balance16
import hold_cuff16
import carriage16
import motion_plan as M
import hymme16


CELS=('I00','I04')
FRAMES=(842,844)
VIEWS={'I00':(-4.,1.5),'I04':(-28.,-4.)}
UPPER={
    'I00':((-2.1,.9,0.),(-1.,.5,-.8),(.1,1.4,.8),(.4,.1,1.2)),
    'I04':((2.1,.3,-2.9),(-.2,4.1,-2.4),(5.8,-.3,1.8),(-6.6,17.3,2.6))
}
GAZE={'I00':((0.,0.),1.),'I04':((2.5,6.8),.11)}
# R tip inherits the sweep: 30 grids in total for the far I00 wave.
SWEEP={'I00':(-7.,-23.),'I04':(0.,0.)}


def release(name,q):
    """The two overlapping right-hand weights on the flat study."""
    from master import ease
    x,y,z=np.moveaxis(q,-1,0)
    outer=ease(-x,45.,121.)*(.15+.85*ease(y,42.,100.))
    upper=ease(z,402.,578.)-ease(z,535.,665.)
    cross=ease(z,472.,535.)
    sweep=outer*cross*upper
    tip=outer*(1.-cross)
    dx,extra=SWEEP[name]
    return (sweep+tip)*dx+tip*extra


# Absolute upper-limb angles in the chest frame, not local Euler channels.
# Offset the two wrists in depth; lips may overlap in projection only.
FOLD={
    'I00':(((0.0, 4.0, -8.0),
            (-24.2916557, -1.9220014, -7.6827081),
            (-21.380502, 25.9845499, -14.5437129),
            (-10.8488072, 16.1503569, -14.9688042)),
           ((0.0, 1.0, 7.0),
            (-22.7399896, 1.986303, 11.6261027),
            (-1.9178338, -34.997272, 6.7176029),
            (2.3430832, -25.8621017, 9.6750791))),
    'I04':(((0.0, -3.0, -6.0),
            (-20.348991, -18.801541, 3.297933),
            (-33.284948, 30.373824, -52.141978),
            (-34.21266, 29.038444, -35.33367)),
           ((0.0, 3.0, -10.0),
            (10.933565, 2.405603, -1.403649),
            (-45.977476, 6.501356, 24.273535),
            (-27.970559, -14.023295, 28.272685)))
}
# Side spread of each tier, in pelvis coordinates. Keep the lining attached
# to the upper course; the flare is strongest below the resting fingers.
SPREAD={'I00':(8.,20.,20.,12.), 'I04':(8.,12.,1.25,0.)}


def flare(name):
    support=np.zeros((3,8,3))
    sine=np.sin(np.arange(8)*np.pi/4.)
    support[:,:,0]=np.asarray(SPREAD[name][:3])[:,None]*sine
    support[-1,:,2]=SPREAD[name][3]*sine**2
    return guide(name,support)


GRIP={
    'I00':(((0.21, 0.33, 0.4, 0.455, 0.48), 0.03, 14.0),
           ((0.219, 0.34, 0.42, 0.483, 0.505), 0.025, 13.0)),
    'I04':(((0.56, 0.51, 0.62, 0.69, 0.75), 0.055, 16.5),
           ((0.65, 0.68, 0.71, 0.76, 0.78), 0.04, 16.5))
}


def arm(name,side):
    i=int(side=='R')
    sign=1.-2*i
    rest=carriage16.links(sign)[1]
    root=np.array([10.*sign,1.,652.])
    anchor=root
    transforms,placed=[],[]
    for angles,first,last in zip(FOLD[name][i],(root,*rest[:-1]),rest):
        q=M.rxyz(*angles)
        transforms.append(M.about(first,q,anchor-first))
        anchor=anchor+q@(last-first)
        placed.append(anchor)
    return transforms,np.array(placed)


def pose(name):
    stance=balance16.stance(name)
    world={'Root':np.eye(4)}
    for bone,angles in zip(('Pelvis','Spine','Chest','Neck','Head'),(stance['tilt'],*UPPER[name])):
        start,_,parent=M.CORE[bone]
        shift=stance['p'] if bone=='Pelvis' else (0.,0.,0.)
        world[bone]=world[parent]@M.about(start,M.rxyz(*angles),shift)
    arms,hips,knees,ankles,hands=[],[],[],[],{}
    for k,side in enumerate(('L','R')):
        sign=1-2*k
        transforms,points=arm(name,side)
        for part,m in zip(('Clavicle',*carriage16.NAMES),transforms):
            world[part+'.'+side]=world['Chest']@m
        arms.append([M.transform(world['Chest'],q) for q in points])
        hip=M.transform(world['Pelvis'],(28.*sign,6.,450.))
        ankle=np.array([20.6*sign,15.,31.5])+stance['feet'][side][0]
        hips.append(hip)
        ankles.append(ankle)
        knees.append(balance16.knee(name,hip,ankle,sign))
        hands[side]=GRIP[name][k]
    gaze,blink=GAZE[name]
    beat=dict(gaze=gaze,blink=blink,breath=0.,p=stance['p'],
              arms={k:h[:2] for k,h in hands.items()},
              opposition={k:h[2] for k,h in hands.items()})
    return dict(name=name,s=stance,a=beat,world=world,arms=np.array(arms),
                hips=np.array(hips),knees=np.array(knees),ankles=np.array(ankles))


def markers(name):
    p=pose(name)
    return np.concatenate([np.r_[VIEWS[name],GAZE[name][0],GAZE[name][1],hymme16.GAIN,SWEEP[name]],
        flare(name).ravel(),hold_cuff16.markers(name),*(m[:3].ravel() for m in p['world'].values()),
        *(p[k].ravel() for k in ('arms','hips','knees','ankles')),
        *(np.r_[off,pitch,yaw] for off,pitch,yaw in p['s']['feet'].values()),
        *(np.r_[curl,fan,opp] for curl,fan,opp in GRIP[name])])


def guide(name,d):
    """Guide the hem above the folded hands or the near knee on the two held poses."""
    out=d.copy()
    a=np.arange(8)*np.pi/4.
    if name=='I00':
        out[-1,:,2]+=6.*np.sin(a)**2
    elif name=='I04':
        # Free the forward curtain from the near knee. Keep the upper ring
        # still: dragging it sideways also drags the high return into the shell.
        out[1,:,0]-=4.7+6.5*np.sin(a)
        out[2,:,0]-=4.0
        out[1,:,2]-=3.
        out[-1,:,2]+=np.array([-21.5,-27.5,-19.,-10.,-5.,-4.,2.,-15.])
    return out
