"""One actor-space trajectory for the pose drawings, FK and spring guides.

The stride is stored relative to a tracking camera. Add [0,-distance,0] for
a planted world foot and take heading about +Z only once, at the root.
"""
import numpy as np

import motion_plan as M
import ruler14

MOVES = ('Walk','Run','Turn')
TAKES = M.CLIPS + MOVES
SIDES = ('L','R')
RIG = ('Clavicle','UpperArm','Forearm','Hand')


def stride(name, f):
    if name=='Turn':
        from turn15 import sample
    else:
        from gait15 import sample
    return sample(name,f)


def frame(name, f):
    """Return the unrotated skeleton; the turn is a global rigid motion."""
    from acting15 import upper
    from clear15 import adjust

    s=stride(name,f)
    a=adjust(name,f,s,upper(name,f,s))
    world={'Root':np.eye(4)}
    for bone,channel in zip(('Pelvis','Spine','Chest','Neck','Head'),
                            ('tilt','spine','chest','neck','head')):
        start,_,parent=M.CORE[bone]
        angles=s['tilt'] if bone=='Pelvis' else a[channel]
        move=s['p'] if bone=='Pelvis' else (0.,0.,0.)
        world[bone]=world[parent]@M.about(np.asarray(start),M.rxyz(*angles),move)

    rest=ruler14.links()[1]
    hips,ankles,knees,arms=[],[],[],[]
    for k,label in enumerate(SIDES):
        sign=1-2*k
        chain=rest*[sign,1.,1.]
        origin=np.array([10.*sign,1.,652.])
        Q,U,F,H,_,_=a['arms'][label]
        for key,anchor,rot in zip(RIG,(origin,*chain[:3]),(Q,U,F,H)):
            target=world['Chest']@M.about(anchor,rot)
            # Rotations are absolute in chest space. Translate the base
            # so every child follows its actual parent tail.
            if key!='Clavicle':
                target[:3,3]+=M.transform(last,anchor)-M.transform(target,anchor)
            world[key+'.'+label]=last=target
        arms.append([M.transform(world[j+'.'+label],p)
                     for j,p in zip(('UpperArm','Forearm','Hand','Hand'),chain)])
        hip=M.transform(world['Pelvis'],(28.*sign,6.,450.))
        ankle=np.array([20.6*sign,15.,31.5])+s['feet'][label][0]
        hips.append(hip)
        ankles.append(ankle)
        knees.append(M.leg_guide(hip,ankle,sign))
    return dict(s=s,a=a,world=world,arms=np.array(arms),hips=np.array(hips),
                knees=np.array(knees),ankles=np.array(ankles),
                eyes=M.transform(world['Head'],ruler14.portrait([0.,-27.8,724.])))


def pelvis_knees(data):
    p=data['world']['Pelvis']
    return (data['knees']-p[:3,3])@p[:3,:3]


def route(name):
    """Translation, facing and ground contacts, in exactly the bake's timebase."""
    ticks=np.arange(M.PERIOD+1)
    if name in MOVES:
        samples=[stride(name,f) for f in ticks]
        progress=np.array([s['distance'] for s in samples])
        heading=np.array([s['heading'] for s in samples])
        planted=np.array([[s['feet'][k][3] for k in SIDES] for s in samples],bool)
    else:
        progress=heading=np.zeros(len(ticks))
        planted=np.ones((len(ticks),2),bool)
        if name=='Step':
            planted[(ticks>41)&(ticks<79),0]=False
    return dict(travel=progress.tolist(),heading=heading.tolist(),plant=planted.tolist())
