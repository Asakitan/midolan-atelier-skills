"""Named orthographic windows in geometry units, independent of auto-fit or posing."""
import numpy as np


def poses():
    """A yaw/pitch pair is movement of the head relative to the camera, degrees."""
    yield 'front',1,0,0,0
    yield 'near',1,-38,-6,3
    yield 'left',1,-90,0,0
    yield 'right',1,90,0,0
    yield 'back',1,180,0,0
    for angle in (30,45,60):
        for s in (-1,1):
            yield f'yaw{angle*s:+d}',1,s*angle,0,0
    yield 'above',1,0,21,0
    yield 'below',1,0,-21,0
    yield 'tilt',1,29,13,-12
    for name,frame in (('face',1),('half',7),('wink',9),('gaze',18),('turn',26),
                       ('shut',31),('open',35),('wink-R',43),('aim-L',55),('aim-R',67),
                       ('aim-up',79),('aim-down',91)):
        yield name,frame,0,0,0


def closure(f,name,settle=0.):
    """An optional brief, measured expression during neutral gaze."""
    if not 0.<=settle<.25:
        raise ValueError('This transition may only use the first corrective interval')
    return max(0.,1.-abs(f-31)/4,1.-abs(f-(9 if name=='L' else 43))/4,
               np.interp(f,[47,49,52],[0.,settle,0.]))


def windows(*,full=False,diagonals=None,settle=0.):
    for name,frame,yaw,pitch,roll in poses():
        close = name=='face' or frame>1
        yield dict(name=name,clip=0,t=frame/24,yaw=yaw,pitch=pitch,roll=roll,
                   anchor=[0.,1.,47.] if close else [0.,-17. if full else -26.,0.],
                   span=147. if close else (361. if full else 327.),
                   size=[1100,580] if close else [920,1000])
    if settle:
        yield dict(name='soft',clip=0,t=49/24,yaw=0,pitch=0,roll=0,
                   anchor=[0.,1.,47.],span=147.,size=[1100,580])
        yield dict(name='soft-front',clip=0,t=49/24,yaw=0,pitch=0,roll=0,
                   anchor=[0.,-17.,0.],span=361.,size=[920,1000])
    if diagonals:
        for key,f in (('diagonal-L',52),('diagonal-R',70)):
            yield dict(name=key,clip=0,t=f/24,yaw=0,pitch=0,roll=0,
                       anchor=[0.,1.,47.],span=147.,size=[1100,580])
    if full:
        for name,yaw in [('stand',0),('near',-36),('profile',-90),('back',180),('right',90)]:
            yield dict(name='figure-'+name,clip=0,t=1/24,yaw=yaw,pitch=0,roll=0,
                       anchor=[0.,-497.,0.],span=1384.,size=[800,1680])


def targets(f,diagonals=None):
    """Extra enrolled stops lie BETWEEN the neutral and horizontal holds.

    Keep all original stop times, including the independent vertical sweep.
    This choice of knots belongs to the example clip, not the eye solver.
    """
    if diagonals and 49<=f<=73:
        left,right=np.asarray(diagonals['52'],float),np.asarray(diagonals['70'],float)
        if (np.shape([left,right])!=(2,2) or not np.isfinite([left,right]).all() or
                np.any(np.abs([left,right])>[15.,9.])):
            raise ValueError('Eye command exceeds the calibrated stops')
        return tuple(np.interp(f,[49,52,55,67,70,73],
                               [0.,left[i],a,-a,right[i],0.]) for i,a in enumerate([-15.,0.]))
    return (np.interp(f, [49,55,67,73], [0, -15, 15, 0]),
            np.interp(f, [73,79,91,97], [0, -9, 9, 0]))
