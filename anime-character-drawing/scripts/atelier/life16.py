"""Quiet, head-relative acting. No camera, tracking target or frame history."""
from math import atan2, degrees, hypot

import numpy as np

from master import ease
import motion_plan as P

# Fraction of the gaze to steady, then two sets of cues at 30 Hz:
# (enter, arrive, leave, settle, yaw, pitch) in the turning actor's frame;
# (start closing, shut, release, open). A nod holds longer than a glance.
SCORE = {
    'Idle':  (.82, ((10,16,47,54,-6.8,-1.1), (47,54,67,72,-4.8,-1.0),
                    (67,72,88,99,-.6,.2)), ((27,30,31,37),)),
    'Wave':  (.72, ((3,9,18,24,-2.8,-.4), (18,24,47,53,.6,.4),
                    (47,53,81,93,-.5,-.15)), ((10,13,13,17), (91,94,94,99))),
    'Peace': (.76, ((11,17,30,36,5.6,.2), (30,36,83,105,-.3,.8)), ((18,21,21,26),)),
    'Step':  (.68, ((6,17,31,55,2.0,2.3), (31,55,62,91,2.8,9.5)), ((45,48,50,56),)),
    'Walk':  (.82, ((34,39,57,63,6.8,-.5), (2,19,91,115,0,.65)),
              ((20,23,23,27), (79,82,82,88))),
    'Run':   (.85, ((1,12,94,114,0,1.9), (47,52,66,73,-.55,-.4)), ((95,98,98,102),)),
    'Turn':  (.73, ((1,7,82,103,12.8,.65), (85,90,94,103,3.1,.1)), ((29,32,32,36),)),
}


def expression(name, f, head, gaze):
    """Pass Head's rotation before root spin, and the original gaze in degrees."""
    steady, aims, lids = SCORE[name]
    a = b = 0.
    for lo, arrive, leave, hi, yaw, pitch in aims:
        q = P.window(f,lo,arrive,leave,hi)
        a += yaw*q
        b += pitch*q
    # +Y points opposite the sight ray. Rotate both complete globes together;
    # leave their opposite painted meridians on the rigid children.
    x,y,z = head.T @ P.rxyz(b,0.,a)[:,1]
    goal = np.array([degrees(atan2(-x,y)), degrees(atan2(z,hypot(x,y)))])
    blend = steady*P.window(f,0,6,110,120)
    close = sum(ease(f,i,j)*ease(f,l,k) for i,j,k,l in lids)
    return (1.-blend)*gaze+blend*goal, float(close)


def score():
    """Cut sheet in kinetic take order: yaw, pitch, left/right lid closure."""
    import kinetic15 as K
    table = np.empty((len(K.TAKES), P.PERIOD+1, 4))
    for i,name in enumerate(K.TAKES):
        for f in range(P.PERIOD+1):
            if name in P.CLIPS:
                world,beat,_ = P.key(name,f)
            else:
                d = K.frame(name,f)
                world,beat = d['world'],d['a']
            gaze,close = expression(name,f,world['Head'][:3,:3],beat['gaze'])
            # Existing blink_rig.perform adds this left wink after the V.
            wink = ease(f,62.,65.)*ease(f,71.,66.) if name=='Peace' else 0.
            table[i,f] = (*gaze,max(close,wink),close)
    return table
