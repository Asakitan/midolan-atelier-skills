"""Fit the drawing block to the standing sheet *once*, after neutral painting.

All design curves (including the eye and the cuff seams) stay in atelier space.
The crown, entire face, globe centres and globes undergo one exact similarity.
Only below the collar do the landmarks stretch independently. The ankle
ring and ground are fixed; sole length does not inherit the calf's gain.
"""
from dataclasses import replace

import numpy as np

from master import M, _slopes, ease, interpolate

# The small 4-view sheet measures D~45, z~725. Keep some of the larger head in
# the picked portrait, while matching crown, hem and ankle to the same sheet.
STANDING = replace(M, sheet_distance=49., sheet_eye_z=724.)
SIM = STANDING.k/M.k
COLLAR = 580.
HEIGHTS = np.array([
    [0,0], [71,71], [166,195], [208,250], [305,351], [399,450], [497,571],
    [COLLAR,STANDING.sheet_eye_z+(COLLAR-M.sheet_eye_z)*SIM]
],float)
SLOPES = _slopes(HEIGHTS)
SLOPES[1] = 1.
SLOPES[-1] = SIM


def height(z):
    """Monotone neutral height to the standing garment chart."""
    z=np.asarray(z,dtype=float)
    head=STANDING.sheet_eye_z+(z-M.sheet_eye_z)*SIM
    return np.where(z>=COLLAR,head,interpolate(z,HEIGHTS,SLOPES)[...,0])


# Dense numerical inverse of the same monotone cubic, no eye-space scale here.
_GRID=np.linspace(0.,860.,13761)
_RULER=height(_GRID)


def design_z(up):
    return np.interp(up,_RULER,_GRID)


def bands(z):
    """Lateral and sagittal scale of the torso and its attached trim."""
    shoulder=ease(z,456.,COLLAR)
    return .89+(SIM-.89)*shoulder,.895+(SIM-.895)*shoulder


def neutral(x,y,z):
    """Recover working coordinates for an offset drawn on the standing shirt."""
    level=design_z(z)
    sx,sy=bands(level)
    return np.stack(np.broadcast_arrays(x/sx,M.sheet_origin_y+(y-M.sheet_origin_y)/sy,level),-1)


def shape(points, name):
    """Grounded, monotone height map with a separate freely hanging hair fall."""
    x,y,z=points.T
    head=STANDING.sheet_eye_z+(z-M.sheet_eye_z)*SIM
    if name in ('HairShell','HairBack'):
        # Keep the centre lock's point on its own mark; don't shorten long
        # hair by translating it with the rising hemline of the dress.
        t=ease(z,285.,COLLAR)
        sx=sy=1.+(SIM-1.)*t
        up=z+(head-z)*t
    else:
        sx,sy=bands(z)
        up=height(z)
    if name=='Legs':
        ankle=ease(z,158.,67.)
        sx+=.048*ankle-.085*ease(y,4.,-24.)*ease(z,52.,25.)
        sy+=.026*ankle
        up*=1.-.044*ease(z,50.,16.)
        y=y+1.75*ease(z,63.,127.)-1.43*ease(z,53.,18.)
    elif name in ('HairBack','HairShell','Skirt'):
        # In side view the heavy locks trail the skirt, not a second train.
        # Both share the same depth falloff at a given standing height.
        sy*=1.-ease(up,457.,311.)*(.118+.065*ease(y,0.,133.))
    side=x*sx
    back=M.sheet_origin_y+(y-M.sheet_origin_y)*sy
    if name=='HairBack':
        # Open a channel just behind the hanging cuff, including its small
        # elbow swing. Do not move the crown, skirt, waist or rear contour.
        room=ease(np.abs(side),64.,92.)*ease(back,110.,47.)
        back+=21.*room*ease(up,576.,463.)*ease(up,319.,394.)
    return np.stack([side,back,up],axis=1)
