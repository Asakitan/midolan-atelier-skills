"""Register the two supplied performance cels over the neutral turn sheet.

The drawing and the rig use the same similarity about the chin. Eye sockets,
globes and lid paths go through it exactly once. The nape releases into the
larger fall below the ears rather than stretching the ends of the locks.
"""
import numpy as np
import ruler14 as R


GAIN=1.228
PIVOT=np.array([0.,1.,691.07])
HEAD_SCALE=R.HEAD_SCALE*GAIN
PORTRAIT=('Head','Lashes','Bangs','Horns','Ears')
HAIR=('HairShell','HairFront','HairSilk','HairBack')


def enlarge(p):
    return PIVOT+GAIN*(np.asarray(p)-PIVOT)


def reduce(p):
    return PIVOT+(np.asarray(p)-PIVOT)/GAIN


def portrait(p):
    return enlarge(R.portrait(p))


def inverse(p):
    return R.inverse(reduce(p))


def _nape(z):
    return 1.+(GAIN-1.)*R.rise(z,595.,665.)


def _temple(z):
    # Free the low locks above the fitted yoke, keeping their outward sweep.
    return 1.+(GAIN-1.)*R.rise(z,643.,692.)


def fit(name,p):
    if name in PORTRAIT:
        return enlarge(p)
    if name in ('EyeLeft','EyeRight'):
        return np.asarray(p)*GAIN
    if name in HAIR:
        z=p[...,2:3]
        scale=_nape(z) if name in ('HairShell','HairBack') else _temple(z)
        return PIVOT+(np.asarray(p)-PIVOT)*scale
    return p


_Z=np.linspace(570.,850.,5601)[:,None]
_TABLE={name:fit(name,np.repeat(_Z,3,axis=1))[:,2] for name in HAIR}


def register(name,p):
    """Re-enter the brush coordinate domain without moving a painted mark."""
    if name in PORTRAIT:
        return reduce(p)
    if name in ('EyeLeft','EyeRight'):
        return np.asarray(p)/GAIN
    if name in HAIR:
        z=p[...,2:3]
        original=np.interp(z,_TABLE[name],_Z[:,0])
        scale=_nape(original) if name in ('HairShell','HairBack') else _temple(original)
        return PIVOT+(p-PIVOT)/scale
    return p
