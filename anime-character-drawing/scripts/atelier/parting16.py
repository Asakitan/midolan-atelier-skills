"""Crest cut in final model units. The two original arcs keep their binding."""
import numpy as np
from ruler14 import rise
from hymme16 import GAIN, PIVOT


def reshape(name,p,key=0):
    """Final standing points. Pass signed lock IDs for full or sliced HairFront."""
    if name not in ('HairFront','HairSilk','HairShell'):
        return p
    p=np.asarray(p,float)
    x,y,z=np.moveaxis(PIVOT+(p-PIVOT)/GAIN,-1,0)
    sign=np.sign(x)
    a=np.abs(x)
    q=p.copy()
    if name=='HairShell':
        # Tilt the upper roof forward beneath the two forehead locks.
        fold=rise(a,22.,13.)*rise(a,6.,11.)*rise(z,808.,818.)*rise(y,-4.,-12.)
        q[...,1]-=GAIN*fold*(5.045+.365*sign)*rise(y,-11.,-22.)*rise(y,-34.,-22.)
        q[...,2]+=GAIN*fold*(1.55*rise(y,-16.,-22.)*rise(y,-32.,-24.)-.20)
        q[...,0]+=GAIN*fold*(.75+.75*sign)*rise(y,-17.,-22.)*rise(y,-29.,-23.)
        return q
    arch=rise(a,36.,21.)*rise(z,805.,819.)
    if name=='HairFront':
        arch*=np.abs(key)==11
    # Lean each front lip back and tuck only its white thread into the lock.
    high=rise(z,813.,822.)
    near=rise(a,14.,4.)
    q[...,1]+=GAIN*arch*(.40+2.25*high+2.60*rise(y,-34.,-29.)*(1.-.36*high))
    q[...,1]+=GAIN*arch*near*.26*np.exp(-.5*((z-817.2)/2.5)**2)
    q[...,1]-=GAIN*arch*1.42*rise(y,-35.,-31.)*rise(z,821.,816.)*rise(a,2.,7.)
    q[...,0]+=GAIN*arch*sign*near*(.95-.40*sign-.55*np.exp(-.5*((z-816.4)/2.5)**2))
    q[...,2]-=GAIN*arch*(1.40*high+.22*near+(3.42 if name=='HairSilk' else 0.))
    return q


def pressure(name,p,w,k=None):
    """Use registered points and the original four-column HairFront chart."""
    x,y,z=p.T
    a=np.abs(x)
    if name=='HairShell':
        cleft=rise(a,9.,2.)*rise(z,805.,812.)*rise(y,26.,4.)
        wall=rise(a,25.,20.)*rise(y,-18.,-24.)*rise(z,804.,811.)*(1.-(.46+.08*np.sign(x))*rise(z,819.5,821.))
        return w*(1.-np.maximum(.51*cleft,wall))
    if name=='HairFront':
        tip=rise(a,32.,14.)*rise(z,805.,812.)*(abs(k[:,3])==11)
        back=rise(-k[:,2],.05,.61)*rise(a,2.,8.)
        fade=.09+.13*rise(y,-35.,-26.)+.69*rise(a,6.,0.)
        seat=rise(a,4.,9.)*rise(y,-29.5,-27.25)
        lip=rise(z,804.,806.)*rise(z,813.,809.)*rise(y,-42.,-37.)*rise(a,1.,4.)
        mix=np.maximum.reduce((fade,.86*back,.63*seat))
        return w*(1.-np.maximum(tip*mix,lip*rise(a,14.,9.)*(abs(k[:,3])==11)))
    return w
