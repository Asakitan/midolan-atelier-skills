"""Upper seam, in v016 ruler coordinates before hymme16.fit."""
import numpy as np
from ruler14 import rise


def reshape(name, points):
    """Pass pattern16._line(name, points) through this before hymme16.fit."""
    p=np.array(points,dtype=float,copy=True)
    x,y,z=np.moveaxis(np.asarray(points,dtype=float),-1,0)
    u=abs(x)
    if name in ('HairFront','HairSilk'):
        # One pressure field carries each strip and its attached ink thread.
        # Raise the two off-axis apices; tuck their shared return below them.
        high=rise(z,791.,811.)*rise(u,39.,23.)
        dz=u-12.-1.65*np.sign(x)
        arch=np.exp(-(dz/np.where(dz>0.,10.,6.7))**2)
        cleft=np.exp(-((x-.45)/4.1)**2)
        p[...,2]+=high*(3.88*arch-3.2*cleft)
        p[...,0]+=high*(.96-.074*x)
        p[...,1]-=(2.8+6.6*np.exp(-.5*(u/6.5)**2))*rise(z,782.,807.)*rise(u,42.,22.)
        p[...,1]+=(1.4+5.1*rise(y,-35.,-29.))*rise(z,809.,818.)*rise(u,6.,12.)*rise(u,32.,18.)
        # Seat overlapping upper ribbons in one shallow arc. Keep XZ fixed.
        x,y,z = np.moveaxis(p,-1,0)
        u = abs(x)
        seam = rise(u,1.,6.5)*rise(u,26.,22.)*rise(z,794.,799.)
        seam *= rise(z,813.,809.)*rise(y,-25.,-36.)
        d = -41.6+.20*(z-805.)-.04*u-y
        p[...,1] += .86*seam*d/(1.+(d/4.)**4)**.25
    if name=='HairShell':
        # A shallow inner bridge keeps the throat of the V silver from above.
        arch=rise(z,794.,811.)*rise(u,35.,21.)
        shelf=rise(y,-36.,-25.)*rise(y,-3.,-21.)*rise(u,6.,13.)
        p[...,2]+=arch*(3.6+2.05*shelf)
        p[...,1]-=arch*3.4*shelf
    if name=='Horns':
        # Turn the rear stations underneath the broad shoulder. The two little
        # spikes in the oblique pose were the far tips, not detached roots.
        back=rise(y,48.,133.)
        seat=np.maximum(y-4.,0.)
        return_edge=rise(y,73.,106.)*(8.45-6.25*rise(y,117.,136.))
        p[...,1]-=6.*rise(y,-8.,23.)+.155*seat**2/(seat+7.2)+4.4*back
        p[...,2]-=4.6+2.6*rise(z,813.,779.)+8.25*back
        p[...,2]+=3.1*rise(y,62.,95.)*rise(y,135.,117.)*rise(z,810.,797.)
        p[...,0]+=np.sign(x)*(return_edge-2.8*back-2.*rise(y,20.,54.)*rise(z,798.,831.))
    return p
