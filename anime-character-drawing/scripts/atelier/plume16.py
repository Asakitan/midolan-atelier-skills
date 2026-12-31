"""Small return pass on the already fitted temple locks, before hymme16.fit."""
import numpy as np
from ruler14 import rise


def reshape(name,points):
    q=np.array(points,dtype=float,copy=True)
    if name not in ('HairFront','HairSilk'):
        return q
    x,y,z=np.moveaxis(np.asarray(points,dtype=float),-1,0)
    u,sign=abs(x),np.sign(x)

    # Pull the high quill from behind the ear to the temple. A continuous
    # shear carries both hidden edges through the same arc as the fine line.
    wing=rise(z,720.,735.)*rise(z,778.,758.)
    lead=rise(u,54.,83.)*wing
    q[...,0]+=sign*lead*6.6
    q[...,1]-=52.*rise(u,54.,85.)*wing
    q[...,2]-=16.7*lead

    # Recover the narrow slit at the jaw, without moving the white lash.
    fore=rise(y,-9.,-30.)*rise(u,48.,32.)*rise(z,719.,711.)*rise(z,691.,704.)
    high=rise(z,701.,708.)
    q[...,0]+=sign*fore*(2.1-2.25*high)
    q[...,1]-=1.6*fore
    q[...,2]-=fore*(1.3+2.9*high)

    # Open the longer shoulder run. Compensate only its horizontal cadence:
    # the common head pass owns all scale and is released toward the chest.
    collar=rise(y,4.,-19.)*rise(z,713.,669.)*rise(u,72.,54.)
    sweep=rise(u,21.,43.)
    q[...,0]+=sign*collar*(6.05+6.25*sweep)
    q[...,1]+=collar*(1.08+2.1*sweep)
    q[...,2]-=collar*(3.12+.35*sweep)
    # A convex taper at the collar instead of a triangle clipped across it.
    inward=rise(u,18.,23.)*rise(u,34.,27.)*rise(z,673.,684.)*rise(z,698.,683.)
    lip=rise(u,20.,37.)*rise(u,52.,40.)*rise(z,687.,677.)*rise(z,669.,674.)
    q[...,0]+=sign*1.95*inward*rise(y,-14.,-24.)
    q[...,2]+=2.4*lip*rise(y,-10.,-25.)

    # The lower blade clears the cheek-side wall of the nape shell.
    space=(rise(z,717.,690.)*rise(z,643.,670.)*rise(u,48.,60.)*
           rise(u,80.,66.)*rise(y,-2.,12.))
    q[...,0]+=sign*2.6*space
    q[...,1]-=5.1*space
    # One long return beneath the ear; shorter quills close over the nape.
    plume=rise(u,53.,89.)*rise(y,-5.,23.)*rise(z,718.,701.)
    high=rise(z,657.,706.)
    q[...,0]+=sign*plume*(14.*high-7.-3.*rise(z,676.,651.))
    q[...,1]+=plume*(6.*high-4.)
    q[...,2]+=plume*(3.8*high-2.6)
    return q
