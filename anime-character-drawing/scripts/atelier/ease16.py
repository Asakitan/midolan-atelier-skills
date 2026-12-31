"""Rebalance the cheek, collar and mantle after sidelock16.reshape."""
import numpy as np
from ruler14 import rise


# Material-space controls for the cheek and collar turn. The last three
# columns are the local outward, rearward and upward shifts in 2 mm units.
_TURN=np.array([
    [44, -15, 702, 1.717, -0.043, 0.395],
    [44, -17, 694, 2.954, 0.738, -0.058],
    [45, -21, 686, 3.154, 1.521, 0.145],
    [44, -27, 675, 0.627, 0.855, -0.014],
    [50, -20, 672, 2.46, 1.031, 0.006],
    [24, -31, 682, -1.303, 2.224, 0.719],
    [34, -25, 695, -1.531, 1.424, 0.356],
    [39, -25, 676, 1.126, 1.919, -0.434],
    [26, -32, 673, 0.488, -0.055, -0.703],
    [21, -34, 674, -0.405, 0.122, -0.156],
    [45, -19, 680, 1.339, 2.622, 0.888],
    [37, -29, 713, -0.058, 0.205, -0.748],
    [32, -33, 711, 0.299, 0.222, -0.624],
    [28, -35, 699, -0.298, 1.092, 0.564],
    [32, -28, 707, 0.331, 0.05, -0.84],
    [40, -23, 703, 0.127, 0.959, 0.331],
    [23, -37, 701, 0.011, 0.266, 0.148],
    [24, -32, 681, -3.372, 1.808, 0.095],
    [21, -33, 678, -0.465, 0.69, 0.221],
    [37, -24, 710, -0.954, -0.819, -0.028],
    [44, -25, 680, 2.052, 1.811, -0.106],
],float)
_BEND=(6.5, 9.0, 7.0)
_D=(_TURN[:,None,:3]-_TURN[None,:,:3])/_BEND
_W=np.linalg.solve(np.exp(-.5*np.sum(_D*_D,-1))+.025*np.eye(len(_TURN)),_TURN[:,3:])


def curve(q):
    x,y,z=np.moveaxis(q,-1,0)
    p=np.stack((abs(x),y,z),-1)
    gate=rise(abs(x),12.,17.)*rise(y,5.,-9.)*rise(z,719.,713.)
    d=(p[...,None,:]-_TURN[:,:3])/_BEND
    ds=np.exp(-.5*np.sum(d*d,-1))@_W
    ds[...,0]*=np.sign(x)
    return q+gate[...,None]*ds


def reshape(name,points):
    q=np.array(points,dtype=float,copy=True)
    return curve(q) if name in ("HairFront","HairSilk") else q
