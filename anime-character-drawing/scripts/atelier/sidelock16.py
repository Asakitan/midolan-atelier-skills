"""Cheek commas, swept temple and three lifted quills. One standing unit is 2 mm."""
import numpy as np
from ruler14 import rise


# Register paired portrait tips at D=44.1, z_eye=727.7. Average profile
# controls for the two shoulder locks: (|x|, y, z, outward, rearward, lift).
# Fit the curved edges as well as the tips; the z=669.5/672 tips leave a
# little more overlap at the collar than a strict single-view trace would.
_ANCHORS=np.array([
    [17, -38, 669, 1.62, 2.88, 2.72],
    [23, -35, 676, 1.32, 3.24, 4.72],
    [26, -29, 686, 2.89, 1.29, 3.2],
    [37, -22, 698, 1.68, -0.24, 2.11],
    [28, -33, 664, 3.46, 4.11, 10.11],
    [36, -34, 659, 7.86, 4.82, 10.43],
    [37, -26, 668, 8.55, 5.31, 11.97],
    [37, -20, 689, 7.27, 2.58, 5.38],
    [42, -25, 660, 7.9, 5.83, 12.23],
    [52, -14, 668, 3.83, 3.92, 9.77],
    [51, -10, 689, 4.96, 1.14, 3.54],
    [60, -3, 683, -0.16, 0.31, 4.26],
],float)
# Elliptical Gaussian basis; small diagonal keeps the two close roots from
# pulling against one another. The anchors are brush controls, not UVs.
_SPAN=np.array([12.,18.,13.])
_OFFSETS=(_ANCHORS[:,None,:3]-_ANCHORS[None,:,:3])/_SPAN
_WEIGHTS=np.linalg.solve(np.exp(-.5*np.sum(_OFFSETS*_OFFSETS,-1))+np.eye(len(_ANCHORS))*.013,_ANCHORS[:,3:])


def reshape(name,points):
    """One continuous field for the lenses and their stray threads after lock_fit15."""
    p=np.asarray(points,dtype=float)
    q=p.copy()
    if name not in ('HairFront','HairSilk'):
        return q
    x,y,z=np.moveaxis(p,-1,0)
    side,u=np.sign(x),np.abs(x)

    # Keep the chosen lash window and scalp fixed. Roll both short commas
    # just in front of the cheek plane; their tips stop before the mouth.
    gate=rise(u,5.,15.)
    cheek=gate*rise(z,719.,710.)*rise(z,689.,699.)*rise(y,-13.,-27.)*rise(u,49.,34.)
    upper=rise(z,701.,708.)
    q[...,0]-=side*cheek*(1.05+1.24*upper)
    q[...,1]-=cheek*(1.28+1.87*rise(u,32.,22.))
    q[...,2]+=1.68*cheek

    # Shared displacement anchors on the two tapered locks meeting the collar.
    regions=np.stack((u,y,z),-1)
    d=(regions[...,None,:]-_ANCHORS[:,:3])/_SPAN
    corr=np.exp(-.5*np.sum(d*d,-1))@_WEIGHTS
    mask=gate*rise(z,716.,692.)*rise(y,8.,-8.)*rise(u,72.,57.)
    corr[...,0]*=side
    q += corr*mask[...,None]

    # Quills behind the ear: shorter run, longer return at the last feather.
    # Let the three tips settle at distinct heights rather than parallel teeth.
    wing=rise(u,48.,73.)*rise(y,-4.,17.)
    quill=wing*rise(z,716.,695.)
    last=rise(z,660.,644.)
    pinch=(3.2+3.25*rise(z,692.,666.))*(1.-.92*last*rise(y,24.,37.))
    lift=(3.46+6.72*rise(z,695.,666.)+2.13*last)*(1.-.36*last*rise(y,38.,27.))
    q[...,0]-=side*quill*pinch
    q[...,1]-=1.2*quill
    q[...,2]+=quill*lift+1.31*wing*rise(z,718.,734.)*rise(z,749.,736.)
    return q
