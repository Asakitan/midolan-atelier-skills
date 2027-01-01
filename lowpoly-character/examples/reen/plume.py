"""Yuji: bent foremast, two turned locks and tied low bob ends.

All stations in the common (front u, v down, profile u) drawing chart.
The rear thickness, folding axis and ties concealed under the beads are
designed continuations of the visible contacts, not extra measurements.
"""
import numpy as np

from charbuild.patterns import Piece, lathe, sample, skin, tube


# Centre, vector towards the moving outside corner, transverse half-axis.
# The two orthographic spans constrain the quadratic supports of a section.
# At the top the outside vector turns upright rather than coinciding with
# the inside edge. This leaves a narrow real crease above the open arch.
_CURL = (
    (236,99,937, -1.5,0,-3, 1.5,0,-3),
    (231,90,924, -2.8,0,-3, 2.8,0,-3),
    (228,84,919, -3.8,0,-3.8, 3.8,0,-3.8),
    (224,77,916, -5.8,0,-5.7, 5.8,0,-5.7),
    (222.7,70,913.5, -6.6,0,-7.2, 6.6,0,-7.2),
    (221.3,63,912.6, -7.8,0,-8.5, 7.9,0,-8.5),
    (221.3,54,914.7, -9.2,0,-7.8, 9,0,-7.8),
    (225.6,44,919.3, -7.9,0,-6.3, 7.9,0,-6.4),
    (232.9,35,925.9, -5.9,0,-4.9, 5.9,0,-4.9),
    (242.1,27.7,933.8, -3.6,-.15,-3.2, 3.6,0,-3.2),
    (248,23.9,939.5, -1.25,-.39,-1.1, 1.9,0,-1.4),
    (251.4,22.68,943.7, 0,-.77,0, 1.2,0,-1.25),
    (254.2,23.9,947.7, 1,-.54,1.1, 1.9,0,-1.8),
    (257.8,27.3,954.8, 1.7,0,3.9, 1.8,0,-3.9),
    (265.1,35.4,965.6, 3.2,0,5.4, 3.1,0,-5.4),
    (270.4,44.4,972.2, 4.3,0,6.2, 4.4,0,-6.2),
    (273.2,50.3,973.7, 5.1,0,6.4, 5.1,0,-6.4),
    (274.6,54.4,968.5, 5.7,.6,6.7, 5.4,0,-5.7),
    (274.8,58.3,961.5, 5.8,2.4,4.6, 6.4,0,-5.4),
    (269.1,60.5,956.5, 1,3.2,1.7, 6.5,0,-4.8),
    (259.8,60.8,950, -.3,2.5,.2, 3.6,0,-3.2),
    (251.9,60.6,945, -.5,1.25,0, 1.6,0,-1.8),
    (245.3,60.4,941.9, 0,0,0, 0,0,0),
)

# Opposite ink edges are paired along a stroke rather than at fixed height.
# A wing has one lifted corner and a concave arc, not a triangular ear.
# Columns are outer radius and height, inner radius and height, depth, half-depth.
_WING = (
    (65,162, 62,140, 975,5),
    (77,173, 70,150, 981,6),
    (89,183, 81,162, 990,6),
    (101,190, 94,171, 999,4.4),
    (108,191.5, 103,174.5, 1006,4.0),
    (115,180, 112,174, 1013,4.7),
    (122,165, 118,169, 1018,5.3),
    (126.4,150, 117.7,162, 1020,5),
    (124,147, 117.3,154, 1018,4),
    (119.2,142.3, 115.5,146.3, 1015,3),
    (110.8,136.4, 110.8,136.4, 1010,0),
)

# An exterior return arc reveals a sliver of the ground through the lock.
_RETURN = (
    (80,254.5, 79,262, 1000,6),
    (92,255, 85,265, 1006,6.5),
    (99,260, 90,265, 1017,6),
    (101.4,265, 96,270, 1024.5,4.7),
    (101,274, 97.7,275, 1027.5,2.75),
    (98.4,281, 96,280, 1026,2.2),
    (93,287, 91,285, 1020,2.25),
    (86,289, 86,289, 1011,0),
)


def _above(rows, side):
    """Loft from the two authored outlines in the front plane."""
    outer,low,inner,up,depth,thick=np.asarray(rows,float).T
    center=236.5+side*(outer+inner)*.5
    zero=np.zeros_like(center)
    return np.stack((center,.5*(low+up),depth,
                     side*.5*(outer-inner),.5*(low-up),zero,
                     zero,zero,thick),axis=1)


def _roll(t):
    """At the flared corner the tip folds over by almost half a turn.

    Two of the angular lanes are narrow. This makes the silver return
    an intrinsic part of the surface, seen edge-on from the front.
    """
    u=np.clip((t-.20)/.395,0.,1.)
    phase=3.08+(2.*np.pi-3.112)*u*u*(3.-2.*u)
    load=np.sqrt(np.sin(np.pi*t))
    d=(.116*load+.02)*(1.-.8*np.exp(-((t-.40)/.11)**2))
    e=.09*load+.02
    edges=[-d,d,0.*d+.43,0.*d+.86,1.04-e,1.04+e]
    base=np.broadcast_to(np.linspace(1.7,5.66,13),(len(t),13))
    return np.column_stack([*edges,base])+phase[:,None]


def _sweep(name, rows, pen, *, facets=16, steps=3):
    """A closed elliptic sweep ending in one real tip, with a cel underside."""
    q=sample(rows,steps)
    c,a,b=np.split(q,3,axis=1)
    wing=name.startswith('Wing')
    t=np.linspace(0.,1.,len(c))
    phi=_roll(t) if wing else np.broadcast_to(2.*np.pi*np.arange(facets)/facets,(len(c),facets))
    facets=phi.shape[1]
    rings=c[:,None]+a[:,None]*np.cos(phi)[:,:,None]+b[:,None]*np.sin(phi)[:,:,None]
    points,faces=skin(rings[:-1])
    points[-1]=c[-1]
    arclen=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    pressure=np.clip(np.minimum(arclen+1.,arclen[-1]-arclen+.8)/8.,.16,1.)
    pressure=np.r_[np.repeat(pressure[:-1],facets),pressure[0],pressure[-1]]
    ends=np.column_stack((phi[:,1:],phi[:,0]+2.*np.pi))
    axis=np.sin(.5*(phi[:-1]+ends[:-1]))
    if name.startswith('Curl'):
        axis=-axis
    colors=np.where(axis<.12,'hair',np.where(axis<.75,'#05040E','jet'))
    if wing:
        colors[(t[:-1]>=.12)&(t[:-1]<.91),0]='streak'
        colors[(t[:-1]>=.48)&(t[:-1]<.87),4]='streak'
    color=colors[:-1].ravel().tolist()+['hair']*facets+colors[-1].tolist()
    return Piece(name,points,faces,color,pen,'hair',pressure,joint='Head')


# Local radii increase outwards: mirror the ruled rows, not a rendered image.
_BUNCH = (
    (236, 77,83, 986,993),
    (240, 75,81, 986,994),
    (244, 73,78, 986,994),
    (250, 70,75, 987,995),
    (255, 67,77, 986,998),
    (257.5, 65,83, 983,1007),
    (264, 57,91, 982,1015),
    (274, 56,95.6, 982,1023),
    (283, 58.75,94.5, 984,1022),
    (290.5, 65.5,90.2, 989,1020.5),
    (295, 72,86.3, 994.7,1016.6),
    (297, 73.45,82.5, 996,1011),
    (298.7, 74,78.3, 995,1004),
)


def _bunch(suffix, sign):
    v,r0,r1,d0,d1=np.asarray(_BUNCH).T
    left,right=(r0,r1) if sign>0 else (-r1,-r0)
    rows=np.stack([v,236.5+left,236.5+right,d0,d1],axis=1)
    n=20
    p,f=lathe(rows,sides=n,steps=3,power=1.95)
    p[-1]=[236.5+sign*72.4,299.8,993]
    # Slow turn outwards. Correlate the front and side radii through
    # mid-bulb while holding the two orthographic widths invariant.
    q=p[:-2].reshape(-1,n,3)
    mid=q.mean(axis=1)
    theta=2.*np.pi*np.arange(n)/n
    turn=.85*sign*np.exp(-((mid[:,1]-274.)/14.)**2)
    radius=.5*np.ptp(q[:,:,2],axis=1)
    q[:,:,2]=mid[:,None,2]-radius[:,None]*np.cos(theta+turn[:,None])
    # Only the underside turns to blue-black; no highlights on the jet mass.
    phi=2.*np.pi*(np.arange(n)+.5)/n
    tones=np.where(np.cos(phi)>.18,'hair',np.where(np.cos(phi)>-.5,'#05040E','jet'))
    col=tones.tolist()*(len(f)//n-2)+['hair']*(2*n)
    return Piece('Bunch.Knot.'+suffix,p,f,col,.42,'hair',joint='Head')


def _bead(name, x,v,d,r):
    # The two observed pink discs are solid, each clasping the knot.
    n=24
    a=np.pi*np.arange(1,15)/15.
    h=v-r*np.cos(a)
    w=r*np.sin(a)
    p,f=lathe(np.stack([h,x-w,x+w,d-w,d+w],axis=1),sides=n,steps=1)
    p[-2:,1]=[v-r,v+r]
    colors=['pink']*(10*n)+['#EC7BE6']*(3*n)+['pink']*n+['#EC7BE6']*n
    return Piece(name,p,f,colors,.64,'hair_ink',joint='Head')


def pieces(plan,data):
    """Raised plume and paired ties on the same head joint as the bob."""
    yield _sweep('Curl.Fold',_CURL,.31,steps=4)
    for side,sign in (('R',-1.),('L',1.)):
        yield _sweep('Wing.Flip.'+side,_above(_WING,sign),.42,steps=5)
        yield _bunch(side,sign)
        yield _sweep('Bunch.Flick.'+side,_above(_RETURN,sign),.31,facets=12)
        # A dark bar passes through both clasps and the hidden root.
        # The clasps sit ahead of the wide bell, leaving their lower
        # outlines clear. Their profile spacing is observed; the depth
        # offset from the profile painting accounts for the flared cap.
        inner=(236.5+61.75*sign,254.95,964.)
        outer=(236.5+78.65*sign,249.55,980.2)
        yield _bead('Bead.Inner.'+side,*inner,7.85)
        yield _bead('Bead.Outer.'+side,*outer,7.9)
        # Route behind both discs. A straight diagonal skewer through their
        # centres would cut into the pink faces from the front and profile.
        tie=[inner,(236.5+59.5*sign,254,976),(236.5+63*sign,254.25,983),
             (236.5+70*sign,253,988.5),(236.5+74*sign,250,991),outer]
        p,f=tube(tie,1.75,sides=10,steps=3)
        yield Piece('Bunch.Tie.'+side,p,f,'hair',joint='Head')
