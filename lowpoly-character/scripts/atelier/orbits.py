"""Seated spherical eyes: one continuous painted surface, no floating parts."""
import math

import numpy as np
from mathutils import Vector

from lowpoly import SCALE, Shape
from master import (M, LASH_IN, LASH_OUT, TIP_X, TIP_RX, blade, complexion,
                    contour, ease, eyes, orbital)

EYES = ('EyeLeft','EyeRight')
Y = np.array([-234,-232,-226,-216,-200,-180,-158,-132,-106,-77,-52,-31,-12,0,
              11,22,33,43,52,60,69,78,87,96,104,110,113,115,118,124,131,
              139,147,154,159,162,165,168,171,178,185,191,197,203,210,
              214,216,218,219,220,221.])
T0,T1 = (int(np.nonzero(Y==v)[0][0]) for v in (11,131))
MIDDLE = int(np.nonzero(Y==60)[0][0])
# A denser fan at the nose. Do not duplicate the midline or the rear seam.
MARGINS = [0,4.,8.5,14.,18.]
SPANS = np.linspace(23,166,21)
W0, W1 = len(MARGINS), len(MARGINS)+len(SPANS)-1
RIGHT = np.r_[np.arcsin(np.r_[MARGINS,SPANS]/M.band().section),
              np.linspace(1.073,np.pi/2,8),np.linspace(np.pi/2,np.pi,17)[1:]]
THETA = np.r_[RIGHT,-RIGHT[-2:0:-1]]


def loop_cut(s, ring):
    s.seams.extend(zip(ring,ring[1:]+ring[:1]))


def sew(s, a, b, material):
    for i in range(len(a)):
        j = (i+1)%len(a)
        s.face([a[i],a[j],b[j],b[i]],material)


def socket(s, side, perimeter, outer):
    n = len(perimeter)
    top = 2*(MIDDLE-T0)+W1-W0
    ts = lambda count: .5-.5*np.cos(np.linspace(0,np.pi,count+1))
    upper = eyes(M.band(),side,ts(top))[0]
    lower = eyes(M.band(),side,ts(n-top))[1]
    aperture = np.vstack([upper[:-1],lower[:0:-1]])
    # Smooth outer support into the strict Band points. Keep the corners free
    # of poles: there is one common ring in the face, not two glued half faces.
    ids = perimeter
    for u in (.43,.76,.935,1.):
        q = outer*(1.-u)+aperture*u
        lift = complexion(q[:,0],q[:,1])
        q[:,2] += (lift-q[:,2])*(1.-ease(u,.57,1.))
        if u<1:
            q[:,2] += .13*math.sin(u*math.pi)
        nxt = s.add(M.sheet(q))
        sew(s,ids,nxt,'skin')
        ids = nxt
    loop_cut(s,ids)
    # Form a continuous socket around the swept sphere. Each ray goes
    # from the actual eyelid through a narrow return, around the globe and
    # into a sealed rear cup. The white paint continues across the join.
    pivot = M.centre(side)
    normal = M.rest_axis(side)
    delta = aperture-pivot
    axial = delta@normal
    tangent = delta - axial[:,None]*normal

    radius = np.linalg.norm(tangent,axis=1)
    direction = tangent/radius[:,None]
    start = np.arctan2(radius,axial)
    outer = np.hypot(axial,radius)
    seat = M.eye_radius+1.85
    if min(outer)<=seat:
        raise ValueError('Eye does not clear the lid')
    meet = .5*(start+np.arcsin(np.minimum(.94,radius/seat)))+np.radians(9.)

    for u in (.045,.23,.52,.78,1.):
        ang = start+(meet-start)*u
        length = seat + (outer-seat)*(1-u)**1.36
        q = pivot+length[:,None]*(normal*np.cos(ang[:,None])+direction*np.sin(ang[:,None]))
        nxt = s.add(M.sheet(q))
        sew(s,ids,nxt,'white')
        ids = nxt
    count=14
    for j in range(1,count):
        ang=meet+(np.pi-meet)*(j/count)
        q=pivot+seat*(normal*np.cos(ang[:,None])+direction*np.sin(ang[:,None]))
        nxt=s.add(M.sheet(q))
        sew(s,ids,nxt,'white')
        ids=nxt
    apex = s.add([M.sheet(pivot-seat*normal)])[0]
    for i,j in zip(ids,ids[1:]+ids[:1]):
        s.face([i,j,apex],'white')


def head():
    s = Shape('Head')
    surface = contour(Y[:,None],THETA[None,:])
    points = M.sheet(surface)
    width = len(THETA)
    ids = {}

    def at(i,j):
        key = i,j%width
        if key not in ids:
            ids[key] = s.add([points[key]])[0]
        return ids[key]

    for i in range(len(Y)-1):
        for j in range(width):
            if T0<=i<T1 and (W0<=j<W1 or W0<=(width-1-j)<W1):
                continue
            s.face((at(i,j),at(i,j+1),at(i+1,j+1),at(i+1,j)),'skin')
    # Three islands for face and nape; two more for the sockets. Separate
    # seams at the caps prevent a pole from pinching the eye texel density.
    for i, end in ((0,(0,-234.5,6)),(len(Y)-1,(0,221.19,154.25))):
        row = [at(i,j) for j in range(width)]
        loop_cut(s,row)
        center = s.add([M.sheet(end)])[0]
        for a,b in zip(row,row[1:]+row[:1]):
            s.face((a,b,center),'skin')
    for j in (int(np.argmin(abs(THETA-np.pi/2))),int(np.argmin(abs(THETA+np.pi/2))),width//2):
        s.seams.extend((at(i,j),at(i+1,j)) for i in range(len(Y)-1))
    for side in (-1,1):
        boundary = ([(i,W0) for i in range(MIDDLE,T0,-1)]
                    + [(T0,j) for j in range(W0,W1)]
                    + [(i,W1) for i in range(T0,T1)]
                    + [(T1,j) for j in range(W1,W0,-1)]
                    + [(i,W0) for i in range(T1,MIDDLE,-1)])
        perimeter = [at(i,side*j) for i,j in boundary]
        outer = np.array([surface[i,side*j] for i,j in boundary])
        socket(s,side,perimeter,outer)
    return s


def neck():
    import body
    s=Shape('Neck')
    rings=body.rings([(616,16,-18,19),(627,15.1,-17.5,19),
                      (640,15,-18,20),(655,16.5,-19,22),(669,21,-20,25)],24)
    ids=s.grid(rings,'skin')
    s.ladder(ids[0],'skin')
    s.ladder(ids[-1],'skin')
    return s


def lashes():
    s=Shape('Lashes')
    # Arc length on each rounded cap, and extra support at the silver crest.
    x=np.r_[45.-5.*np.cos(np.linspace(.045,np.pi/2,10)),
            np.linspace(45.,83.,14)[1:],85.,88.,90.,91.,92.,93.,94.,96.,99.,
            np.linspace(101.,TIP_X,16),
            TIP_X+TIP_RX*np.sin(np.linspace(0.,np.pi/2-.085,9)[1:])]
    t=(x-LASH_IN)/(LASH_OUT-LASH_IN)
    x,upper,edge=blade(t)
    # Edge, white face and shaded return are physically connected. The curve
    # comes from the same eye master; the only extra coordinate is thickness.
    lens=np.array([(0.,1.35),(.08,2.38),(.5,2.76),(.93,2.32),(1.,1.49),
                   (1.,-.42),(.50,-.65),(0.,-.42)])
    width=np.maximum(upper-edge,.24)
    y = upper[:,None]-width[:,None]*lens[:,0]
    q = orbital(M.band(),np.stack([np.broadcast_to(x[:,None],y.shape),y],-1))
    q[...,2] += lens[:,1]
    # The tall silver crest folds sharply across its return in profile.
    # Split precisely at the two ink boundaries, not through the white face.
    rows=s.grid(M.sheet(q),lambda i,j:'white' if j<4 else 'black',seam=0)
    s.seams.extend((a[4],b[4]) for a,b in zip(rows,rows[1:]))
    for i in range(len(t)-1):
        for j in range(8):
            u,v=lens[j,0],lens[(j+1)%8,0]
            s.uv[8*i+j]=[(u,t[i]),(v,t[i]),(v,t[i+1]),(u,t[i+1])]
    s.ladder(rows[0],'black')
    s.ladder(rows[-1],'black')
    # The illustration has one central accent. The outer edge ends on
    # its own small ellipse; no separate pointed lash meshes cross it.
    return s.mirror()


def globe(side):
    """One watertight globe with an exact latitude at the iris chord."""
    s=Shape(EYES[int(side>0)])
    center=M.centre(side)
    radius=M.eye_radius
    rim=math.asin(M.iris_radius/radius)
    phi=np.r_[np.linspace(0.,rim,9)[1:],np.linspace(rim,np.pi*.5,9)[1:],
              np.linspace(np.pi*.5,np.pi,11)[1:-1]]
    theta=-2*np.pi*np.arange(48)/48
    x,y,z=np.broadcast_arrays(np.sin(phi[:,None])*np.cos(theta),
                               np.sin(phi[:,None])*np.sin(theta),np.cos(phi[:,None]))
    sphere=center+radius*np.stack([x,y,z],-1)
    # The two hemispheres have a single, equatorial cut, never one through
    # the white cross. Distinct material keys let clay previews show the iris.
    ids=[s.add(row) for row in M.sheet(sphere)]
    for i,(a,b) in enumerate(zip(ids,ids[1:])):
        sew(s,a,b,'black' if i<7 else 'white')
    loop_cut(s,ids[15])
    for ring,axis,key in [(ids[0],radius,'black'),(ids[-1],-radius,'white')]:
        tip=s.add([M.sheet(center+[0.,0.,axis])])[0]
        for i,j in zip(ring,ring[1:]+ring[:1]):
            s.face((i,j,tip),key)
    return s


def pivots(objects):
    for obj in objects:
        if obj.name not in EYES:
            continue
        side=-1 if obj.name==EYES[0] else 1
        pivot=Vector(M.sheet(M.centre(side)))*SCALE
        for v in obj.data.vertices:
            v.co-=pivot
        obj.location=pivot
        obj['eye_radius_m']=M.eye_radius*M.k*SCALE
        obj['iris_distance']=M.arm*M.k*SCALE
        obj['iris_radius']=M.iris_radius*M.k*SCALE
        obj['neutral_axis']=[0.,-1.,0.]
        obj['rest_cant_deg']=float(np.degrees(M.rest_angle)*side)
        obj.rotation_euler.z=M.rest_angle*side
