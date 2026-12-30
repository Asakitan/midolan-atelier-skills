"""The overlaid paper pattern, independent of the Blender build.

First sheet: torso, stand, hair paths, and the exact contour of the throat.
Second sheet: each moving limb in the same units with footfall and panel guides.
"""
import numpy as np

import blouse14
from cascade import back_paths
from fringe import front_paths, sections
from finger_rig import LITTLE15
import kinetic15 as K
import linen
import lock_fit15
from proportions import shape
import ruler14 as R
from stride_skirt15 import panels
import yoke_fit15

linen_edge = blouse14.linen_edge


def fit(points):
    return yoke_fit15.reshape('Torso',blouse14.fit(points))


def cape(points):
    return yoke_fit15.cape(blouse14.cape(points))


def disc(*args):
    return yoke_fit15.reshape('Placket',blouse14.disc(*args))


def throat():
    a = np.arange(24)*np.pi/12
    profiles = ((616,16,-18,19),(627,15.1,-17.5,19),(640,15,-18,20),
                (655,16.5,-19,22),(669,21,-20,25))
    q = np.array([np.stack([x*np.sin(a),(u+v)/2-(v-u)/2*np.cos(a),z+0*a],-1)
                  for z,x,u,v in profiles])
    p = shape(q.reshape(-1,3),'Neck').reshape(q.shape)
    p += R.rise(p[...,2:],677.,707.)*(R.portrait(p)-p)
    return yoke_fit15.reshape('Neck',p)


def ink_roll():
    """Record real measured points, not arbitrary version identifiers."""
    def garment(name, rows):
        q = np.asarray(rows)
        return cape(shape(q.reshape(-1,3),name).reshape(q.shape))

    def locks(name, paths):
        banks = []
        for path in paths:
            q = sections(path)
            arc = q[[0,len(q)//2,-3,-2,-1]][:,[0,2,4]]
            base = shape(arc.reshape(-1,3),name).reshape(arc.shape)
            banks.append(lock_fit15.reshape(name,R.hair(base)))
        return np.array(banks)

    v = np.linspace(0.,1.,7)
    return {'throat':throat(),
            'cape':garment('Collar',[[linen.cape(t,a) for a in np.arange(40)*np.pi/20]
                                    for t in (0.,.17,.62,.96,1.)]),
            'lapels':garment('Collar',[[linen.lapel(s,t) for t in v] for s in v]),
            'bell':garment('Jabot',[[linen.rim(row,a) for a in np.arange(16)*np.pi/8]
                                    for row in linen.BELL]),
            'temple':locks('HairFront',(p for p in front_paths(None) if p['group']=='side')),
            'back':locks('HairBack',back_paths())}


def poses(name):
    """Per tick: facing, mileage, supports, all limb joints and moving hem."""
    track=[]
    for tick in range(121):
        d=K.frame(name,tick)
        s=d['s']
        hem=panels(name,tick,s,K.pelvis_knees(d))
        track.append(np.concatenate([np.array([s['heading'],s['distance'],
                                               *[s['feet'][side][3] for side in K.SIDES]]),
                                     *(d[k].ravel() for k in ('arms','hips','knees','ankles','eyes')),
                                     *(np.r_[d['a']['arms'][side][-2],d['a']['arms'][side][-1],d['a']['opposition'][side]]
                                       for side in K.SIDES),
                                     *(np.asarray(d['a'][k]) for k in ('spine','chest','neck','head','gaze')),
                                     hem.ravel()]))
    return np.array(track)


def extension(panels14):
    measurements = ink_roll()
    measurements['little_web'] = np.array(LITTLE15)
    measurements['blouse'] = yoke_fit15.reshape('Torso',panels14)
    measurements.update({name:poses(name) for name in K.MOVES})
    return measurements
