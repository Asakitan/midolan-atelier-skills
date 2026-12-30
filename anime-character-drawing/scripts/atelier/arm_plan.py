"""One shoulder / elbow / wrist / palm chain for the posed cloth and the hand.

All anchors are in standing sheet coordinates (+X right, +Y back, +Z up).
AIST 1991–92 table 6-12 supplies relative drops, not world-space joints.
The user chose hands beside the skirt rather than the forward-reaching
pose of the turnaround. Change the carrier, not the projecting folds.
"""
import numpy as np

from master import ease
from proportions import height, neutral, shape

SHOULDER = np.array([47.6, 4.1, float(height(607.))])
DROPS = np.array([287.2, 220.8, 164.9])
ELBOW_Z, WRIST_Z = SHOULDER[2] - (SHOULDER[2]-360.) * np.cumsum(DROPS[:2]) / DROPS.sum()
ELBOW = np.array([72.4, 6.55, ELBOW_Z])
WRIST = np.array([101.4, -.95, WRIST_Z])
PALM = np.array([106.9, -3.15, float(height(350.))])
JOINTS = np.array([SHOULDER, ELBOW, WRIST, PALM])
BINDING = 453.
HEM = 407.25
SEGMENTS = ('UpperArm','Forearm','Hand')


def _spine():
    """Exact straight spans and local tangent fillets through the landmarks."""
    d = SHOULDER[2] - JOINTS[:,2]
    v = np.diff(JOINTS,axis=0) / np.diff(d)[:,None]
    rows = [(0., SHOULDER, v[0])]
    for i,rad in ((1,17.),(2,9.)):
        a,b=v[i-1],v[i]
        rows.extend([(d[i]-rad,JOINTS[i]-rad*a,a),
                     (d[i],JOINTS[i],(a+b)/2.),
                     (d[i]+rad,JOINTS[i]+rad*b,b)])
    rows.append((d[-1],PALM,v[-1]))
    return tuple(map(np.asarray,zip(*rows)))


_DIST, _P, _V = _spine()


def spine(up):
    """Continuous centre and derivative with respect to downward distance."""
    d=SHOULDER[2]-np.asarray(up)
    i=np.clip(np.searchsorted(_DIST,d)-1,0,len(_P)-2)
    step=(_DIST[i+1]-_DIST[i])[...,None]
    t=(d-_DIST[i])[...,None]/step
    a,b=_P[i],_P[i+1]
    va,vb=_V[i],_V[i+1]
    p=a+(b-a)*t*t*(3.-2.*t)+step*t*(1.-t)*((1.-t)*va-t*vb)
    v=(b-a)*6.*t*(1.-t)/step+(1.-t)*(1.-3.*t)*va+t*(3.*t-2.)*vb
    return p,v


def grasp_transform(template):
    """Rotate the local rest-grasp ray onto the chosen wrist-to-palm ray."""
    centres=shape(np.asarray(template)[:,[1,2,0]],'Hands')
    wrist=np.array([np.interp(WRIST_Z,centres[::-1,2],v[::-1]) for v in centres.T])
    u,v=centres[-1]-wrist,PALM-WRIST
    u/=np.linalg.norm(u)
    v/=np.linalg.norm(v)
    x,y,z=np.cross(u,v)
    k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    rot=np.eye(3)+k+(k@k)/(1.+u@v)
    # A small turn toward the outside of the skirt leaves the thumb
    # readable from the front. It does not change the wrist-to-palm ray.
    x,y,z=v
    cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    angle=np.deg2rad(9.)
    roll=np.eye(3)+np.sin(angle)*cross+(1.-np.cos(angle))*(cross@cross)
    return centres,roll@rot


def mount_hand(vertices, template):
    """Seat the covered forearm on the shared spine. Preserve the entire grasp.

    The crease, thenar bridge, webs and tips turn rigidly in fitted
    space. Only the four hidden forearm rings blend onto the new carrier.
    """
    centres,rot=grasp_transform(template)
    raw=shape(np.asarray(vertices,dtype=float),'Hands')
    points=(raw-centres[-1])@rot.T+PALM
    centres=(centres-centres[-1])@rot.T+PALM
    high=points[:,2]>centres[4,2]+1.e-5
    z=points[high,2]
    old=np.column_stack([np.interp(z,centres[::-1,2],c[::-1]) for c in centres[:,:2].T])
    arm=spine(z)[0][:,:2]
    points[high,:2]+=ease(z,centres[4,2],centres[2,2])[:,None]*(arm-old)
    return list(map(tuple,neutral(*points.T)))
