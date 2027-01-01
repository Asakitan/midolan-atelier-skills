"""Fixed orthographic reference scoring, distinct from a renderer A/B change."""
from dataclasses import dataclass
import numpy as np

from charfit.evidence import outline_edges
from charfit.traces import project
from charfit.trace_overlap import trace_overlap
from charfit.camera import Camera
from .visibility import front_map
from .surfaces import first_hit
from .observatory import EYE


def observed(record,name):
    m=record['marks'].get(name)
    if not m:
        raise ValueError('Missing '+name)
    return np.array(m[0],float)


def eye_line(record):
    a,b=[observed(record,'pupil.'+k) for k in 'RL']
    d=np.linalg.norm(b-a)
    if not d>0:
        raise ValueError('Missing eye gauge')
    return (a+b)*.5,float(d),np.degrees(np.arctan2(*(b-a)[::-1]))


def similarity(record,pair):
    center,D,angle=eye_line(record)
    a,b=pair
    v=(b-a)[:2]*[1,-1]
    roll=angle-np.degrees(np.arctan2(v[1],v[0]))
    scale=D/np.linalg.norm(v)
    offset=center-Camera(scale,(0.,0.),0.,0.,roll).project((a+b)*.5)
    return Camera(scale,tuple(offset),0.,0.,roll)


def feature(p,f,xy):
    z=p[:,2].max()+np.ptp(p[:,2])
    distance,idx,_=first_hit(np.array([[*xy,z]]),np.array([[0.,0.,-1.]]),p,f)
    if idx[0]<0:
        raise ValueError('Missing skin below mark')
    return np.array([*xy,z-distance[0]])


@dataclass
class Subject:
    mesh: tuple                  # face, oriented triangles in the head frame
    body: tuple                  # visible surfaces and per-triangle ownership tags
    markers: dict                # 3D correspondences
    center: np.ndarray           # interior point for silhouette queries
    eye_ruler: float

    def eyes(self):
        return np.array([self.markers['pupil.'+s] for s in 'RL'])


def neutral(ed):
    x,tri=ed.p,ed.tri
    skin=tri[ed.skin==1]
    axes=ed.plan['design']
    marks={}
    for name,xy in axes['face_ink'].items():
        marks[name]=feature(x,skin,xy)
    marks['chin']=x[x[:,1]<x[:,1].min()+ed.epsilon].mean(0)
    mid=x[(x[:,1]<0.)&(x[:,1]>-.65*ed.D)]
    marks['tip']=mid[mid[:,2].argmax()]
    for s in EYE:
        marks['in.'+s],marks['out.'+s]=x[ed.rims[s][0,[0,-1]]]
        # The datum for a relief centre is on the *painted* surface.
        mount=np.asarray(ed.plan['eyes'][s]['globe']['mount'])
        marks['pupil.'+s]=ed.centres[s]+axes.get('iris_relief',0.)*mount
    return Subject((x,tri),ed.panel(ed.rest),marks,np.array([0.,0.,0.]),ed.D)


def radial_edge(edges,inside,obs):
    """For connected visible portions of a star-shaped projection.

    Ray direction chooses a query, NOT a pose. Take the last boundary hit
    from the interior so folds of the orbital return do not count as jaw.
    The subsequent comparison is Euclidean point-to-polyline, not radial.
    """
    a,b=np.moveaxis(edges-inside,1,0)
    e=b-a
    d=obs-inside
    t=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    pad=.14
    phi=np.linspace(t.min()-pad,t.max()+pad,int(np.ceil((np.ptp(t)+2*pad)/.001))+1)
    alt=[]
    for block in np.array_split(phi,1+len(phi)//144):
        p,q=np.cos(block)[:,None],np.sin(block)[:,None]
        cross=p*e[:,1]-q*e[:,0]
        valid=abs(cross)>1.e-11
        den=np.where(valid,cross,1.)
        amount=(a[:,0]*q-a[:,1]*p)/den
        dist=(a[:,0]*e[:,1]-a[:,1]*e[:,0])/den
        hits=np.where(valid&(amount>=0.)&(amount<=1.)&(dist>0.),dist,-np.inf)
        alt.append(hits.max(1))
    r=np.concatenate(alt)
    if not np.isfinite(r).all():
        raise ValueError('Lost projected support; inspect the interior and measured arc')
    return inside+r[:,None]*np.c_[np.cos(phi),np.sin(phi)]


def silhouette(subject,record,cam,D,*,exclude=None):
    xy=cam.project(subject.mesh[0])
    seg=outline_edges(xy,subject.mesh[1])
    inside=cam.project(subject.center)
    residuals=[]
    arcs={}
    for key,samples in record['arcs'].items():
        if not samples:
            continue
        obs=np.asarray(samples,float)
        pred=radial_edge(seg,inside,obs)
        test=np.ones(len(obs),bool)
        if exclude is not None:
            test=np.linalg.norm(obs-exclude,axis=1)>.09*D
        if not np.any(test):
            raise ValueError('Entire observed fragment is inside the anchor exclusion')
        dist=project(obs[test],pred).distance_px
        residuals.extend(dist)
        # Continuous overlap uses the full arc; never connect previously
        # separated runs to fill in the missing pixels.
        iou=trace_overlap(obs,pred,radius=.020*D,step=.003*D)['iou']
        arcs[key]=dict(held_indices=np.flatnonzero(test),distance=dist,
                       full_IoU=iou,predicted=pred[::3])
    return dict(arcs=arcs,n=len(residuals),P95_px=np.percentile(residuals,95),
                rms_px=rms(residuals),avg_full_IoU=float(np.mean([
                     a['full_IoU'] for a in arcs.values() if a['full_IoU'] is not None])))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


class First:
    """One aligned first-hit grid. Stored XYZ and poses remain unchanged."""
    def __init__(self,subject,cam,pivot,angle,D,density=800):
        self.origin=np.asarray(pivot)
        t=np.radians(angle)
        self.basis=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
        self.gain=density/D
        self.pixel=np.array([int(1.18*density),int(.663*density)])
        size=tuple(map(int,2*self.pixel+1))
        p,tri,tag=subject.body
        points=p@cam.R.T
        xy=(cam.project(p)-pivot)@self.basis.T
        self.raw=front_map(np.c_[xy[:,0],-xy[:,1],points[:,2]],tri,tag,
                           size,self.gain,self.pixel)[0]

    def xy(self,x,y):
        return self.origin+((np.array([x,y])-self.pixel)/self.gain)@self.basis

    def pixel_xy(self,pt):
        return ((np.asarray(pt)-self.origin)@self.basis.T)*self.gain+self.pixel

    def iris(self,side,rows):
        available=self.raw==EYE[side]+2
        checks=[]
        for a,b in rows:
            (x,y),(u,v)=self.pixel_xy([a,b])
            if abs(y-v)>.018*self.pixel[1]:
                raise ValueError('Use original pigment chords parallel to the observed eye line')
            j=int(round(.5*(y+v)))
            indices=np.flatnonzero(available[j]) if 0<=j<len(available) else []
            if len(indices):
                lo,hi=indices[0]-.5,indices[-1]+.5
                checks.append(dict(pixels=[self.xy(lo,j),self.xy(hi,j)],error_px=[(lo-x)/self.gain,(hi-u)/self.gain]))
            else:
                checks.append(None)
        return checks

    def points(self,record,side,profile):
        tag=EYE[side]
        window=self.raw//10==tag//10
        y,x=np.where(window)
        if not len(x):
            return {}
        eye=observed(record,'pupil.'+side)
        i=int(round(self.pixel_xy(eye)[0]))
        cols=np.flatnonzero(window[:,i])
        pigment=np.flatnonzero(self.raw[:,i]==tag+2)
        px={}
        if len(cols):
            px['up.'+side]=self.xy(i,cols.min()-.5)
        if len(pigment):
            px['low.'+side]=self.xy(i,pigment.max()+.5)
        if profile:
            for name,u in (('in.',x.max() if side=='R' else x.min()),
                           ('out.',x.min() if side=='R' else x.max())):
                px[name+side]=self.xy(u,y[x==u].min())
        return px


def evaluate(subject,record,cam,D,*,profile=False,anchors=(),exclude_chin=False,
             limited=False,tolerance=.05):
    usable={k:v for k,v in record['marks'].items() if v is not None}
    visible=[s for s in EYE if 'pupil.'+s in usable]
    if profile:
        pivot,angle=observed(record,'pupil.'+visible[0]),0.
    else:
        pivot,_,angle=eye_line(record)
    grid=First(subject,cam,pivot,angle,D)
    raw={k:cam.project(pt) for k,pt in subject.markers.items()}
    target=dict(raw)
    if profile:
        target['nose']=raw['tip']
    absent=[]
    checked={}
    pigment=[]
    for side in visible:
        target.update(grid.points(record,side,profile))
        samples=grid.iris(side,record['iris'][side])
        checked[side]=samples
        for i,s in enumerate(samples):
            if s is None:
                absent.append('iris.'+side+'.'+str(i))
            else:
                pigment.extend(s['error_px'])
    values={}
    for key in ['chin','mouth','nose']+[stem+'.'+s for s in visible for stem in ('up','low','in','out')]:
        if key in anchors or key not in usable:
            continue
        if key not in target:
            absent.append(key)
            continue
        err=target[key]-observed(record,key)
        values[key]=dict(error_xy=err,px=np.linalg.norm(err),prediction=target[key])
    mark=rms([entry['px'] for entry in values.values()])
    ink=rms(pigment)
    graph=silhouette(subject,record,cam,D,exclude=observed(record,'chin') if exclude_chin else None)
    flags=[]
    if absent:
        flags.append('missing')
    if graph['n']<(10 if limited else 4) or graph['P95_px']>D*tolerance:
        flags.append('skin')
    if not limited and (mark is None or mark>D*tolerance):
        flags.append('marks')
    if ink is None or ink>D*tolerance or any(not checked[s] for s in visible):
        flags.append('iris')
    return dict(id=record['id'],D_px=D,limit_px=D*tolerance,pose=vars(cam),
                markers=values,raw=raw,marks_rms_px=mark,skin=graph,
                iris_rms_px=ink,rows=checked,missing=absent,failures=flags)
