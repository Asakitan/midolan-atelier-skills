"""Soft key occlusion in the neutral head chart. No view-space or bitmap input.

A ray from P towards a light (a, -1, b) keeps (X+aY, Z+bY) constant.
Each light sample sees the nearest of the overlapping hair triangles once.
Average coverage, not colours: several leaves cannot stack several dark bands.
"""
from functools import lru_cache
import numpy as np
from ruler14 import rise
import hymme16


# Keep the complete temple and crown strokes; exclude the four receding fans.
_TEMPLE = {'mantle','ear-wing','collar','jaw','cheek','cheek-silk',
           'arch','arch-silk','arch-thread'}


def _indices(count, pointed):
    """Match the standing cage's outward winding and its 0-to-2 diagonals."""
    ring = np.arange(count*8, dtype=np.int32).reshape(count, 8)
    j, k = ring[:-1], np.roll(ring[:-1], -1, axis=1)
    strips = np.stack((j,j+8,k+8,j,k+8,k), axis=-1).reshape(-1, 3)
    root = [[7,0,1],[7,1,2],[7,2,6],[6,2,3],[6,3,5],[5,3,4]]
    if pointed:
        tip = np.stack([ring[-1],np.full(8,count*8),np.roll(ring[-1],-1)], axis=1)
    else:
        tip = ring[-1,0] + np.array([[0,7,1],[1,7,6],[1,6,2],[2,6,5],[2,5,3],[3,5,4]])
    return np.vstack((strips,root,tip)).astype(np.int32)


def sheets(*, all_front=False):
    """Yield ((object, signed lock ID), D44.1 xyz, local triangle indices).

    Keys match hair_dye15.chart. Restore the model with hymme16.fit(name, xyz).
    The last ring of a pointed lens collapses to one shared tip.
    """
    import pattern16

    for name in ('Bangs','HairFront'):
        for lock,key,rings in pattern16.bank(name)[1]:
            if name!='Bangs' and not all_front and lock['name'] not in _TEMPLE:
                continue
            pointed=lock['pointed']
            n=len(rings)-int(pointed)
            p=rings.reshape(-1,3)
            body=p[:-7] if pointed else p
            yield (name,key),hymme16.register(name,body),_indices(n,pointed)


# Immutable in the head frame; amplitudes are slopes, not screen offsets.
KEY=(-.15,.362)
SPREAD=(.22,.192)
# The frontward band and the two turning planes are the only receivers.
LEFT,LOW=-82.,625.
NX,NZ=984,1212
DENSITY=6.


def _light(triangles,a,b):
    """Store depth towards the front in the light's two shear coordinates."""
    x,y,z=np.moveaxis(triangles,-1,0)
    u=(x+a*y-LEFT)*DENSITY
    v=(z+b*y-LOW)*DENSITY
    box=np.stack((np.ceil(u.min(1)),np.floor(u.max(1)),
                  np.ceil(v.min(1)),np.floor(v.max(1))),1).astype(np.int32)
    box[:,0]=np.maximum(box[:,0],0)
    box[:,1]=np.minimum(box[:,1],NX-1)
    box[:,2]=np.maximum(box[:,2],0)
    box[:,3]=np.minimum(box[:,3],NZ-1)
    image=np.full((NZ,NX),-1.e3,np.float32)
    for (i,j,k,l),xx,yy,d in zip(box,u,v,-y):
        if i>j or k>l:
            continue
        r,s=xx[1:]-xx[0]
        t,w=yy[1:]-yy[0]
        det=r*w-s*t
        if abs(det)<1.e-9:
            continue
        u0=np.arange(i,j+1)-xx[0]
        v0=np.arange(k,l+1)[:,None]-yy[0]
        f=(w*u0-s*v0)/det
        g=(r*v0-t*u0)/det
        inside=(f>=-1.e-8)&(g>=-1.e-8)&(f+g<=1.00000001)
        view=image[k:l+1,i:j+1]
        depth=d[0]+f*(d[1]-d[0])+g*(d[2]-d[0])
        np.maximum(view,depth,out=view,where=inside)
    return image


def _disk(centre,spread):
    yield centre[0],centre[1],.12
    # A broad sky, not a duplicated vertical drop. The inner taps dominate.
    for n,r,offset,load in ((5,.475,.29,.51),(9,.96,.11,.37)):
        for theta in offset+np.arange(n)*(2.*np.pi/n):
            yield (centre[0]+spread[0]*r*np.cos(theta),
                   centre[1]+spread[1]*r*np.sin(theta),load/n)


class Fringe:
    def __init__(self,triangles,*,centre=KEY,spread=SPREAD):
        t=np.asarray(triangles,dtype=np.float64)
        keep=(t[:,:,1].min(1)<-9.) & (t[:,:,2].max(1)>690.)
        t=t[keep]
        if not len(t):
            raise ValueError('Expected forehead sweeps in head coordinates')
        self.maps=[(a,b,w,_light(t,a,b)) for a,b,w in _disk(centre,spread)]
        # Wide fill recovers a little ambient occlusion between two leaves.
        # It has no control over the position of the main cast edge.
        self.sky=[(a,b,1./6,_light(t,a,b)) for x,b in ((.66,.10),(.60,.55),(.29,.88))
                  for a in (-x,x)]

    def fall(self,points):
        """Soft occlusion and a short contact term, both in [0,1]."""
        x,y,z=points.T
        active=(y<-4.)&(z>696.)&(z<813.)&(np.abs(x)<62.)
        shade=np.zeros_like(x)
        contact=np.zeros_like(x)
        if not np.any(active):
            return shade,contact
        x,y,z=(p[active] for p in (x,y,z))
        def sample(maps):
            total=np.zeros_like(x)
            root=np.zeros_like(x)
            for a,b,w,image in maps:
                u=(x+a*y-LEFT)*DENSITY
                v=(z+b*y-LOW)*DENSITY
                i=np.clip(u.astype(np.int32),0,NX-2)
                j=np.clip(v.astype(np.int32),0,NZ-2)
                h=u-i
                k=v-j
                w=w*((abs(h-.5)<=.5)&(abs(k-.5)<=.5))
                length=np.sqrt(1.+a*a+b*b)
                # Interpolate coverage, never the depths of disjoint strands.
                for di,dj,mass in ((0,0,(1.-h)*(1.-k)),(1,0,h*(1.-k)),
                                   (0,1,(1.-h)*k),(1,1,h*k)):
                    separation=(image[j+dj,i+di]+y)*length
                    hit=w*mass*rise(separation,.06,.39)
                    total+=hit*rise(separation,28.,9.)
                    root+=hit*rise(separation,14.,1.8)
            return total,root
        main,near=sample(self.maps)
        fill,close=sample(self.sky)
        shade[active]=main+(1.-main)*(.23*fill+.16*close)
        contact[active]=near
        return shade,contact


@lru_cache(maxsize=1)
def keylight():
    """Build once per drawing/bake from the actual closed lens strips."""
    return Fringe(np.vstack([vertices[faces] for _,vertices,faces in sheets()]))
