"""Two-dimensional silver washes derived from the neutral atlas surface."""
from functools import lru_cache

import numpy as np

import hymme16
import ink_hair16 as dye
from fringe import front_paths


@lru_cache(maxsize=1)
def _cards():
    # The sign is a lock ID. The angular direction is not mirrored.
    locks = [r for r in front_paths(None) if r['group']=='bang']
    return {r['name']:(i+1)*r['side'] for i,r in enumerate(locks)}


@lru_cache(maxsize=11)
def _tones(name):
    """Use the same quadratic lens as tresses.ribbon, in the dye frame."""
    key = _cards()[name]
    s,ring = dye._sweeps('Bangs')[key]
    q = hymme16.register('Bangs',ring)
    v = np.linspace(s[np.argmax(q[:,2,2])],.996,31)
    u = np.linspace(0.,1.,33)
    def meridian(j):
        return np.column_stack([np.interp(v,s,c) for c in q[:,j].T])[:,None]
    a,m,b = map(meridian,(0,2,4))
    h = 4.*u*(1.-u)
    p = a+(b-a)*u[:,None]+(m-.5*(a+b))*h[:,None]
    n = np.cross(*np.gradient(p,axis=(0,1)))
    n /= np.linalg.norm(n,axis=-1,keepdims=True).clip(1e-8)
    c = np.broadcast_to(dye.SILVER,p.shape).copy()
    fields = np.broadcast_arrays(u,v[:,None],h,key)
    dye._fringe_volume(c.reshape(-1,3),p.reshape(-1,3),n.reshape(-1,3),
                       *(field.ravel() for field in fields))
    return u,v,c


def fringe_light(p,lock,line,cut,surface,stage,layer):
    """One broad wash, two turning planes and the occasional long return."""
    u,v,c = _tones(lock['name'])
    ray = surface(np.full_like(v,.5),v)
    d = ray[-1]-ray[0]
    f = np.maximum.accumulate(np.clip((ray-ray[0])@d/max(1.e-8,d@d),0.,1.))
    def sweep(z,rgb,path,alpha):
        swatches = ['#'+bytes(color).hex() for color in np.rint(255.*rgb).astype(np.uint8)]
        shade = p.wash(ray[0],ray[-1],list(zip(f,swatches)))
        p.fill(stage,layer+z,path,shade,swatch=swatches[len(f)//2],
               clip=cut if z else None,alpha=alpha)

    base = np.median(c,axis=1)
    sweep(0.,base,line,1.)
    # Match area and centre of pressure in material space. Leaving the
    # small changes to the base wash avoids striping a single silver plane.
    dark = np.maximum(0.,base[:,1,None]-c[:,:,1])
    light = np.maximum(0.,c[:,:,1]-dye.SILVER[1])
    for i,w in enumerate((dark*(u<.5),dark*(u>.5),light)):
        peak = w.max(1)
        if peak.max()<2./255.:
            continue
        mass = w.sum(1)
        width = mass/(len(u)-1)/np.maximum(peak,5./255.)
        if i==2:
            mid = (w@u)/mass.clip(1.e-12)
            mid = np.interp(v,v[peak>0],mid[peak>0])
            left,right = mid-width*.54,mid+width*.54
        elif i==1:
            left,right = 1.-width,np.ones_like(v)
        else:
            left,right = np.zeros_like(v),width
        strip = np.vstack([surface(left.clip(0.,1.),v),surface(right.clip(0.,1.),v)[::-1]])
        col = c[np.arange(len(v)),np.argmax(w,axis=1)]
        sweep(.01+.01*i,col,strip,.76 if i<2 else .84)
