"""Apply the stored cage solution. Independent of Blender, no I/O."""
import numpy as np
from charfit.frontal import warp


def fitted(p,spec):
    x=warp(p,spec['rails'])
    edit=np.array(spec['offsets'])
    if len(edit):
        use=edit[:,0].astype(int)
        x[use,0]=p[use,0]+edit[:,1]
    return x


def anchors(name,p,controls):
    x,y,z=p.T
    q=-y/controls['height']
    s=np.sign(x)
    new=p.copy()
    if name=='Face':
        return fitted(p,controls)
    if name.startswith(('Hook.','Temple.','Ear.','Tuck.','Under.')):
        layer,side=name.split('.')
        key='hood_'+side if layer=='Hook' else layer
        curve=np.asarray(controls[key])
        dm=np.interp(q,*curve[:,:2].T)
        depth=np.interp(q,curve[:,0],curve[:,2])
        new[:,0]-=s*dm
        new[:,2]+=depth
    elif name=='Neck':
        a,b,top=controls['join']
        new[:,1]=y-(b-top)*np.clip((y-a)/(b-a),0.,1.)**1.17
    return new
