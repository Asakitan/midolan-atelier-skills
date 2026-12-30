"""Fine loose hairs grow out of the same sampled bundles as the ink drawing."""
import numpy as np

from fringe import front_paths, sections, sweep_axes
from lowpoly import Shape
from paint import _wash, _soft, _fade, rgb


def paths():
    for bundle in front_paths(samples=42):
        name, side = bundle['name'], bundle['side']
        if name not in ('arch','mantle','ear-wing','low-wing','jaw','cheek','collar','turn'):
            continue
        surface = sections(bundle)
        crest = name=='arch'
        inner = name in ('cheek','jaw','collar')
        # Choose a geometric edge in rest space. Tangent extension is independent
        # of the observer. Stay close to the cheek; free more air at the crest.
        outward = np.array((.12*side,-.22,1.) if crest else
                            (-.39*side,-.6,-.32) if inner else (side,-.34,.28))
        index = int(np.argmax(np.mean(surface@outward,axis=0)))
        for j in range(2 if crest or name=='mantle' else 1):
            progress = np.linspace(0.,1.,17 if crest else 14)
            u = (.08+.24*j) if crest else (.34+.11*j)
            distance = (1.05+.69*j if crest else 1.9 if inner else 2.85)
            if name=='mantle':
                distance += .85*j
            end = (.70+.23*j if crest else 1.-.117*j)
            f = u+(end-u)*progress
            # Root, shoulder and end share the parent's station. Resampling
            # the edge by its own length can slide a fine hair off the hook.
            def sample(points):
                return np.column_stack([np.interp(f, bundle['s'], q) for q in points.T])
            center = sample(np.asarray(bundle['points']))
            edge = sample(surface[:,index])
            k = np.sin(progress*np.pi)
            at = _fade(progress,0.,.22)*_fade(progress,1.,.79)
            # The two arcs leave the crown at different heights and meet it
            # again before the temple, rather than tracing parallel halos.
            offset = outward*(distance*k**1.55*(1.+(.37-.59*j)*np.cos(np.pi*progress)))[:,None]
            offset[:,1]-=(.53+.85*j)*k
            if name=='cheek':
                # Lay the stray hair back onto its own lock at eye height.
                # Otherwise the line cuts the soft cap, even with no collision.
                from master import M
                level=M.eye_y+(M.sheet_eye_z-edge[:,2])/M.k
                clear=np.exp(-((level-61.)/24.)**2)
                offset[:,0]*=1.-.97*clear
            path = center+(edge-center)*at[:,None]+offset
            width = (.29 if j else .44 if crest else .51) * k**.89
            yield path,width,crest


def threads():
    s=Shape('HairSilk')
    for path,width,crest in paths():
        across,front=sweep_axes(path,np.tile([0.,-1.,.1],(len(path),1)))
        a=np.arange(4)*np.pi*.5
        rows = path[:,None,:]+.5*width[:,None,None]*(
            across[:,None,:]*np.cos(a)[None,:,None]+.80*front[:,None,:]*np.sin(a)[None,:,None])
        dye='white' if crest else 'hair'
        ids=s.grid(rows[1:-1],dye)
        s.tip(ids[0],path[0],dye)
        s.tip(ids[-1],path[-1],dye)
    return s


def thread_ink(c,m,x,y,z,u,v):
    c[:]=rgb('#bcaec6' if m!='white' else '#ddd6e4')
    _wash(c,rgb('#fffdfb'),(.46+.46*_soft(v-.37,.24))*_soft(u-.22,.17))
    _wash(c,rgb('#786b86'),.65*_soft(u-.61,.20))
