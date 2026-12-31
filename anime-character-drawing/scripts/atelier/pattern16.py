"""A single second cut for the v016 pressure drawing, rig, and painted atlas.

Coordinates are orthographic paper grids, after the established v015 cut.
No Blender, GLB, camera, texture, or screen-space silhouette is read here.
"""
from functools import lru_cache
import numpy as np

import arch16
import cascade_fit16
import crescent16
import earleaf16
import parting16
from hair_dye15 import chart as hair_chart

from balance16 import stocking
import air16
import bloom16
import cape_fit16
import crown_fit16
import cel16
import carriage16
import ease16
import hymme16
import cuff_fit16
import fall16
import fringe_fit16
import hem16
import ink_horn16
import ink_linen16
import waist16
import wing16
import kinetic15
import life16
import lock_fit15
import pattern15
import placket_fit16
import profile16
import plume16
import ruler14 as R
import sidelock16
import scallop16
import tailor_fit16
from cascade import back_paths, shell_sections
from familiar import horn_rings, ear_rings
from fringe import front_paths, sections
from master import M
from proportions import STANDING, shape
from sleeve import panels

linen_edge = ink_linen16.linen_edge
throat = pattern15.throat
frame = carriage16.frame


def _line(name,q):
    if name=='Legs':
        return stocking(q)
    if name in ('HairFront','HairSilk'):
        return plume16.reshape(name,ease16.reshape(name,sidelock16.reshape(name,q)))
    if name in ('HairBack','HairShell'):
        return bloom16.reshape(name,fall16.reshape(name,q))
    if name=='Bangs':
        return fringe_fit16.reshape(name,q)
    if name=='Horns':
        return ink_horn16.reshape(name,q)
    if name=='Ears':
        return profile16.reshape(name,q)
    if name=='Skirt':
        return waist16.lift(hem16.shape(q))
    if name=='Placket':
        q=placket_fit16.reshape(name,q)
    if name in ('Collar','Jabot','Torso','Placket'):
        q=cape_fit16.reshape(name,q)
    if name in ('Sleeves','Torso','Collar'):
        q=tailor_fit16.reshape(name,q)
    if name in ('Torso','Placket'):
        q=wing16.reshape(name,waist16.lift(q))
    if name in ('Sleeves','Cuffs'):
        q=cuff_fit16.reshape(name,q)
    if name in ('Hands','Sleeves','Cuffs'):
        q=carriage16.drop(name,q)
    return q


def reshape(name,q):
    p=_line(name,q)
    if name in ('HairFront','HairSilk','HairShell','Horns'):
        p=crown_fit16.reshape(name,p)
    p=hymme16.fit(name,p)
    if name=='HairBack':
        return cascade_fit16.reshape(air16.reshape(name,p))
    if name=='Bangs':
        return crescent16.reshape(name,p)
    if name in ('HairFront','HairSilk'):
        p=arch16.reshape(name,scallop16.reshape(name,p))
        p=earleaf16.reshape(name,p)
    key=hair_chart(name)[:,3] if name=='HairFront' else 0
    return parting16.reshape(name,p,key)


def skirt():
    return waist16.lift(hem16.design())


def sleeve(q):
    return reshape('Sleeves',q)


def hand(q):
    return reshape('Hands',q)


def fit(q):
    return reshape('Torso',pattern15.fit(q))


def panel(q):
    return reshape('Placket',pattern15.fit(q))


def disc(*args):
    return reshape('Placket',pattern15.disc(*args))


def jabot(q):
    return reshape('Jabot',pattern15.cape(q))


def cape(q):
    return reshape('Collar',pattern15.cape(q))


def locks(name,q):
    return reshape(name,lock_fit15.reshape(name,q))


@lru_cache(maxsize=3)
def bank(name):
    """Cut the whole family once; no tip matching on individual silhouettes.

    A pointed ribbon owns one terminal vertex. The pen needs eight coincident
    copies while the mesh, cast and ticket use just one.
    """
    arcs=back_paths() if name=='HairBack' else [
        path for path in front_paths(None) if (path['group']=='bang')==(name=='Bangs')]
    raw=[]
    for path in arcs:
        full=sections(path).reshape(-1,3)
        raw.append(full[:-7] if path['pointed'] else full)
    fit=R.portrait if name=='Bangs' else R.hair
    points=locks(name,fit(shape(np.concatenate(raw),name)))
    chart=hair_chart(name)
    rows=[]
    i=0
    for path,source in zip(arcs,raw):
        brush=points[i:i+len(source)]
        code=int(chart[i,3])
        if path['pointed']:
            brush=np.vstack([brush,np.broadcast_to(brush[-1],(7,3))])
        rows.append((path,code,brush.reshape(-1,8,3)))
        i+=len(source)
    if i!=len(points) or len(chart)!=i:
        raise ValueError(f'{name}: hair chart does not match the pressure paths')
    return points,rows


def paper_locks(project, groups=('HairBack','HairFront','Bangs')):
    for name in groups:
        for path,_,points in bank(name)[1]:
            yield path,project(points,name)


def _station(name,q):
    q=np.asarray(q)
    return shape(q.reshape(-1,3),name).reshape(q.shape)


def _crown(name,q):
    return reshape(name,R.portrait(_station(name,q)))


def portrait_recut(name,q):
    # Return to the original head chart *before* rotating its plane of view.
    return M.sheet(STANDING.local(hymme16.inverse(_crown(name,q))))


def paths():
    """Samples on actual face sweeps, including the hidden points of the fan."""
    banks={}
    for name,sweep in [('Ears',ear_rings),('Horns',horn_rings)]:
        _,rings,tip=sweep()
        banks[name]=_crown(name,np.vstack([rings[::2,::4].reshape(-1,3),tip]))
    for family in ('HairBack','HairFront','Bangs'):
        banks[family]=bank(family)[0]
    shell=_station('HairShell',shell_sections())
    banks['HairShell']=locks('HairShell',R.hair(shell)).reshape(-1,3)
    return banks


def measurements(cut):
    """Non-redundant controls that are sensitive to a wrong edition or motion."""
    panel=cut['pattern']
    prev=cut['cut15']['measurements']
    rows=paths()
    rows['registration']=np.r_[hymme16.GAIN,hymme16.PIVOT]
    rows['horn_rim']=ink_horn16.rim(np.unique(ink_horn16.chart('Horns')[:,0]))
    from bodice import BUTTONS, BUTTON_PROFILES
    rows['studs']=np.array([[disc(h,r,d,np.arange(16)*np.pi/8)
                             for r,d in BUTTON_PROFILES] for h in BUTTONS])
    for k,name in (('blouse','Torso'),('cape','Collar'),('lapels','Collar'),
                   ('bell','Jabot')):
        rows[k]=reshape(name,np.asarray(prev[k]))
    for name,(raw,_,_) in zip(('Sleeves','Cuffs'),panels()):
        q=_station(name,raw)
        rows[name]=reshape(name,R.carry(q,name))
    rows['Skirt']=reshape('Skirt',np.asarray(panel['skirt']))
    rows['calves']=stocking(np.asarray(panel['leg_lines']))
    rows['digits']=hand(np.asarray(panel['fingers']))
    rows['arms']=carriage16.links()[1]
    rows['expression']=life16.score()
    import ink_eyes16 as eyes
    x,v,_=np.split(eyes.chart('Lashes'),2)[0].T
    t=np.linspace(0.,1.,37)
    rows['lid_path']=np.r_[eyes.meet(t)[0],*eyes.blink_ribbon(x,v),*eyes.closed_ribbon(x,v)]
    for key in cel16.CELS:
        rows[key]=cel16.markers(key)
    for name in kinetic15.MOVES:
        rows[name]=np.array([frame(name,f)['arms'] for f in range(121)])
    return rows
