"""Sew the authored upper-body and long-lock sheets over the v014 body pattern."""
import numpy as np

import lock_fit15
import pattern15
import refit14
import yoke_fit15


def fit(scene, plan):
    stamp=plan.get('cut15',{})
    if stamp.get('schema')!='midolan.motion/15':
        raise ValueError('Issue a full standing and stride pattern with ruler_book15.py')
    ink=stamp['measurements']

    def check(name,q):
        p=np.asarray(ink[name])
        if p.shape!=q.shape or not np.allclose(q,p,atol=.001,rtol=0.):
            raise ValueError(f'{name}: the brush and the binding disagree; redraw this cut')
        return p

    for name,profile in pattern15.extension(plan['pattern']['panels']).items():
        check(name,profile)
    plan=refit14.fit(scene,plan)
    for name in ('Torso','Neck','Placket','Collar','Jabot','HairShell','HairBack','HairFront','HairSilk'):
        ob=scene.objects[name]
        pen=lock_fit15 if name.startswith('Hair') else yoke_fit15
        pts=pen.reshape(name,refit14.vertices(ob))
        if name in ('Torso','Neck'):
            tag,cols=('blouse',56) if name=='Torso' else ('throat',24)
            pts=check(tag,pts.reshape(-1,cols,3)).reshape(-1,3)
        refit14._place(ob,pts)
    return {**plan,'kinetic_version':15}
