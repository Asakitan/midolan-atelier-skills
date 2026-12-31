"""Bind the ink edition to a fresh v012 neutral, after measuring the drawings."""
import numpy as np

import contour16
import bpy
from lowpoly import SCALE
import hymme16 as H
import pattern16
import refit14
import refit15
import surface16


PARTS=(*H.PORTRAIT,'EyeLeft','EyeRight','HairBack','HairShell','HairFront','HairSilk',
       'Torso','Placket','Jabot','Collar','Skirt','Legs','Sleeves','Cuffs','Hands')


def fit(scene,plan):
    stamp=plan.get('cut16',{})
    if stamp.get('schema')!='midolan.ink/16':
        raise ValueError('Use ruler_book16.py to draw the registered ink edition first')
    samples=stamp['measurements']

    def check(key,q):
        p=np.asarray(samples[key])
        if p.shape!=q.shape or not np.allclose(q,p,atol=.001,rtol=0.):
            raise ValueError(f'{key}: redraw the sheet before rigging; check both standing axes')
        return p

    for key,value in pattern16.measurements(plan).items():
        check(key,value)
    base=refit15.fit(scene,plan)
    for name in PARTS:
        ob=scene.objects[name]
        points=pattern16.reshape(name,refit14.vertices(ob))
        if name in ('Cuffs','Sleeves'):
            # Positive arm, then mirror. The unticked inside return is generated
            # by the sleeve cutter; it is not a duplicate of the outer panel.
            n=len(samples[name])
            for panel,sign in zip(np.split(points,2),(1.,-1.)):
                check(name,panel[:n*40].reshape(n,40,3)*[sign,1.,1.])
        elif name in ('HairBack','HairFront','HairShell','Bangs'):
            check(name,points)
        elif name=='Skirt':
            check(name,points.reshape(20,80,3))
        elif name=='Placket':
            check('studs',points[-320:].reshape(4,5,16,3))
        elif name=='Torso':
            check('blouse',points.reshape(-1,56,3))
        refit14._place(ob,points)
    head=scene.objects['Head']
    head['cranium_origin_m']=(H.enlarge(np.asarray(head['cranium_origin_m'])/SCALE)*SCALE).tolist()
    head['sphere_radius_m']*=H.GAIN
    original=head['eye_line_m']
    head['eye_line_m']=float(H.enlarge([0.,0.,original/SCALE])[2]*SCALE)
    scene.objects['GazeTarget'].location.z+=head['eye_line_m']-original
    for eye in ('EyeLeft','EyeRight'):
        ob=scene.objects[eye]
        for field in ('eye_radius_m','iris_radius','iris_distance'):
            ob[field]*=H.GAIN
        m=ob.matrix_world.copy()
        m.translation=H.enlarge(np.asarray(m.translation)/SCALE)*SCALE
        ob.matrix_world=m
    bpy.context.view_layer.update()
    axes=check('digits',pattern16.hand(np.asarray(base['finger_axes'])))
    # A second editable crest on the same 896 lash vertices. Closed at I00
    # only; the ordinary blink and wink keep their directional rig weights.
    import blink_rig, lid_hymme16
    face=head.data
    face.calc_loop_triangles()
    triangles=np.array([t.vertices[:] for t in face.loop_triangles])
    lashes=scene.objects['Lashes']
    points=refit14.vertices(lashes)
    delta=lid_hymme16.closed_delta(refit14.vertices(head),triangles,points,blink_rig)
    lashes.shape_key_add(name='Basis',from_mix=False)
    key=lashes.shape_key_add(name='I00',from_mix=False)
    key.data.foreach_set('co',np.ascontiguousarray((points+delta)*SCALE,dtype='f').ravel())
    contour16.apply(scene)
    surface16.paper_light()
    return {**base,'atelier_edition':16,'arm':samples['arms'],'finger_axes':axes.tolist()}
