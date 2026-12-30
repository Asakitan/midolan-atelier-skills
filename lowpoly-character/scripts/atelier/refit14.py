"""Retarget just the v014 tailoring before binding the standing character.

The original 143 channels stay editable, with 32 extra sleeve carriers.
The fitted ticket comes from the mathematical drawing, never a posed mesh.
"""
from math import radians

import numpy as np
from mathutils import Quaternion

import drape14
import blouse14
import grace
import bpy
import hand_fit14
import ruler14
from lowpoly import SCALE
from motion_plan import window


def vertices(ob):
    data = np.empty(3*len(ob.data.vertices), 'f')
    ob.data.vertices.foreach_get('co', data)
    return data.reshape(-1, 3).astype(float)/SCALE


def _place(ob, pts):
    if pts.shape != (len(ob.data.vertices), 3) or not np.isfinite(pts).all():
        raise ValueError(f'{ob.name}: incompatible standing points')
    data = np.ascontiguousarray(pts*SCALE, dtype='f')
    ob.data.vertices.foreach_set('co', data.ravel())
    ob.data.update()


def _portrait(scene):
    # One similarity on lids, eye pivots and face. The long fall stays put.
    for key in ('Head','Horns','Ears','Lashes','Bangs'):
        ob=scene.objects[key]
        _place(ob, ruler14.portrait(vertices(ob)))
    for key in ('HairFront','HairSilk','HairShell','HairBack'):
        ob=scene.objects[key]
        _place(ob, ruler14.hair(vertices(ob)))
    h=scene.objects['Head']
    h['sphere_radius_m']*=ruler14.HEAD_SCALE
    c=ruler14.portrait(np.array(h['cranium_origin_m'])/SCALE)
    h['cranium_origin_m']=(c*SCALE).tolist()
    old=h['eye_line_m']
    h['eye_line_m']=float(ruler14.portrait([0.,0.,old/SCALE])[2]*SCALE)
    scene.objects['GazeTarget'].location.z+=h['eye_line_m']-old
    for key in ('EyeLeft','EyeRight'):
        ob=scene.objects[key]
        _place(ob, vertices(ob)*ruler14.HEAD_SCALE)
        for field in ('eye_radius_m','iris_radius','iris_distance'):
            ob[field]*=ruler14.HEAD_SCALE
        m=ob.matrix_world.copy()
        m.translation=ruler14.portrait(np.array(m.translation)/SCALE)*SCALE
        ob.matrix_world=m
    n=scene.objects['Neck']
    p=vertices(n)
    u=ruler14.rise(p[:,2:],677.,707.)
    _place(n,p+u*(ruler14.portrait(p)-p))
    bpy.context.view_layer.update()


def fit(scene, plan):
    """Build from the original six-bone rest and the new drawing ticket."""
    ticket=plan.get('pattern',{})
    if ticket.get('schema')!='midolan.cut/14':
        raise ValueError('Draw the complete proportional study with ruler_book14.py first')

    def confirm(key, points):
        err=float(np.max(np.abs(np.asarray(ticket[key])-points)))
        if err>.001:
            raise ValueError(f'{key}: {err:.5f} grids from the draft, redraw the actual cut')
    for key,value in (('scale',ruler14.HEAD_SCALE),('pivot',ruler14.PIVOT),
                      ('arm',ruler14.links()[1]),('rotations',ruler14.ARM_ANGLES)):
        confirm(key,value)
    legs, hands, skirt = [scene.objects[k] for k in ('Legs', 'Hands', 'Skirt')]
    before=vertices(legs)
    after=ruler14.legs(before)
    support=before[:,2]<=2.65
    if (not np.array_equal(before[support], after[support])
            or np.any(before[:,0]*after[:,0]<=0.)):
        raise ValueError('Maintain the sole support contacts and laterality')
    from foot_plan import rails
    confirm('leg_lines',ruler14.legs(rails(plan['foot']['extra']))[::4,::12])
    torso=blouse14.fit(vertices(scene.objects['Torso']))
    confirm('panels',torso.reshape(-1,56,3))
    palm, axes=hand_fit14.reshape(vertices(hands),np.asarray(plan['finger_axes']))
    palm, axes=grace.settle(*hand_fit14.centered(palm,axes))
    palm=ruler14.carry(palm,'Hands')
    axes=ruler14.carry(axes,'Hands')
    confirm('fingers',axes)
    confirm('skirt',drape14.reshape(vertices(skirt)).reshape(20,80,3))
    _portrait(scene)
    _place(legs,after)
    _place(scene.objects['Torso'],np.array(ticket['panels']).reshape(-1,3))
    _place(skirt,np.array(ticket['skirt']).reshape(-1,3))
    _place(hands,palm)
    for name in ('Sleeves','Cuffs'):
        _place(scene.objects[name],ruler14.carry(vertices(scene.objects[name]),name))
    for name in ('Collar','Jabot'):
        _place(scene.objects[name],blouse14.cape(vertices(scene.objects[name])))
    trim=scene.objects['Placket']
    _place(trim,blouse14.panels(vertices(trim)))
    skirt['hem_edge_ring']=int(drape14.HEM)
    return {**plan, 'arm':ticket['arm'], 'finger_axes':ticket['fingers'],
            'hem_edge_ring':int(drape14.HEM), 'glove_profile':'vaulted', 'tailor_cloth':True}


def hang(bones,plan):
    """Move wrist, elbow and hand once. Shoulder is a hard constraint."""
    from mathutils import Vector
    for side,sign in (('L',1.),('R',-1.)):
        pivots=np.asarray(plan['arm'])*[sign,1.,1.]
        for i,name in enumerate(('UpperArm','Forearm','Hand')):
            bone=bones[name+'.'+side]
            bone.head=Vector(pivots[i])*SCALE
            bone.tail=Vector(pivots[i+1])*SCALE


def retarget(world,name,f):
    """Transport the fitted bind basis during lift to retain the world targets."""
    from motion_plan import rxyz
    for side,sign in (('L',1.),('R',-1.)):
        if name=='Wave' and side=='R':
            t=window(f,3.,29.,92.,118.)
        elif name=='Peace' and side=='L':
            t=window(f,4.,36.,90.,117.)
        else:
            continue
        for k,angles in zip(('UpperArm','Forearm','Hand'),ruler14.ARM_ANGLES):
            m=world[k+'.'+side]
            m[:3,:3]=m[:3,:3]@rxyz(*(angles*[1.,sign,sign]*t)).T


# Per-link correction (flexion X, fan Z), degrees. These are relative to the
# v013 action tracks, not rest rotations or limits for manual finger posing.
_WAVE = {
    'Thumb':  ((1., 2.2), (-1.6, -1.), (-1., -.6)),
    'Index':  ((-.5, 2.4), (0., .8), (0., 2.)),
    'Middle': ((-.45, 0.), (-.8, .5), (-1.25, 0.)),
    'Ring':   ((0., -.7), (.5, 0.), (-.3, 1.)),
    'Little': ((.45, -.9), (.75, 0.), (.6, .3)),
}
_V = {
    'Thumb':  ((11.6, -18.), (-7.8, -12.5), (-14.6, -5.5)),
    'Index':  ((-3., 2.7), (-4., 2.4), (-2., 2.4)),
    'Middle': ((-1.5, -3.9), (-2., 0.), (-2., 1.2)),
    'Ring':   ((6., 2.), (1.92, .5), (-2.58, .8)),
    'Little': ((6.6, 4.), (1.98, .5), (-3.78, -.5)),
}


def gesture(rig, name, f):
    """Give the wider glove an open thumb saddle and a readable V.

    The near thumb link seats the pad just in front of the folded ring
    finger. Extending the two distal links avoids hooking the tip into the
    palm. Feather the adjustment to zero before the release into neutral.
    """
    if name == 'Wave':
        table, side, sign, t = _WAVE, 'R', -1., window(f,18,40,86,104)
    elif name == 'Peace':
        table, side, sign, t = _V, 'L', 1., window(f,27,47,83,103)
    else:
        return
    if t == 0.:
        return
    for digit, links in table.items():
        for i, (bend, fan) in enumerate(links, 1):
            pb = rig.pose.bones[f'{digit}.{i:02d}.{side}']
            qx = Quaternion((1.,0.,0.), radians(t*bend))
            qz = Quaternion((0.,0.,1.), radians(t*sign*fan))
            pb.rotation_quaternion = (qz @ pb.rotation_quaternion @ qx).normalized()
