"""Kinematic hair follow on the standing mesh. No drivers or simulation cache."""
from math import hypot, radians

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from lowpoly import SCALE
from master import ease


CHAIN = ('HairNape', 'HairUpper', 'HairMiddle', 'HairTail')
_PATH = ((0, 54, 704), (0, 75, 619), (0, 98, 522), (0, 118, 411), (0, 122, 295))
_SIDES = ((1, 'L'), (-1, 'R'))
_WING = ((58, 77, 634), (116, 132, 508), (104, 103, 350))


def build(rig, plan):
    """Keep the chain parented but not connected: the baked counter-turn
    needs a small local translation as well as a rotation at each joint.
    """
    bones = rig.data.edit_bones
    parent = bones['Head']
    for name, a, b in zip(CHAIN, _PATH, _PATH[1:]):
        bone = bones.new(name)
        bone.head, bone.tail = Vector(a)*SCALE, Vector(b)*SCALE
        bone.parent = parent
        bone.use_deform = True
        bone.align_roll(Vector((0., 1., 0.)))
        parent = bone
    for sign, side in _SIDES:
        parent = bones['HairUpper']
        for part, a, b in zip(('HairSweep', 'HairTip'), _WING, _WING[1:]):
            bone = bones.new(part+'.'+side)
            bone.head = Vector((sign*a[0], *a[1:]))*SCALE
            bone.tail = Vector((sign*b[0], *b[1:]))*SCALE
            bone.parent = parent
            bone.use_deform = True
            bone.align_roll(Vector((0., 1., 0.)))
            parent = bone
        bone = bones.new('HairTemple.'+side)
        bone.head = Vector((55.*sign, -7., 681.))*SCALE
        bone.tail = Vector((49.*sign, -18., 661.))*SCALE
        if plan.get('kinetic_version')==15:
            bone.head = Vector((42.*sign,-19.,691.))*SCALE
            bone.tail = Vector((28.*sign,-33.,665.))*SCALE
        bone.parent = bones['Chest']
        bone.use_deform = True
        bone.align_roll(Vector((sign, 0., 0.)))


def _assign(ob, name, weight):
    group = ob.vertex_groups.new(name=name)
    for i in np.flatnonzero(weight > 0.):
        group.add([int(i)], float(weight[i]), 'REPLACE')


def weights(rig, plan):
    """A shared spatial field, including hidden cap vertices and stray hairs.

    Each successive smoothstep contains the one before it. Taking differences
    makes a partition of unity. Both layers sample the same side split.
    """
    for name in ('Bangs', 'HairFront', 'HairSilk', 'HairShell', 'HairBack'):
        ob = bpy.data.objects[name]
        x, y, z = np.array([v.co[:] for v in ob.data.vertices]).T/SCALE
        if name == 'Bangs':
            ob.vertex_groups.new(name='Head').add(list(range(len(z))), 1., 'REPLACE')
        elif name in ('HairFront', 'HairSilk'):
            # Eye level is 724. Only the lower cheek locks need to track the
            # collar; the ends of these locks clear it by just 2.5 units.
            # The outer feathers are free to turn. Widen the bend there or
            # a combined nod and roll compresses the lifted tips to a crease.
            head = ease(z, 666.-42.*ease(abs(x), 26., 82.), 704.)
            temple = (1.-head)*ease(abs(x), 26., 48.)*ease(y, 25., -5.)
            if plan.get('kinetic_version')==15:
                temple=(1.-head)*ease(abs(x),12.,31.)*ease(y,17.,-10.)
            _assign(ob, 'Head', head)
            _assign(ob, 'Chest', 1.-head-temple)
            for sign, side in _SIDES:
                _assign(ob, 'HairTemple.'+side, temple*(sign*x > 0.))
        else:
            head = ease(z, 630., 710.)
            nape = ease(z, 535., 665.)
            if name=='HairBack' and plan.get('kinetic_version')==15:
                # Sample the same linear blend as the long triangles of the
                # under-layer. An independent smoothstep at each fine stroke
                # over-rotates the roots between the two widely spaced rows.
                shell=bpy.data.objects['HairShell'].data.vertices
                rings=np.array([shell[i*46].co.z/SCALE for i in (11,10,9,8)])
                head=np.interp(z,rings,ease(rings,630.,710.))
            upper = ease(z, 402., 578.)
            middle = ease(z, 325., 472.)
            # A collar-side return is close to the sleeve; only the long,
            # outward-facing curl at the same height should swing freely.
            outer = ease(abs(x), 45., 121.)*(.15 + .85*ease(y, 42., 100.))
            # Crossfade where only two centre bones are live. In each
            # three-bone transition we introduce only one branch, never five
            # weights to be truncated by the exporter.
            cross = ease(z, 472., 535.)
            sweep = outer*cross*(upper-nape)
            tip = outer*(1.-cross)
            _assign(ob, 'Head', head)
            core = (nape-head, upper-nape-sweep, (middle-upper)*(1.-tip), (1.-middle)*(1.-tip))
            for bone, w in zip(CHAIN, core):
                _assign(ob, bone, w)
            for sign, side in _SIDES:
                _assign(ob, 'HairSweep.'+side, sweep*(sign*x > 0.))
                _assign(ob, 'HairTip.'+side, tip*(1.-upper)*(sign*x > 0.))


def _body_space(tip):
    """Rest-to-pose maps in armature space, from this frame's local inputs.
    The caller may still be setting channels, before dependency graph update.
    """
    result = {}
    deform = Matrix.Identity(4)
    for bone in (*reversed(tip.parent_recursive), tip):
        rest = bone.bone.matrix_local
        deform = deform @ rest @ bone.matrix_basis @ rest.inverted()
        result[bone.name] = deform
    return result


def _set(bone, parent, target):
    rest = bone.bone.matrix_local
    basis = rest.inverted() @ parent.inverted() @ target @ rest
    bone.rotation_mode = 'QUATERNION'
    bone.location = basis.translation
    bone.rotation_quaternion = basis.to_quaternion()


def _bend(pivot, angles):
    rot = Euler(angles, 'XYZ').to_matrix().to_4x4()
    rot.translation = pivot - rot.to_3x3() @ pivot
    return rot


def _shoulders(bones, chest):
    """Move the inner curls off a rising sleeve without moving the crown."""
    remaining = 1.
    for sign, side in _SIDES:
        arm = bones['UpperArm.'+side]
        delta = chest.inverted() @ _body_space(arm)[arm.name]
        # During a step the upper sleeve moves sideways into the short
        # return at z~604. Measure travel along the resting contact normal,
        # not raw arm angle: a forward reach moves away from this lock.
        probe = Vector((73.*sign, 17., 605.))*SCALE
        approach = (delta @ probe - probe).dot(Vector((.55*sign, .79, .26)))/SCALE
        remaining *= 1.-float(ease(approach, 3., 6.25))

        # The front temple instead clears the shoulder cap in a greeting.
        down = (arm.bone.tail_local-arm.bone.head_local).normalized()
        raised = ease(1.-down.dot(delta.to_3x3() @ down), .015, .25)
        temple = bones['HairTemple.'+side]
        temple.rotation_mode = 'QUATERNION'
        shift = Vector((-.5*sign, -5.5, 6.3))*float(raised)*SCALE
        temple.location = temple.bone.matrix_local.to_quaternion().inverted() @ shift
    return chest @ Matrix.Translation((0., 2.8*(1.-remaining)*SCALE, 0.))


def _apply(rig, sway, lift, twist, echoes):
    bones = rig.pose.bones
    body = _body_space(bones['Head'])
    chest, pelvis = body['Chest'], body['Pelvis']
    turn = (chest.inverted() @ body['Head']).to_quaternion().to_exponential_map()
    lean = (pelvis.inverted() @ chest).to_quaternion().to_exponential_map()
    side = radians(sway) - .045*(turn.y + turn.z)
    yaw = radians(twist) + .08*turn.z
    # Sweep back as the shoulders turn. The nearest skirt point is on a
    # side return, so lateral travel needs depth even at zero explicit lift.
    # A rounded norm keeps the backward response differentiable when a
    # gesture changes direction. Subtract the resting radius for exact zero.
    # A forward bow carries the loose cuffs back towards the return curls.
    rise = (radians(lift) + .17*lean.x
            + hypot(.09*turn.length, .23*lean.length, .54*side, .28*yaw, .003) - .003)
    pivot = Vector((0., 68., 656.))*SCALE
    parent = body['Head']
    shoulders = _shoulders(bones, chest)

    # The upper fall follows the shoulder line. Below the elbow use pelvic
    # space: torso flexion must not swing a 400-unit lever into the skirt.
    def fall(base, travel):
        return base @ _bend(pivot, (travel*rise, -travel*side, travel*yaw))

    for name, base, travel in zip(CHAIN, (shoulders, shoulders, pelvis, pelvis), (.08, .32, .68, 1.)):
        target = fall(base, travel)
        _set(bones[name], parent, target)
        body[name] = target
        parent = target

    lower = fall(pelvis, .82)
    for sign, side_name in _SIDES:
        # Solve the lower link in pelvic space, not by accumulating another
        # shoulder rotation. A bow can otherwise drag the tip into the cuff.
        parent = body['HairUpper']
        for i, (part, base) in enumerate((('HairSweep', parent), ('HairTip', lower))):
            angles = echoes[side_name][i] if echoes else (0., 0., 0.)
            # Spread the distal bend above the visible joint to carry the
            # whole arc: the outermost tip actually curls back up.
            bone = bones[part+'.'+side_name]
            hinge = bone.bone.head_local if i == 0 else Vector((78.*sign, 102., 575.))*SCALE
            target = base @ _bend(hinge, angles)
            _set(bone, parent, target)
            parent = target


def pose(rig, sway=0., lift=0., twist=0.):
    """Static pose after trunk, head and arms. Degrees: +X drift, +Y lift, +Z turn."""
    _apply(rig, sway, lift, twist, None)


def perform(rig, name, f, sway, lift, twist):
    """Sample a causal, damped follow-through from the drawing's 30 Hz beats.

    No previous pose or mutable velocity: reverse playback and random frame
    evaluation give exactly the same chain. A quintic fade closes the take.
    """
    from motion_plan import beat, PERIOD, window
    envelope = window(f, 0., 8., PERIOD-18., PERIOD)
    lead = 'L' if name in ('Peace', 'Step') else 'R'
    here = beat(name, f)
    echoes = {}
    for sign, side in _SIDES:
        echoes[side] = []
        for delay in ((3, 7) if side == lead else (5, 10)):
            lag = beat(name, max(0., f-delay))
            past = beat(name, max(0., f-2*delay))
            # The second, weaker echo reverses the bend after the arm stops.
            x, y, z = 1.22*lag['hair'] - .22*past['hair']
            drag = .16*(lag['p'][0]-here['p'][0])
            spread = .64*y + .08*(lag['head'][0]-here['head'][0])
            turn = (.52*y + .21*sign*x, -1.45*x - drag - sign*spread, .74*z - sign*spread)
            echoes[side].append(tuple(radians(k)*envelope for k in turn))
    _apply(rig, sway, lift, twist, echoes)
