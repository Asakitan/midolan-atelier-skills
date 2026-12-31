"""Deform the existing gloves from the five digit axes in the drawing plan.

Pose deltas are relative to the relaxed hand. Local +X closes on both sides;
fan is positive towards the thumb and is applied about the proximal Z axis.
"""
from math import hypot, pi, radians, sin

import numpy as np


DIGITS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
# Additional flexion in degrees, not the anatomical angles at rest.
CLOSE = ((23., 35., 32.), (31., 56., 33.), (43., 58., 34.),
         (45., 57., 35.), (47., 55., 33.))
LITTLE15 = (-.012,.866)
OPEN = ((-3., -3., -4.), (-8., -14., -8.), (-4., -13., -9.),
        (-2., -15., -8.), (-1., -14., -11.))
WAVE = (19., 10., 2., -6., -14.)
PEACE = (10., 14., -9., -6., -10.)


def _name(digit, segment, side):
    return f'{digit}.{segment:02d}.{side}'


def _side(side):
    if side in ('L', 1):
        return 'L', 1
    if side in ('R', -1):
        return 'R', -1
    raise ValueError('Expected L or R')


def palm_axis(digit, side, segment=1):
    """Project this inward ray normal to the bone for its local Z axis."""
    sign = _side(side)[1]
    if digit == 'Thumb':
        return (-.87*sign, 1., 0.)
    # Aim the index base across the thenar mound rather than through its tip.
    return (-sign, .42 if digit == 'Index' and segment == 1 else .16, 0.)


def build(rig, plan):
    """Edit mode: put the joints on the posed centres, never on the surface."""
    from mathutils import Vector
    from lowpoly import SCALE

    bones = rig.data.edit_bones
    for side, sign in (('L', 1), ('R', -1)):
        for i, digit in enumerate(DIGITS):
            chain = np.array(plan['finger_axes'][i]) * [sign, 1., 1.] * SCALE
            parent = bones['Hand.'+side]
            for segment, (a, b) in enumerate(zip(chain, chain[1:]), 1):
                bone = bones.new(_name(digit, segment, side))
                bone.head, bone.tail = Vector(a), Vector(b)
                bone.parent = parent
                bone.use_connect = segment > 1
                bone.use_deform = True
                palm = Vector(palm_axis(digit, side, segment))
                if plan.get('atelier_edition')==16:
                    from carriage16 import links
                    # The symbol for curl is still local X after rolling the
                    # resting glove into view. Never straighten a posed digit.
                    palm = Vector(links(sign)[0][2] @ np.asarray(palm))
                direction = (bone.tail-bone.head).normalized()
                bone.align_roll((palm-direction*palm.dot(direction)).normalized())
                parent = bone


def _rings(ob, plan):
    """Walk each terminal fan inwards. UV splits and vertex numbering are irrelevant."""
    from lowpoly import SCALE

    vertices = np.array([v.co[:] for v in ob.data.vertices])
    edges = [set() for _ in vertices]
    for edge in ob.data.edges:
        a, b = edge.vertices
        edges[a].add(b)
        edges[b].add(a)
    for side, sign in (('L', 1), ('R', -1)):
        for i, digit in enumerate(DIGITS):
            tip = np.array(plan['finger_axes'][i][-1]) * [sign, 1., 1.] * SCALE
            distances = np.linalg.norm(vertices-tip, axis=1)
            index = int(np.argmin(distances))
            if distances[index] > 1.e-5:
                raise ValueError(f'{digit}.{side}: tip and drawing plan disagree')
            levels = list(plan['finger_stations'])
            if digit == 'Thumb':
                levels[:3] = [.50, .65, .81]
            seen = ring = {index}
            yield side, digit, 3., ring
            for level in reversed([0., *levels]):
                ring = set().union(*(edges[v] for v in ring)) - seen
                if len(ring) != 8:
                    raise ValueError(f'{digit}.{side}: expected an eight-point loop at {level}')
                yield side, digit, level, ring
                seen = seen | ring


def _blend(t, lo, hi):
    u = max(0., min(1., (t-lo)/(hi-lo)))
    return u*u*(3.-2.*u)


def weights(rig, plan):
    """Object mode: change only the fingers and webs; retain the arm blend."""
    import bpy

    ob = bpy.data.objects['Hands']
    loops = list(_rings(ob, plan))
    web = {}
    for side, digit, level, ring in loops:
        if level == 0:
            for vertex in ring:
                web.setdefault(vertex, []).append(_name(digit, 1, side))
    groups = ob.vertex_groups
    for side in ('L', 'R'):
        for digit in DIGITS:
            for segment in (1, 2, 3):
                name = _name(digit, segment, side)
                if name not in rig.data.bones:
                    raise ValueError(f'Missing deform bone {name}')
                groups.new(name=name)
    for side, digit, t, ring in loops:
        hand = groups['Hand.'+side]
        if t == 0:
            for v in ring:
                names = web.pop(v, None)
                if not names:
                    continue  # shared by two neighbouring fingers
                amount = .13 if digit == 'Thumb' else .20
                hand.add([v], 1.-amount, 'REPLACE')
                for name in names:
                    groups[name].add([v], amount/len(names), 'REPLACE')
            continue
        indices = sorted(ring)
        # The elevated little-finger web has a shorter inner edge. Delay
        # its flexion through the first two rings on both mirrored hands.
        if digit == 'Little':
            # The fixed GLB diagonal at the web needs the first (.24)
            # loop to travel with the web, not one third of the phalanx.
            domain = LITTLE15 if plan.get('kinetic_version')==15 else (-.14,.85)
            base = _blend(t,*domain)
        else:
            base = _blend(t, -.22, .72 if digit == 'Thumb' else .58)
        middle = _blend(t, .57, 1.44)
        end = _blend(t, 1.57, 2.44)
        hand.remove(indices)
        if base < 1.:
            hand.add(indices, 1.-base, 'REPLACE')
        for k, amount in enumerate((base-middle, middle-end, end), 1):
            if amount > 0.:
                groups[_name(digit, k, side)].add(indices, amount, 'REPLACE')


def _motion(i, curl, extend, fan):
    bends = tuple(curl*x + (1.-curl)*extend*y for x, y in zip(CLOSE[i], OPEN[i]))
    if i == 0:
        # Lead with the two visible links; opposition has to sweep *around*
        # the index even when it is independently held in a closed pose.
        arc = sin(pi*curl)
        bends = tuple(x + a*arc for x, a in zip(bends, (-17., 14., 36.)))
        fan = hypot(fan, 21.5*arc) if fan >= 0. else fan
    return (*bends, fan)


def controls(curls, spread=0., opposition=0.):
    """Model-free angle table (X1, X2, X3, fan), usable by the drawing board."""
    thumb, index, middle, ring, little = curls
    v = min(ring, little)*(1.-max(index, middle))
    out = []
    for i, curl in enumerate(curls):
        fan = spread*(1.-curl)*(WAVE[i]+v*(PEACE[i]-WAVE[i]))
        out.append(_motion(i, curl, spread, fan))
    if opposition:
        x,y,z,fan=out[0]
        out[0]=x,y,z,fan-opposition
    return out


def _set(rig, side, digit, angles):
    from mathutils import Quaternion

    side, sign = _side(side)
    for k, x in enumerate(angles[:3], 1):
        pb = rig.pose.bones[_name(digit, k, side)]
        q = Quaternion((1., 0., 0.), radians(x))
        if k == 1:
            q = Quaternion((0., 0., 1.), radians(sign*angles[3])) @ q
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = q


def pose_digit(rig, side, digit, curl, fan=0., *, extend=0.):
    """One digit, without resetting its siblings. Curl and extend are 0..1."""
    _set(rig, side, digit, _motion(DIGITS.index(digit), curl, extend, fan))


def pose(rig, side, curls, spread=0., opposition=0.):
    """Thumb through little. The middle opens away from the index in a V."""
    for digit, angles in zip(DIGITS, controls(curls, spread, opposition)):
        _set(rig, side, digit, angles)
