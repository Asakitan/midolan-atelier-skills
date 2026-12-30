"""A round underarm with the original four SleeveGusset guides.

The top belongs to the chest. A breathing pivot rolls the short seam below
the sleeve into a radius rather than dragging the ribs out in a straight line.
"""
from math import radians

import bpy
from mathutils import Quaternion, Vector
from lowpoly import SCALE


_SIDES = (('L', 1.), ('R', -1.))
_SOURCES = ('Chest', 'Breath')
# Weights on the black crescent at z=624,620,617,614,611,608 respectively.
_COVE = (.86, .815, .655, .515, .377, .162)


def _name(src, side):
    return 'SleeveGusset.' + src + '.' + side


def _rise(x, start, stop):
    u = max(0., min(1., (x - start) / (stop - start)))
    return u*u*(3. - 2.*u)


def build(rig, plan):
    bones = rig.data.edit_bones
    for side, sign in _SIDES:
        for src, z in zip(_SOURCES, (641., 624.)):
            bone = bones.new(_name(src, side))
            bone.parent = bones[src]
            bone.head = Vector((48. * sign, 2., z)) * SCALE
            bone.tail = bone.head + Vector((8. * sign, 0., 0.)) * SCALE
            bone.use_deform = True


def weights(rig, plan=None):
    ob = bpy.data.objects['Torso']
    if len(ob.data.vertices) != 31 * 56:
        raise ValueError('Expected the 31 × 56 standing bodice')
    groups = ob.vertex_groups
    for side, _ in _SIDES:
        for src in _SOURCES:
            groups.new(name=_name(src, side))
    for v in ob.data.vertices:
        row, j = divmod(v.index, 56)
        u = min(j, 56-j)
        if not 12 < u < 22 or not 6 <= row <= 18:
            continue
        edge = _rise(u, 12.65, 17.45) * _rise(u, 22., 17.45)
        if row >= 13:
            src = 'Breath'
            share = edge * _COVE[row-13]
        else:
            src = 'Chest'
            z = v.co.z / SCALE
            reach = _rise(z, 602., 637.)**1.65 * _rise(z, 655.25, 647.35)
            share = edge * reach * (11.85 / 30.)
        if share < .0001:
            continue
        # Transfer part of one influence rather than suppressing breathing.
        weight = groups[src].weight(v.index)
        if share > weight:
            raise ValueError(f'Insufficient {src} contribution at {v.index}')
        side = 'L' if j < 28 else 'R'
        groups[src].add([v.index], weight-share, 'REPLACE')
        groups[_name(src,side)].add([v.index], share, 'REPLACE')


def pose(rig):
    pb = rig.pose.bones
    chest = pb['Chest']
    to_rest = chest.bone.matrix_local @ chest.matrix.inverted()
    for side, sign in _SIDES:
        arm = pb['UpperArm.' + side]
        initial = (arm.bone.tail_local - arm.bone.head_local).normalized()
        aimed = (to_rest.to_3x3() @ arm.vector).normalized()
        lift = _rise((aimed-initial).length, .32, .98)
        cap = pb[_name('Chest',side)]
        q = cap.bone.matrix_local.to_quaternion()
        cap.location = q.inverted() @ (Vector((sign, -3.25 / 11.85, 0.)) * (30. * SCALE * lift))
        under = pb[_name('Breath',side)]
        q = under.bone.matrix_local.to_quaternion()
        # Roll about x=50, z=624 in the neutral shirt without moving the
        # editor guide. The displacement fades at both sides of the panel.
        pivot = Vector((2. * sign, 0., 0.)) * SCALE
        turn = Quaternion((0., sign, 0.), radians(85. * lift))
        shift = Vector((11.4 * sign, -3.15, 1.40)) * (SCALE * lift)
        under.rotation_mode = 'QUATERNION'
        under.rotation_quaternion = (q.inverted() @ turn @ q).normalized()
        under.location = q.inverted() @ (shift + pivot - turn @ pivot)
