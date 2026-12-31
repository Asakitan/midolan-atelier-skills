"""Standing-sheet leg pivots and a two-link solve on the existing ArmGuide."""
from math import atan2, radians, sqrt

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from lowpoly import SCALE
from master import ease


# Hip and ankle follow the standing drawing. Pre-bend the hidden knee inside
# the existing knee ring so a pelvis shift need not stretch a planted leg.
HIP = (28., 6., 450.)
KNEE = (25., -6., 235.)
ANKLE = (20.6, 15., 31.5)
LINKS = ('Thigh', 'Shin', 'Foot', 'Toe')
SIDES = {'L': 1., 'R': -1.}


def _pivots(plan, sign):
    foot = plan['foot']
    ball = (18.8, foot['heel'] - .705 * foot['length'], 8.)
    tip = (17., foot['toe'] + 2., 6.)
    return np.array([HIP, KNEE, ANKLE, ball, tip]) * [sign, 1., 1.]


def build(rig, plan):
    bones = rig.data.edit_bones
    for side, sign in SIDES.items():
        points = _pivots(plan, sign) * SCALE
        hinge = np.cross(points[2] - points[0], points[1] - points[0])
        # A lateral hip link is also a stable local basis. Directly attaching
        # the nearly inverted thigh to the upright pelvis introduces a small
        # shear in Blender's float rest frame that glTF TRS cannot represent.
        parent = bones.new('Hip.' + side)
        parent.parent = bones['Pelvis']
        parent.head, parent.tail = parent.parent.head, points[0]
        for i, name in enumerate(LINKS):
            bone = bones.new(name + '.' + side)
            bone.head, bone.tail = points[i:i + 2]
            bone.parent = parent
            bone.use_connect = True
            bone.align_roll(Vector(hinge if i < 2 else (-1., 0., 0.)).normalized())
            parent = bone


def weights(rig, plan):
    """Blend across the knee, ankle crease and oblique metatarsal line."""
    legs = bpy.data.objects['Legs']
    points = np.array([v.co[:] for v in legs.data.vertices]) / SCALE
    for side, sign in SIDES.items():
        ids = np.flatnonzero(points[:, 0] * sign > 0.)
        x, y, z = (points[ids] * [sign, 1., 1.]).T
        knee, ankle, ball = _pivots(plan, 1.)[1:4]
        thigh = ease(z - knee[2], -38., 38.)
        # Bring the cuff of the instep forward with the foot. The entire
        # contact patch stays rigidly below the influence of the shin.
        shank = ease(z + .36 * np.minimum(y - ankle[1], 0.), 16., 47.)
        toe = ease(ball[1] + .27 * (x - ball[0]) - y, -7., 7.)
        foot = 1. - shank
        for link, w in zip(LINKS, (thigh, shank - thigh, foot * (1. - toe), foot * toe)):
            group = legs.vertex_groups.new(name=link + '.' + side)
            for j in np.flatnonzero(w > 0.):
                group.add([int(ids[j])], float(w[j]), 'REPLACE')


def _solve(rest, hip, ankle):
    """Transport the rest knee plane by the shortest hip-to-ankle swing."""
    h, k, a = rest
    u = (a - h) / np.linalg.norm(a - h)
    axis = np.cross(u, k - h)
    axis /= np.linalg.norm(axis)
    bend = axis @ np.cross(u, k - h)
    upper = atan2(bend, u @ (k - h))
    lower = atan2(bend, u @ (a - k))

    reach = np.linalg.norm(ankle - hip)
    l1, l2 = np.linalg.norm(k - h), np.linalg.norm(a - k)
    if not abs(l1 - l2) < reach < l1 + l2:
        raise ValueError(f'Leg reach {reach:.3f} outside ({abs(l1-l2):.3f}, {l1+l2:.3f})')
    v = (ankle - hip) / reach
    swing = Quaternion((1. + u @ v, *np.cross(u, v))).normalized()
    run = (l1*l1 - l2*l2 + reach*reach) / (2. * reach)
    rise = sqrt((l1 - run) * (l1 + run))
    return (swing @ Quaternion(axis, atan2(rise, run) - upper),
            swing @ Quaternion(axis, lower - atan2(rise, reach - run)))


def pose(rig, side, offset=(0., 0., 0.), pitch=0., yaw=0., *, knee=None):
    """After updating Pelvis: ankle offset in world grids, toe-up in degrees."""
    pelvis = rig.pose.bones['Pelvis']
    chain = [rig.pose.bones[link + '.' + side] for link in LINKS]
    rest = np.array([pb.bone.head_local[:] for pb in chain[:3]]) / SCALE
    parent = pelvis.matrix.to_quaternion() @ pelvis.bone.matrix_local.to_quaternion().inverted()
    origin = np.array(pelvis.bone.head_local[:]) / SCALE
    hip = np.array(pelvis.head[:]) / SCALE + np.array(parent.to_matrix()) @ (rest[0] - origin)
    bind = [pb.bone.matrix_local.to_quaternion() for pb in chain]
    for pb, rot in zip(chain, angles(side,bind,rest,parent,hip,offset,pitch,yaw,knee=knee)):
        pb.rotation_quaternion=rot


def angles(side, bind, rest, parent, hip, offset, pitch, yaw, *, knee=None):
    """Identical local chain for integer and sub-frame support solves."""
    ankle = rest[2] + offset
    if knee is None:
        thigh, shin = _solve(rest, hip, ankle)
    else:
        # Still poses rotate the pole on the two-link circle. Carry each
        # segment with minimum twist, matching stride_book15._leg.
        a, b = np.diff(rest,axis=0)
        if (abs(np.linalg.norm(knee-hip)-np.linalg.norm(a))>.001 or
                abs(np.linalg.norm(ankle-knee)-np.linalg.norm(b))>.001):
            raise ValueError(f'{side} knee must preserve the two standing link lengths')
        thigh = Vector(a).rotation_difference(Vector(knee-hip))
        shin = Vector(b).rotation_difference(Vector(ankle-knee))
    foot = Quaternion((-1., 0., 0.), radians(pitch))
    if yaw:
        foot = Quaternion((0., 0., 1.), radians(yaw)) @ foot
    # The toes trail the pitch by a small amount about the same oblique
    # axis used by the weights. At rest both parts share one ground plane.
    toe = foot @ Quaternion((1., .27 * SIDES[side], 0.), radians(.24 * pitch))
    for basis, target in zip(bind, (thigh, shin, foot, toe)):
        # Desired deformation, not absolute pose, in the local rest basis.
        # This also removes pelvis rotation without feeding stale parent
        # matrices back into the chain between successive link assignments.
        local = basis.inverted() @ parent.inverted() @ target @ basis
        if local.w < 0:
            local.negate()
        yield local.normalized()
        parent = target
