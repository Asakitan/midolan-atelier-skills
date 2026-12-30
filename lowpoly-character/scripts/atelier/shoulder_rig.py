"""A fitted sleeve cap between the fixed cape and the rotating humerus.

The sewn rows meet the first moving sleeve carrier at row four. The free
sleeve feathers out that correction before the elbow starts to bend.
"""
from math import cos, sin, tau

import bpy
from mathutils import Quaternion, Vector

from lowpoly import SCALE


_SIDES = (('L', 1.), ('R', -1.))
_COUNT = 40
_ROWS = 23
_SWING, _ROLL = .624, .663

# Carrier coordinate 0 = Chest, 1 = cap, 2 = UpperArm. Coefficients of
# 1, cos(a), sin(a), cos(2a), sin(2a), with a=0 at the front seam.
# Fitted against sleeve strain, adjacent face turns and cape clearance
# through the raise, wave reversals and the peace gesture. The back takes
# up the reach earlier; the pleats under the front scallop stay tucked.
_FIELD = (
    (0., 0., 0., 0., 0.),
    (.224, -.219, -.126,  .035,  .041),
    (.539, -.276, -.311, -.043,  .091),
    (1.084, -.186, -.004, -.109, -.014),
    (1.556, -.059,  .043, -.024,  .038),
)


def build(rig, plan):
    """Edit mode. Keep the original arm chain intact and add two chest children."""
    bones = rig.data.edit_bones
    for side, _ in _SIDES:
        arm = bones['UpperArm.'+side]
        cap = bones.new('SleeveCap.'+side)
        cap.parent = bones['Chest']
        cap.head = arm.head
        cap.tail = arm.head + arm.vector.normalized()*(12.*SCALE)
        cap.align_roll(Vector((0., 1., 0.)))
        cap.use_deform = True


def weights(rig):
    """Object mode, after sleeve_rig.weights. Preserve non-skin groups."""
    ob = bpy.data.objects['Sleeves']
    if len(ob.data.vertices) != 2*_ROWS*_COUNT:
        raise ValueError('Shoulder fit requires the 23 × 40 mirrored sleeve')
    groups = ob.vertex_groups
    chest = groups.new(name='Chest')
    for half, (side, _) in enumerate(_SIDES):
        arm = groups['UpperArm.'+side]
        cap = groups.new(name='SleeveCap.'+side)
        start = half*_ROWS*_COUNT
        arm.remove(list(range(start, start+len(_FIELD)*_COUNT)))
        for row, (k, c1, s1, c2, s2) in enumerate(_FIELD):
            for j in range(_COUNT):
                angle = tau*j/_COUNT
                t = k+c1*cos(angle)+s1*sin(angle)+c2*cos(2*angle)+s2*sin(2*angle)
                vertex = [start+row*_COUNT+j]
                if t < 1.:
                    chest.add(vertex, 1.-t, 'REPLACE')
                elif t > 1.:
                    # The crown begins tracking the free station one row
                    # earlier. Keep the shaded underarm on the original pole.
                    share = .41*min(1., max(0., .5+.52*cos(angle+.05))) if row==4 else 0.
                    arm.add(vertex, (1.-share)*(t-1.), 'REPLACE')
                    if share:
                        groups['SleeveU.05.'+side].add(vertex, share*(t-1.), 'REPLACE')
                if t > 0.:
                    cap.add(vertex, 1.-abs(1.-t), 'REPLACE')


def pose(rig):
    """After arm evaluation. Bake the cap's local translation and quaternion."""
    bones = rig.pose.bones
    chest = bones['Chest']
    unpose = chest.bone.matrix_local @ chest.matrix.inverted()
    identity = Quaternion()
    for side, sign in _SIDES:
        cap, arm = bones['SleeveCap.'+side], bones['UpperArm.'+side]
        # In the standing chest frame this includes the clavicle's lead,
        # but neither trunk motion nor the elbow's independent pronation.
        motion = unpose @ arm.matrix @ arm.bone.matrix_local.inverted()
        q = motion.to_quaternion()
        start = arm.bone.head_local
        axis = (arm.bone.tail_local-start).normalized()
        raised = q @ axis
        swing = axis.rotation_difference(raised)
        roll = swing.inverted() @ q
        if roll.w < 0.:
            roll.negate()
        partial = identity.slerp(swing, _SWING) @ identity.slerp(roll, _ROLL)

        # Squared chord length = 2(1-cos(lift)). The underarm ease vanishes
        # with zero slope at rest; at full reach the cap slides under the lip.
        ease = Vector((-2.66*sign, 2.04, -3.68))*SCALE
        offset = _SWING*((motion @ start)-start) + (raised-axis).length_squared*ease
        basis = cap.bone.matrix_local.to_quaternion()
        cap.rotation_mode = 'QUATERNION'
        cap.location = basis.inverted() @ offset
        cap.rotation_quaternion = (basis.inverted() @ partial @ basis).normalized()
    _ease_crown(rig)


def _ease_crown(rig):
    """Taper the displaced crest and its slope into the upper-arm arc."""
    bones = rig.pose.bones
    chest = bones['Chest']
    chest_rotation = chest.matrix.to_quaternion() @ chest.bone.matrix_local.to_quaternion().inverted()
    for side in ('L', 'R'):
        arm = bones['UpperArm.'+side]
        arm_rotation = arm.matrix.to_quaternion() @ arm.bone.matrix_local.to_quaternion().inverted()
        relative = chest_rotation.inverted() @ arm_rotation
        rest = (arm.bone.tail_local-arm.bone.head_local).normalized()
        lift = min(1., max(0., ((relative @ rest).z+.83)/.54))
        lift *= 1.+.56*(1.-lift)
        if lift == 0.:
            continue

        # Hold the sewn apex under the mantle. The cap already transports
        # the first four rings with different weights around the armhole.
        cap = bones['SleeveCap.'+side]
        down = Vector((0., 0., -SCALE*lift))
        cap.location += cap.bone.matrix_local.to_quaternion().inverted() @ (.3*down)

        # The old highlight and upper contour both broke at row 5. Correct
        # that shared station and its next three neighbours. On this straight
        # rest span, height fraction equals longitudinal distance fraction.
        # The quadratic displacement and its derivative vanish at row 9.
        span = [bones[f'SleeveU.{i:02d}.{side}'] for i in range(5, 10)]
        end = span[-1].bone.head_local.z
        length = span[0].bone.head_local.z-end
        offset = relative.inverted() @ (6.6*down)
        for station in span[:-1]:
            t = (station.bone.head_local.z-end)/length
            w = t*t
            station.location += station.bone.matrix_local.to_quaternion().inverted() @ (w*offset)
            # Ease the broad sagittal radius instead of translating a
            # full-diameter tube into an angular pouch below the armpit.
            station.scale.z *= 1.-.105*lift*w
