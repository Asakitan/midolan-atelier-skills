"""Optional animator-only, two-link IK offsets on top of Midolan's baked FK.

Reveal Pose IK in the Outliner, enable overlays/extras and move the cubes
(wrists/ankles) or spheres (elbows/knees) in Object mode. Key the matching
IK_Arm.L etc. slider on ArmGuide. The origins follow the incoming FK, not
the solved pose: Alt-G on both controls restores the pose at any frame.
"""
from math import atan2

import bpy
from mathutils import Matrix


COLLECTION = 'Pose IK'
_OWNER = '_midolan_pose_ik'
_LIMBS = (
    ('Arm', 'UpperArm', 'Forearm', 'Wrist', 'Elbow'),
    ('Leg', 'Thigh', 'Shin', 'Ankle', 'Knee'),
)


def _chains(rig):
    bones = rig.pose.bones
    for part, upper, lower, tip, pole in _LIMBS:
        for side in ('.L', '.R'):
            yield ('IK_' + part + side, bones[upper + side], bones[lower + side],
                   'IK.' + tip + side, 'IK.' + pole + side)


def _drive(owner, channel, rig, path, index=-1):
    """A single native RNA input, with no scripted drivers or load handlers."""
    curve = owner.driver_add(channel, index)
    # The default two-point response snaps values within 1e-4 of its keys.
    # A direct passthrough preserves even tiny quaternion components.
    curve.keyframe_points.clear()
    driver = curve.driver
    driver.type = 'AVERAGE'
    source = driver.variables.new()
    source.type = 'SINGLE_PROP'
    source.name = 'control'
    source.targets[0].id = rig
    source.targets[0].data_path = path


def _empty(collection, name, parent, shape=None):
    obj = bpy.data.objects.new(name, None)
    collection.objects.link(obj)
    obj[_OWNER] = collection[_OWNER]
    obj.parent = parent
    obj.hide_render = True
    if shape:
        obj.empty_display_type = shape
        obj.empty_display_size = .032 if shape == 'CUBE' else .036
        obj.show_name = True
        obj.show_in_front = True
        obj.lock_rotation = obj.lock_scale = (True, True, True)
    else:
        obj.empty_display_size = .001
    return obj


def _fk_basis(collection, rig, bone, parent=None):
    # Read the raw input channel, never the constrained bone's transform.
    # On these connected chains only rotations vary. Blender bone parenting
    # uses the parent's tail, while the second guide starts at the first head.
    guide = _empty(collection, 'IK.Ref.' + bone.name, parent or rig)
    rest = bone.parent.bone
    basis = rest.matrix_local
    if parent is None:
        guide.parent_type = 'BONE'
        guide.parent_bone = rest.name
        basis = basis @ Matrix.Translation((0., rest.length, 0.))
    guide.matrix_parent_inverse = basis.inverted() @ bone.bone.matrix_local
    guide.rotation_mode = 'QUATERNION'
    path = bone.path_from_id('rotation_quaternion')
    for axis in range(4):
        _drive(guide, 'rotation_quaternion', rig, f'{path}[{axis}]', axis)
    return guide


def install(rig):
    """Call once after baking; retain all existing FK tracks and eye drivers."""
    chains = tuple(_chains(rig))
    if COLLECTION in bpy.data.collections or any(key in rig for key, *_ in chains):
        raise ValueError('Pose IK controls already exist')
    for key, upper, lower, *_ in chains:
        if (lower.parent != upper or upper.parent is None or
                any(not b.bone.use_connect or b.rotation_mode != 'QUATERNION'
                    for b in (upper, lower))):
            raise ValueError(f'{key}: expected a connected quaternion FK chain')

    collection = bpy.data.collections.new(COLLECTION)
    collection[_OWNER] = rig.name
    collection.hide_render = True
    bpy.context.scene.collection.children.link(collection)
    for key, upper, lower, tip_name, pole_name in chains:
        base = _fk_basis(collection, rig, upper)
        distal = _fk_basis(collection, rig, lower, base)
        tip = _empty(collection, tip_name, distal, 'CUBE')
        tip.matrix_parent_inverse = Matrix.Translation((0., lower.bone.length, 0.))

        # Offset the pole from the midpoint of the reach. Moving along the
        # reach axis does not change the pole plane and keeps the handle near
        # the joint. Align the solver's X/Z reference to the rest bend so a
        # zero offset also preserves roll when the animated upper bone turns.
        mid = _empty(collection, 'IK.Mid.' + lower.name, base)
        half = mid.constraints.new('COPY_LOCATION')
        half.target = tip
        half.influence = .5
        bend = upper.bone.matrix_local.to_3x3().inverted() @ (
            lower.bone.head_local - lower.bone.tail_local)
        bend.y = 0.
        bend.normalize()
        radius = .32 * (upper.bone.length + lower.bone.length)
        pole = _empty(collection, pole_name, mid, 'SPHERE')
        pole.matrix_parent_inverse = Matrix.Translation(radius * bend)

        rig[key] = 0.
        rig.id_properties_ui(key).update(
            min=0., max=1., default=0.,
            description=f'0: FK, 1: {tip_name} + {pole_name}. Alt-G on both resets offsets')
        constraint = lower.constraints.new('IK')
        constraint.name = key
        constraint.target = tip
        constraint.pole_target = pole
        constraint.pole_angle = atan2(bend.z, bend.x)
        constraint.chain_count = 2
        constraint.use_tail = True
        constraint.use_stretch = False
        constraint.influence = 0.
        _drive(constraint, 'influence', rig, f'["{key}"]')

    layer = bpy.context.view_layer
    layer.update()
    for obj in collection.objects:
        if obj.name.startswith(('IK.Ref.', 'IK.Mid.')):
            obj.hide_set(True, view_layer=layer)
    # Outliner eye, not collection exclusion: even hidden controls evaluate.
    layer.layer_collection.children[collection.name].hide_viewport = True
    layer.update()
    return collection


def strip_for_export(rig):
    """Remove only these procedural controls in the disposable export scene."""
    collection = bpy.data.collections.get(COLLECTION)
    if not collection or collection.get(_OWNER) != rig.name:
        return
    for key, _, lower, *_ in _chains(rig):
        constraint = lower.constraints[key]
        constraint.driver_remove('influence')
        lower.constraints.remove(constraint)
        del rig[key]
    for obj in list(collection.objects):
        if obj.get(_OWNER) == rig.name:
            bpy.data.objects.remove(obj, do_unlink=True)
    if not collection.objects and not collection.children:
        bpy.data.collections.remove(collection)
    bpy.context.view_layer.update()
