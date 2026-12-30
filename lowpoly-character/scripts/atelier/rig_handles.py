"""Pose-mode FK handles. Curve templates belong to the bones, not the scene."""
from math import cos, sin, tau

import bpy

from finger_rig import DIGITS
from lowpoly import SCALE


# Custom shapes live in bone space: origin = joint, +Y = shaft. Use a second
# meridian on the small handles so turning a glove never hides its controls.
_CIRCLE = tuple((cos(i*tau/32), sin(i*tau/32)) for i in range(32))
_HINGE = (
    tuple((x, .2*y, 0.) for x, y in _CIRCLE),
    tuple((0., .2*y, x) for x, y in _CIRCLE),
)

# Closed contours followed by open strokes. The eye's look ray is local -Y.
_SHAPES = {
    'Compass': (
        (tuple((x, 0., z) for x, z in _CIRCLE),),
        (((-.16, 0., .972), (0., 0., 1.23), (.16, 0., .972)),
         # Upright arrowheads keep the floor control legible in front view.
         ((-1., 0., 0.), (-1.16, 0., 0.)), ((1., 0., 0.), (1.16, 0., 0.)),
         ((-1., 1., 0.), (-1.16, 0., 0.), (-1., -1., 0.)),
         ((1., 1., 0.), (1.16, 0., 0.), (1., -1., 0.))),
    ),
    'Band': (
        (tuple((x, -z, z) for x, z in _CIRCLE),),
        (((-.12, -1., 1.), (0., -1.5, 1.16), (.12, -1., 1.)),),
    ),
    'Joint': (
        _HINGE,
        (((0., .2, 0.), (0., 1., 0.)),
         ((-.45, .87, 0.), (0., 1., 0.), (.45, .87, 0.)),
         ((0., .87, -.45), (0., 1., 0.), (0., .87, .45))),
    ),
    'Palm': (
        _HINGE,
        (((-.68, .15, 0.), (-1.15, .88, 0.), (0., 1., 0.),
          (1.15, .88, 0.), (.68, .15, 0.)),
         ((0., .15, -.53), (0., 1., 0.), (0., .15, .53))),
    ),
    'Kite': (
        (((0., 0., 0.), (1., .35, 0.), (0., 1., 0.), (-1., .35, 0.)),
         ((0., 0., 0.), (0., .35, 1.), (0., 1., 0.), (0., .35, -1.))),
        (),
    ),
    'Gaze': (
        (tuple((x, 0., z) for x, z in _CIRCLE),),
        (((0., 0., 0.), (0., -1., 0.)),),
    ),
}


def _widget(kind):
    name = 'WGT-Midolan-' + kind
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    for cyclic, paths in zip((True, False), _SHAPES[kind]):
        for path in paths:
            line = curve.splines.new('POLY')
            line.points.add(len(path)-1)
            for point, xyz in zip(line.points, path):
                point.co = (*xyz, 1.)
            line.use_cyclic_u = cyclic
    # PoseBone.custom_shape retains the object. No collection link, selection
    # lock, mesh conversion, fake user or independent transform target.
    source = bpy.data.objects.new(name, curve)
    source.hide_render = True
    return source


# Semi-axes in standing sheet units. The shallow dip on each band keeps the
# front of the loop identifiable without drawing a cage across the face.
_BANDS = {'Pelvis': (48., 6., 37.), 'Spine': (34., 5., 28.),
          'Chest': (42., 6., 35.), 'Head': (53., 7., 45.)}
_RADII = {'UpperArm': 10., 'Forearm': 9., 'Thigh': 10., 'Shin': 11., 'Foot': 7.}
_KITES = {'Neck': 6., 'Breath': 8., 'Clavicle': 5., 'Hip': 4.}


def _style(part, length):
    if part in DIGITS:
        radius = min(1.65, length*.16)
        return 'Kite', (radius, .80*length, .72*radius), 1.2
    if part in _KITES:
        r = _KITES[part]
        return 'Kite', (r, .72*length, r), 1.6
    if part in _RADII:
        r = _RADII[part]
        return 'Joint', (r, min(5*r, .68*length), r), 1.8
    if part in _BANDS:
        return 'Band', _BANDS[part], 1.8
    if part == 'Hand':
        return 'Palm', (8., .51*length, 6.), 1.8
    if part == 'Root':
        return 'Compass', (104., 7., 89.), 2.
    if part == 'Toe':
        # Looking down the shaft in front view, a kite collapses to a cross.
        return 'Band', (3.5, 3., 7.), 1.6
    if part == 'Eye':
        return 'Gaze', (7., length, 7.), 1.4


def assign(rig):
    """Call after the FK chains are built. Leave categories and palettes alone."""
    shapes = {}
    for pb in rig.pose.bones:
        style = _style(pb.name.partition('.')[0], pb.bone.length/SCALE)
        if not style:
            continue
        kind, size, width = style
        if kind not in shapes:
            old = pb.custom_shape
            shapes[kind] = old if old and old.name == 'WGT-Midolan-'+kind else _widget(kind)
        pb.custom_shape = shapes[kind]
        pb.use_custom_shape_bone_size = False
        pb.custom_shape_scale_xyz = tuple(v*SCALE for v in size)
        pb.custom_shape_wire_width = width
