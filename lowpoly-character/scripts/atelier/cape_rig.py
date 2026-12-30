"""Three shoulder guides per side: wrap the front petal over the raised sleeve."""

import bpy
from mathutils import Matrix, Vector

from lowpoly import SCALE


_SIDES = (('L', 1), ('R', -1))
_SAMPLES = (0., .042, .15, .31, .50, .69, .85, .958)
_FLOW = (0., 0., 0., .06, .28, .53, .935, 1., 1.)
_ROUND = (0., 0., 0., 0., 1., 3.8, 1.5, 0., 0.)
_RETURN = (0., 0., 0., 0., .8, 3., .5, 0., 0.)
_BRIDGE = (0., 0., 0., 0., .5, 2.8, 1., 0., 0.)
# Each row is (actual azimuth / scallop pitch * 8, outward, depth, lift).
# The front petal stays face-on. The next petal slides round the sleeve's
# leading edge and the rear one hangs over the back of the sleeve cap.
_ARC = (
    (    6.,     0.,     0.,     0.),
    (   9.2,     0.,  -4.25,     0.),
    (   12.,   -2.8,   -12.,    -1.),
    ( 13.52,   -3.7,   -18.,    -2.),
    ( 15.66,  -2.86,  -26.8,   -4.5),
    (   16.,   -1.3,   -28.,   -4.5),
    (  17.2,   -0.9,   -34.,   -4.4),
    ( 18.48,    0.4,  -41.7,   -4.3),
    (   20.,     4.,  -49.3,   -2.4),
    ( 21.52,    8.7,  -54.7,    0.7),
    (  22.8,   13.9,   -50.,   3.45),
    (23.664,   16.3,   -40.,     2.),
    (   24.,    17.,   -34.,   -1.7),
    (24.336,   17.2,   -28.,   -4.1),
    (  25.2,    17.,   -16.,   -9.5),
    ( 26.48,    13.,   -12.,  -12.8),
    (   28.,     9.,    -8.,  -10.5),
    ( 29.52,     4.,    -5.,    -6.),
    (   32.,     0.,     0.,     0.),
)
# Chest (zero) and these three guide displacements form a tetrahedron
# containing the complete arc. Barycentric weights reproduce the curve
# with only four influences, including the folded-under hem.
_PANELS = (
    ('CapeFall', (33., -16., 663.), (48., -25., 647.), (-33., -90.,   5.)),
    ('CapeTip',  (39.,   2., 666.), (59.,   1., 655.), ( 56., -43.,  28.)),
    ('CapeBack', (34.,  12., 662.), (55.,  17., 655.), ( 38.,   3., -48.)),
)


def _ease(x, a, b):
    t = min(1., max(0., (x-a)/(b-a)))
    return t*t*(3.-2.*t)


def _mirror(p, sign):
    return Vector((p[0]*sign, p[1], p[2]))*SCALE


def _profile(u):
    for a, b in zip(_ARC, _ARC[1:]):
        if a[0] <= u <= b[0]:
            return Vector(a[1:]).lerp(Vector(b[1:]), (u-a[0])/(b[0]-a[0]))
    return Vector((0., 0., 0.))


def build(rig, plan=None):
    bones = rig.data.edit_bones
    for side, sign in _SIDES:
        for label, start, end, _ in _PANELS:
            b = bones.new(label+'.'+side)
            b.parent = bones['Chest']
            b.head, b.tail = _mirror(start, sign), _mirror(end, sign)
            b.align_roll(Vector((0., 0., 1.)))


def weights(rig, plan=None):
    collar = bpy.data.objects['Collar']
    verts = collar.data.vertices
    if len(verts) != 96+80*len(_FLOW):
        raise ValueError('Expected two lapels and nine scalloped collar rows')
    base = collar.vertex_groups['Chest']
    solve = Matrix(tuple(q[3] for q in _PANELS)).transposed().inverted()
    for side, sign in _SIDES:
        groups = [collar.vertex_groups.new(name=q[0]+'.'+side) for q in _PANELS]
        for j in range(7, 32):
            u = 8*(j//8+_SAMPLES[j%8])
            arc = _profile(u)
            crown = _ease(u, 9., 18.)*_ease(u, 30., 26.)
            bridge = _ease(u, 22., 25.)*_ease(u, 29., 26.)
            back = _ease(u, 23.5, 27.)*_ease(u, 31., 28.)
            for i in range(3, len(_FLOW)):
                k = 96+i*80+(sign*j)%80
                d = arc*_FLOW[i]
                d.z += _ROUND[i]*crown + _BRIDGE[i]*bridge
                d.y += _RETURN[i]*back
                if i == 8:
                    # Turn the hem down instead of folding it through the
                    # reverse face at the short, densely sampled notches.
                    turn = (verts[k-80].co-verts[k].co)/SCALE
                    turn.x *= sign
                    # Ease the hem over the sleeve crown: at three-quarter
                    # view a flat return lets a sliver of rear hair through.
                    turn.z -= 1. + .32*_ease(u,21.,22.7)*_ease(u,24.9,23.5)
                    d += turn*(_ease(u, 8., 12.)*_ease(u, 32., 28.))
                w = solve @ d
                if min(w) < -1.e-6 or sum(w) > 1.+1.e-6:
                    raise ValueError(f'Cape guide range: {i}, {j}, {w}')
                base.add([k], max(0., 1.-sum(w)), 'REPLACE')
                for group, weight in zip(groups, w):
                    if weight > 0.:
                        group.add([k], weight, 'REPLACE')


def pose(rig):
    bones = rig.pose.bones
    chest = bones['Chest']
    inv = chest.bone.matrix_local @ chest.matrix.inverted()
    for side, sign in _SIDES:
        arm = bones['UpperArm.'+side]
        delta = inv @ arm.matrix @ arm.bone.matrix_local.inverted()
        axis = (arm.bone.tail_local-arm.bone.head_local).normalized()
        moved = delta.to_quaternion() @ axis
        travel = (moved-axis).length
        reach = _ease(travel, .20, 1.)
        # The side petal still hangs at half raise. Only a high lateral
        # reach pushes its upper lip completely above the sleeve.
        lateral = _ease(abs(moved.x), .49, .56)
        hang = _ease(travel, .31, .72)*(1.-.095*_ease(travel, .72, 1.)
                                         -.345*_ease(travel, .985, 1.102)*lateral)
        # Roll the front lip towards the sleeve during a wave, then let
        # the very highest reach press the lip back up from underneath.
        roll = _ease(travel, .79, 1.)*(1.-.72*_ease(travel, 1.024, 1.081))*lateral
        tuck = _ease(travel, .33, .60)*(1.-_ease(travel, .75, .95))
        # A forward reach leaves space beneath the tip that a lateral
        # reach fills. Let the scallop settle onto the former only; release
        # that weight as the arm rises into the crest of the gesture.
        settle = (.95*_ease(travel, .60, .90)*(1.-_ease(abs(moved.x), .462, .503))
                  *(1.-.73*_ease(travel, .935, 1.025)))
        for label, _, _, (x, y, z) in _PANELS:
            b = bones[label+'.'+side]
            drop = hang*(.51*x+.34*z) - roll*(.078*y+.171*x) - tuck*(.13*y+.18*x)
            edge = settle*(.285*x-.021*y+.06*z)
            offset = _mirror((x*reach+.02*edge, y*reach, z*reach-drop-edge), sign)
            b.location = b.bone.matrix_local.to_quaternion().inverted() @ offset
