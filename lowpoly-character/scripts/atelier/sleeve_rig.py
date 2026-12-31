"""Carry the original black sleeve around an elbow, without a corrective mesh.

The cloth bends around a tangent fillet, not through a weighted sum of two
rotated tubes. Shoulder motion is common to both bones and cancels from
the solve. Each station bakes ordinary local TRS, including on export.
"""
from math import asin, degrees, hypot, pi, sin, tan

import bpy
from mathutils import Quaternion, Vector

from lowpoly import SCALE


_WIDTH = 40
_BLACK, _WHITE = 23, 12
_SIDES = ('L', 'R')                 # positive X first, then its sewn mirror
_PARENTS = {'U': 'UpperArm', 'F': 'Forearm'}
_BEND = range(5, 18)               # centres from -86.93 through +62.54
_ELBOW = 11


def _smooth(t):
    t = max(0., min(1., t))
    return t*t*(3.-2.*t)


def _groups(row, side):
    # Three central rings have coincident carriers, one on either parent.
    # While baked they agree exactly. A small extra FK edit in a viewer
    # instead blends across the hinge, rather than moving a rigid cut.
    lower = {10: .075, 11: .5, 12: .78}.get(row, float(row > _ELBOW))
    for key, w in (('U', 1.-lower), ('F', lower)):
        if w:
            yield f'Sleeve{key}.{row:02d}.{side}', key, w


def _ids(side, row, count):
    first = (count*_SIDES.index(side)+row)*_WIDTH
    return list(range(first, first+_WIDTH))


def build(rig, plan):
    """Edit mode. The bone head is the original centre of the actual ring."""
    vertices = bpy.data.objects['Sleeves'].data.vertices
    cuffs = bpy.data.objects['Cuffs'].data.vertices
    if len(vertices) != 2*_BLACK*_WIDTH or len(cuffs) != 2*_WHITE*_WIDTH:
        raise ValueError('Expected the standing sleeves: 23 + 12 rings of 40 per side')
    bones = rig.data.edit_bones
    for side in _SIDES:
        seam = zip(_ids(side, _BLACK-1, _BLACK), _ids(side, 0, _WHITE))
        if any((vertices[i].co-cuffs[j].co).length > 1.e-6 for i, j in seam):
            raise ValueError(f'Sleeve binding out of order: {side}')
        upper = bones['UpperArm.'+side].vector.normalized()
        lower = bones['Forearm.'+side].vector.normalized()
        for i in _BEND:
            centre = sum((vertices[j].co for j in _ids(side, i, _BLACK)), Vector())/_WIDTH
            axis = (upper+lower).normalized() if i == _ELBOW else (upper if i < _ELBOW else lower)
            for name, kind, _ in _groups(i, side):
                bone = bones.new(name)
                bone.head, bone.tail = centre, centre+axis*(5.*SCALE)
                bone.parent = bones[_PARENTS[kind]+'.'+side]
                bone.use_deform = True
                bone.align_roll(Vector((0., 1., 0.)))


def weights(rig, plan):
    """Object mode. The shared stitch and entire white return stay on Forearm."""
    for name, count in (('Sleeves', _BLACK), ('Cuffs', _WHITE)):
        groups = bpy.data.objects[name].vertex_groups
        for group in list(groups):
            if group.name in rig.data.bones:
                groups.remove(group)
        for side in _SIDES:
            forearm = groups.new(name='Forearm.'+side)
            if name == 'Cuffs':
                first = _SIDES.index(side)*_WHITE*_WIDTH
                forearm.add(list(range(first, first+_WHITE*_WIDTH)), 1., 'REPLACE')
                continue
            upper = groups.new(name='UpperArm.'+side)
            for i in range(_BLACK):
                ids = _ids(side, i, _BLACK)
                if i in _BEND:
                    for key, _, weight in _groups(i, side):
                        groups.new(name=key).add(ids, weight, 'REPLACE')
                else:
                    (upper if i < _ELBOW else forearm).add(ids, 1., 'REPLACE')


def _fillet(u, v, angle, t, span):
    """Circular arc tangent at -span*u and +span*v about the elbow.

    Squared half-angle ratios keep the straight-elbow limit finite without
    constructing a distant centre of curvature or a near-zero normal.
    """
    half = .5*angle
    if half < 1.e-6:
        return span*(t*t*v - (1.-t)**2*u)
    return span*(sin(t*half)**2*v - sin((1.-t)*half)**2*u)/sin(half)**2


def _ease_elbow(rig, side, flex):
    """Fair the outside of the bent sleeve without shifting the arm or wrist.

    At a large bend the lit meridian lies outside the centreline fillet.
    Distribute its change in tangent with a chord-length Laplacian. Apply
    identical world offsets to both carriers on the three blended rings.
    """
    gain = .51*_smooth((flex-34.)/60.)
    if not gain:
        return
    from sleeve import panels, seam_u
    mesh = bpy.data.objects['Sleeves'].data
    levels = panels()[0][1]
    span, frames, points = [], [], []
    for row in range(7, 16):
        group = [rig.pose.bones[name] for name, _, _ in _groups(row, side)]
        bases = [pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @
                 pb.bone.matrix_local for pb in group]
        # Preserve the original seam position and its real non-uniform V.
        phase = _WIDTH*seam_u(levels[row])
        j = _ids(side, row, _BLACK)[int(phase)]
        start = mesh.vertices[j].co.lerp(mesh.vertices[j+1].co, phase-int(phase))
        bind = group[0].bone.matrix_local.inverted() @ start
        points.append(bases[0] @ group[0].matrix_basis @ bind)
        span.append(group)
        frames.append(bases)
    curve = points[:]
    for _ in range(4):
        delta = [(b-a).length for a, b in zip(curve, curve[1:])]
        old = curve[:]
        for i, strength in enumerate((.22, .72, 1., 1., 1., .72, .22), 1):
            u = delta[i-1]/(delta[i-1]+delta[i])
            secant = old[i-1].lerp(old[i+1], u)
            curve[i] = old[i].lerp(secant, .60*strength)
    # Ease across the two long chords at a raised elbow. Return the upper
    # ray to the chest frame so leaning or spinning alone does not fire it.
    bones = rig.pose.bones
    chest = bones['Chest']
    upper = bones['UpperArm.'+side].vector.normalized()
    fore = bones['Forearm.'+side].vector.normalized()
    level = (chest.bone.matrix_local @ chest.matrix.inverted()).to_3x3()
    rise = (level @ upper).normalized().z
    ease = _smooth((flex-57.)/35.)*_smooth((rise+.80)/.25) if rig.get("atelier_edition")==16 else 0.
    outward = (upper-fore).normalized()*(SCALE*ease)
    # Stations 7–15. The paired carriers on 10–12 translate identically.
    offsets = (.25, .84, .85, -.04, -.38, .15, .75, .94, .40)
    fullness = (.017, .049, .052, 0., 0., 0., .020, .024, .012)
    for i, (group, bases, pos, target) in enumerate(zip(span, frames, points, curve)):
        shift = (target-pos)*gain + outward*offsets[i]
        for pb, base in zip(group, bases):
            pb.location += base.to_quaternion().inverted() @ shift
            pb.scale.x *= 1.+ease*fullness[i]
            pb.scale.z *= 1.+ease*fullness[i]


def pose(rig):
    """Run after evaluating the arm controls. Key location, quaternion and scale."""
    bones = rig.pose.bones
    identity = Quaternion()
    for side in _SIDES:
        arm, fore = bones['UpperArm.'+side], bones['Forearm.'+side]
        elbow = fore.bone.head_local
        u = (arm.bone.tail_local-arm.bone.head_local).normalized()
        v = (fore.bone.tail_local-elbow).normalized()
        delta = (arm.bone.matrix_local @ arm.matrix.inverted() @
                 fore.matrix @ fore.bone.matrix_local.inverted()).to_quaternion()
        bent = delta @ v
        rest, swing = u.rotation_difference(v), u.rotation_difference(bent)
        twist = swing.inverted() @ delta @ rest
        if twist.w < 0.:
            twist.negate()
        angle = 2.*asin(min(1., .5*(u-bent).length))
        flex = degrees(angle)
        # R = span / tan(flex/2). Leave room for the 24–29 unit sleeve
        # radius at deep bends, without rounding the whole arm at rest.
        reach = 32.5*tan(.5*angle)
        # Stop before the first gathered crest (ring 17, +62.54). Rolling
        # through it would pinch the short inside edges at 126 degrees.
        span = SCALE*min(62., .5*(29.+reach+hypot(29.-reach, 6.)))
        correct = _smooth((flex-10.)/55.)
        # The arc cuts span*tan(angle/4) inside the bony hinge. At 116°
        # that would put the elbow *outside* the fabric. Ease the centre
        # back over the point of the elbow, leaving a fold on the inside.
        depth = span*tan(.25*angle)/SCALE
        onset = min(6., max(0., depth-11.))
        lift = max(0., depth-17.)+onset**2/12.  # C1 positive part of depth-14
        relief = (u-bent).normalized()*(SCALE*lift)
        for i in _BEND:
            groups = tuple(_groups(i, side))
            centre = bones[groups[0][0]].bone.head_local-elbow
            d = centre.dot(u if i <= _ELBOW else v)
            t = min(1., max(0., .5+.5*d/span))
            # Spread pronation farther than the bend. A sudden forearm roll
            # at the most compressed section inverts the pleat triangles.
            s = d/SCALE
            roll = .68 + s*(.68/94. if s < 0. else .32/66.)
            flat = .5 if i == _ELBOW else float(i > _ELBOW)
            ref = t+correct*(flat-t)
            q = (identity.slerp(swing, t) @ identity.slerp(twist, roll) @
                 identity.slerp(rest, ref).inverted())
            if t <= 0. or t >= 1.:
                pivot = centre if t <= 0. else delta @ centre
            else:
                offset = centre-_fillet(u, v, rest.angle, t, span)
                pivot = _fillet(u, bent, angle, t, span)+(1.-correct)*(q @ offset)
            pivot = pivot+relief*max(0., 1.-(s/67.)**2)**2

            # Only deep flexes ease the projecting gathers along the tangent.
            radial = 1.-.065*_smooth((flex-104.)/20.)*sin(pi*t)**.85
            gather = min(1., max(0., (s-8.)/20.))*min(1., max(0., (75.-s)/18.))
            along = 1.-.6*_smooth((flex-98.)/25.)*gather
            for name, kind, _ in groups:
                pb = bones[name]
                basis = pb.bone.matrix_local.to_quaternion()
                local = basis.inverted()
                parent_inv = identity if kind == 'U' else delta.inverted()
                pb.rotation_mode = 'QUATERNION'
                pb.location = local @ (parent_inv @ pivot - centre)
                pb.rotation_quaternion = (local @ parent_inv @ q @ basis).normalized()
                pb.scale = (radial, along, radial)
        _ease_elbow(rig, side, flex)
