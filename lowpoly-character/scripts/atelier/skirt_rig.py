"""Three overlapping fans on the standing bell, with a separate waist stay.

The 80 meridians in tailor._skirt run from centre front towards +X (L).
Both ends turn back into the garment: index by the sewn meridian, not by a
nearest bone or a polar angle computed from the rolled, pleated surface.
"""
from math import cos, exp, radians, sin, sqrt, tau

import bpy
from mathutils import Quaternion, Vector

from lowpoly import SCALE


# Suffix, angular response to front lift and to the gentler lateral motion.
_SECTORS = (
    ('Front',   1., 1.), ('Front.L', .80, .90), ('Side.L', .40, .72),
    ('Back.L',  0., .40), ('Back',   0., .32), ('Back.R', 0., .40),
    ('Side.R', .40, .72), ('Front.R', .80, .90),
)
# Band, pivot height, pivot radius, target ring, gain. Independent pelvis
# children avoid compounding the bend and yaw down the three levels.
_TIERS = (
    ('SkirtUpper', 518.,  6.,  9, .36),
    ('SkirtMid',   510., 12., 11, .72),
    ('SkirtHem',   498., 18., 14, 1.),
)
_N = 80
_STEP = _N // len(_SECTORS)


def _smooth(t):
    return t*t*(3. - 2.*t)


def build(rig, plan):
    bones = rig.data.edit_bones
    points = bpy.data.objects['Skirt'].data.vertices
    if len(points) != 20*_N:
        raise ValueError('Skirt requires the 20 × 80 turned rings of the standing design')
    for i, (suffix, _, _) in enumerate(_SECTORS):
        angle = tau*i / len(_SECTORS)
        radial = Vector((sin(angle), -cos(angle), 0.))
        for name, height, radius, ring, _ in _TIERS:
            bone = bones.new(name + '.' + suffix)
            bone.parent = bones['Pelvis']
            bone.head = SCALE * (Vector((0., 1., height)) + radius*radial)
            bone.tail = points[ring*_N + i*_STEP].co
            bone.align_roll(radial)


def weights(rig, plan):
    skirt = bpy.data.objects['Skirt']
    points = skirt.data.vertices
    # One height per whole ring. In particular every edge and the underside
    # of the turned hem have the *same* weights as the outside of that lip.
    levels = [sum(points[i+j].co.z for j in range(_N))/(_N*SCALE)
              for i in range(0, len(points), _N)]
    zones = ((2, 'Spine'), (6, 'Pelvis')) + tuple((r, n) for n, _, _, r, _ in _TIERS)
    if 'hem_edge_ring' in plan:
        rig['hem_edge_ring'] = plan['hem_edge_ring']
    groups = {}
    for _, name in zones:
        names = [name+'.'+s for s, _, _ in _SECTORS] if name.startswith('Skirt') else [name]
        groups[name] = [skirt.vertex_groups.new(name=n) for n in names]

    for row, z in enumerate(levels):
        # Rows 18 and 19 of the deep lining return to the height of row 9.
        # They must share its actual carriers, not the moving hem's, even
        # though their *topological* indices follow the last outer ring.
        if 'hem_edge_ring' in plan and row >= plan['hem_edge_ring']+2:
            blend = [(_TIERS[0][0], 1.)]
        elif row <= zones[0][0]:
            blend = [('Spine', 1.)]
        elif row >= zones[-1][0]:
            blend = [(_TIERS[-1][0], 1.)]
        else:
            for (a, upper), (b, lower) in zip(zones, zones[1:]):
                if a <= row <= b:
                    u = _smooth((levels[a]-z)/(levels[a]-levels[b]))
                    blend = [(upper, 1.-u), (lower, u)]
                    break
        for col in range(_N):
            i, j = divmod(col, _STEP)
            # Integrate a linear ramp in the first and last panel only,
            # keeping constant slope in between. A whole-sector smoothstep
            # concentrates the front lift in the middle of the short lining.
            t = 0. if j == 0 else (j-.5)/(_STEP-1)
            for band, w in blend:
                g = groups[band]
                pair = [(0, w)] if len(g) == 1 else [(i, w*(1.-t)), ((i+1) % len(g), w*t)]
                for slot, value in pair:
                    if value > 0.:
                        g[slot].add([row*_N+col], value, 'REPLACE')


# Additional pressure from the advancing L knee, in sewn meridian order.
# Keep the support side down, easing the travel across the outer L pleats.
_KNEE = (.52, .65, .31, .037, 0., 0., .02, .12)
_SPREAD = (0., 1.10, .68, 0., 0., 0., .13, .13)
_TRAIL = tuple(exp(-.215*i)*sin(.385*i) for i in range(1, 17))


def _drape(rig, sway, lift, twist, push, drift, yaw, lag, *, free_hem=False):
    for i, (suffix, front, response) in enumerate(_SECTORS):
        angle = tau*i/len(_SECTORS)
        lateral = sin(angle)
        for name, _, _, _, gain in _TIERS:
            bone = rig.pose.bones[name+'.'+suffix]
            rest = bone.bone.matrix_local.to_quaternion()
            # The upper fan responds first. The free lip gets the full
            # delayed swing and spreads laterally to clear the hidden knee.
            sweep = (sway + drift*gain)*response*gain
            turn = (twist + yaw*gain)*response*gain
            pressure = push + lag*gain
            if name == 'SkirtHem' and front:
                sweep += .11*lateral*max(0., lift + _SPREAD[i]*pressure)
            pitch = radians((front*lift + _KNEE[i]*pressure)*gain)
            # The rolled design needed more forward clearance for the
            # knee. The thin edge is already outside that envelope. Ease
            # the advancing side instead of lifting the entire skirt.
            forward = free_hem and i not in (3, 4, 5)
            if forward:
                pitch *= (.245, .26, .28, 1., 1., 1., .44, .37)[i]
                if name == 'SkirtHem':
                    sweep *= .38 if i == 2 else .53
            q = (Quaternion((0., 0., 1.), radians(turn))
                 @ Quaternion((0., -1., 0.), radians(sweep))
                 @ Quaternion((-1., 0., 0.), pitch))
            bone.rotation_mode = 'QUATERNION'
            bone.rotation_quaternion = (rest.inverted() @ q @ rest).normalized()
            # Roll down most of the vertical rise while retaining forward
            # reach. The return is ~240 units below and ~35 forward of its
            # pivot. Without this correction both knees reveal the lining.
            if forward:
                rise = 246.*(1.-cos(pitch)) + 72.*cos(angle)*sin(pitch)
                drop = .46*gain*gain*rise
            else:
                rise = 240.*(1.-cos(pitch)) + 35.*cos(angle)*sin(pitch)
                drop = (.78-.20*lateral)*gain*gain*rise
            bone.location = rest.inverted() @ Vector((0., 0., -drop*SCALE))


def pose(rig, sway=0., lift=0., twist=0.):
    """Static controls in degrees: +X sweep, forward (-Y) lift, +Z twist."""
    _drape(rig, sway, lift, twist, 0., 0., 0., 0.)


def perform(rig, name, f, sway, lift, twist):
    """Causal weight transfer, with no previous-frame or playback state."""
    from motion_plan import PERIOD, beat, ramp
    now = beat(name, f)
    drift = yaw = lag = 0.
    # The dynamic rig gets its lag from integrating actual trajectories
    # in cloth_motion. Do not add a second synthetic oscillation on top.
    offsets = () if rig.get('tailor_cloth') else _TRAIL
    for age, w in enumerate(offsets, 1):
        past = beat(name, max(0., f-age))
        drift += w*(.21*(past['p'][0]-now['p'][0]) + .7*(past['skirt'][0]-sway))
        yaw += w*(.53*(past['tilt'][2]-now['tilt'][2]) + .52*(past['skirt'][2]-twist))
        lag += w*(past['skirt'][1]-lift)
    # Taper just the residual at the neutral join, not the acting curve.
    k = ramp(f, PERIOD, PERIOD-12)/sum(_TRAIL)
    push = 0.
    if name == 'Step':
        # Split the two-leg weight shift from the one-leg rise. The latter
        # follows heel elevation before the toe leaves the floor. Allow a
        # longer follow-through on the return than on the advancing knee.
        common = 3.7*min(1., abs(now['p'][0])/15.7)
        _, fore, up = now['foot']
        stride = .8*sqrt(max(0., up)/22.) - .2*fore/28.
        push = .4*(lift-common) + .6*19.1*stride
        lift = common
        lag *= .26 if lag < 0. else .83
    else:
        lift += .65*k*lag
        lag = 0.
    _drape(rig, sway, lift, twist, push, k*drift, k*yaw, k*lag,
           free_hem=name=='Step' and 'hem_edge_ring' in rig)


def stride(rig, name, f, pose):
    """Spread the 24 guides in pelvic space. No rotation is doubled at the hem."""
    from kinetic15 import pelvis_knees
    from stride_skirt15 import panels
    shift=panels(name,f,pose['s'],pelvis_knees(pose))
    for j,(tier,*_) in enumerate(_TIERS):
        for i,(sector,*_) in enumerate(_SECTORS):
            pb=rig.pose.bones[tier+'.'+sector]
            pb.rotation_quaternion=(1.,0.,0.,0.)
            rest=pb.bone.matrix_local.to_quaternion()
            pb.location=rest.inverted() @ (Vector(shift[j,i])*SCALE)
