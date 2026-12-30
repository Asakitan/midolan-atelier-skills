"""Arc-length sliding bands inside the sewn white cuffs. Only active for the fitted rig."""
import numpy as np


_SIDES = ('L', 'R')                     # Original sewn order, including R
_BANDS = (('CuffMid', 5), ('CuffEdge', 9))
_ROWS, _COLUMNS, _SECTORS = 12, 40, 8
_STEP = _COLUMNS // _SECTORS
_COUNT = _ROWS * _COLUMNS


def _controls(side):
    for i, (band, row) in enumerate(_BANDS, 1):
        for sector in range(_SECTORS):
            yield f'{band}.{sector:02d}.{side}', i, row, sector


def _field(points):
    """Return (12,40,17) non-negative weights: Forearm, 8 mid, 8 edge."""
    # Integrate a trapezoidal velocity over each angular sector. The first
    # and last fifth are quadratic, joined C1 to the central straight ramp.
    # At the 5 sampled columns t = 0, 1/8, 3/8, 5/8, 7/8. The next knot is
    # exact. Only two neighbours contribute, even at the periodic seam.
    i, j = np.divmod(np.arange(_COLUMNS), _STEP)
    t = np.maximum(j-.5, 0.)[:, None]/(_STEP-1.)
    eye = np.eye(_SECTORS)
    angular = (1.-t)*eye[i] + t*eye[(i+1) % _SECTORS]

    # Real sewn meridians: the outer edge is tilted and scalloped, and the
    # first three intervals are much shorter than those near the lip.
    p = np.asarray(points, dtype=float).reshape(_ROWS, _COLUMNS, 3)
    arc = np.zeros((10, _COLUMNS))
    arc[1:] = np.cumsum(np.linalg.norm(np.diff(p[:10], axis=0), axis=-1), axis=0)
    field = np.zeros((_ROWS, _COLUMNS, 1+2*_SECTORS))
    a = arc[:6]/arc[5]
    b = (arc[5:]-arc[5])/(arc[9]-arc[5])
    field[:6, :, 0] = 1.-a
    field[:6, :, 1:9] = a[..., None]*angular
    field[5:10, :, 1:9] = (1.-b[..., None])*angular
    field[5:10, :, 9:] = b[..., None]*angular
    # Inner piping and lining return with their own lip, never toward row 8.
    field[10:] = field[9]
    return field


def expand(side_vertices, delta):
    """NumPy oracle: (...,3,8,3) world offsets -> (...,12,40,3), same units.

    side_vertices is one unposed half of Cuffs in its native 12 x 40 order.
    The seam (delta[...,0,:,:]) is pinned by the black sleeve, not simulated.
    """
    d = np.asarray(delta, dtype=float)
    if d.shape[-3:] != (3, _SECTORS, 3):
        raise ValueError('Expected cuff offsets ending in (3,8,3)')
    controls = d[..., 1:, :, :].reshape(*d.shape[:-3], 2*_SECTORS, 3)
    return np.einsum('ijk,...kl->...ijl', _field(side_vertices)[:, :, 1:], controls)


def build(rig, plan):
    """Edit mode. Each band slides independently in the same Forearm frame."""
    import bpy
    from lowpoly import SCALE

    obj = bpy.data.objects['Cuffs']
    verts = obj.data.vertices
    if len(verts) != 2*_COUNT:
        raise ValueError('Expected two 12 x 40 cuffs')
    to_rig = rig.matrix_world.inverted() @ obj.matrix_world
    bones = rig.data.edit_bones
    for half, side in enumerate(_SIDES):
        parent = bones['Forearm.' + side]
        step = parent.vector.normalized()*(3.*SCALE)
        for name, _, row, sector in _controls(side):
            index = half*_COUNT + row*_COLUMNS + sector*_STEP
            head = to_rig @ verts[index].co
            bone = bones.new(name)
            bone.parent = parent
            bone.head, bone.tail = head, head + step
            bone.align_roll(parent.z_axis)
            bone.use_deform = True


def weights(rig, plan):
    """Object mode, directly after sleeve_rig.weights. Keep non-skin groups."""
    import bpy

    obj = bpy.data.objects['Cuffs']
    xyz = np.empty((2, _COUNT, 3), dtype=np.float32)
    obj.data.vertices.foreach_get('co', xyz.ravel())
    for half, side in enumerate(_SIDES):
        start = half*_COUNT
        forearm = obj.vertex_groups['Forearm.' + side]
        groups = [forearm] + [obj.vertex_groups.new(name=name)
                              for name, *_ in _controls(side)]
        field = _field(xyz[half]).reshape(_COUNT, len(groups))
        # Leave the original row 0 membership untouched, including its ID.
        forearm.remove(list(range(start+_COLUMNS, start+_COUNT)))
        for k, row in enumerate(field[_COLUMNS:], start+_COLUMNS):
            for slot in np.flatnonzero(row):
                groups[slot].add([k], float(row[slot]), 'REPLACE')
