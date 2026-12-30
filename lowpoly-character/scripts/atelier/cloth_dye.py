"""Re-evaluate the moving folds in the standing model's existing UV layout.

In the neutral project the physical atlas is baked but the design coordinates
aren't stored. Recover the two longitudinal coordinates from the actual face
corners, then integrate the brush at the original 2 × 2 supersampling. Every
pixel outside the affected black sleeve strokes keeps its original RGB.
"""
import bpy
import numpy as np

import sleeve


def _covered(mesh, size):
    mesh.calc_loop_triangles()
    coords = np.array([p.uv[:] for p in mesh.uv_layers['UVMap'].data])*(2*size)
    design = sleeve._sleeve(False)
    samples = []
    for tri in mesh.loop_triangles:
        ids = tri.vertices[:]
        # Keep a margin of unchanged paint around the moving shoulder.
        if not all(1 <= j%920//40 <= 10 and 20 <= j%40 <= 39 for j in ids):
            continue
        face = tri.polygon_index
        param = dict(zip(design.f[face], design.uv[face]))
        corners = coords[list(tri.loops)]
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        x, y = np.meshgrid(np.arange(x0,x1), np.arange(y0,y1))
        p, q, r = corners
        a, b = q-p
        c, d = r-p
        X, Y = x+.5-p[0], y+.5-p[1]
        det = a*d-b*c
        t, s = (X*d-Y*c)/det, (Y*a-X*b)/det
        valid = (t>=0) & (s>=0) & (1-t-s>=0)
        bary = np.column_stack((1-t[valid]-s[valid], t[valid], s[valid]))
        uv = bary @ np.array([param[j] for j in ids])
        pixel = (y[valid]//2)*size+x[valid]//2
        samples.append(np.column_stack((pixel, np.full(len(uv), 1-2*(ids[0]//920)), uv)))
    pix, side, u, v = np.vstack(samples).T
    ids, which, count = np.unique(pix.astype(int), return_inverse=True, return_counts=True)

    def evaluate(mobile):
        colour = np.zeros((len(u), 3), 'f')
        # The satin light reads only the sign of x; its frame comes from u,v.
        sleeve._satin(colour, 'black', side, None, None, u, v, mobile=mobile)
        accum = np.zeros((len(ids),3), 'f')
        np.add.at(accum, which, colour)
        return np.clip(accum/count[:,None], 0., 1.)

    base, moving = evaluate(False), evaluate(True)
    touched = np.any(np.rint(base*255.) != np.rint(moving*255.), axis=1)
    return ids[touched], base[touched], moving[touched]


def dress(obj, target, *, finish=None):
    """Write a new, packed atlas without unpacking or saving over the original."""
    original = bpy.data.images['Midolan_BaseColor']
    size = 4096
    if tuple(original.size)!=(size,size) or len(obj.data.vertices)!=2*23*40:
        raise ValueError('Expected the fitted 4K standing model and the paired sleeve panels')
    if target.exists():
        raise FileExistsError(target)
    indices, neutral, moving = _covered(obj.data, size)
    pixels = np.empty((size*size,4),'f')
    original.pixels.foreach_get(pixels.ravel())
    # A moved UV island, new material or hand-edited sleeve must not silently
    # receive brush strokes registered to this particular standing design.
    if not len(indices) or np.abs(pixels[indices,:3]-neutral).max() > 1./255:
        raise ValueError('Standing sleeve dye does not match its rest-space formula')
    pixels[indices,:3] = moving
    if finish is not None:
        finish(pixels)
    atlas = bpy.data.images.new('Fold dye', size, size, alpha=False)
    atlas.pixels.foreach_set(pixels.ravel())
    atlas.filepath_raw = str(target)
    atlas.file_format = 'PNG'
    atlas.save()
    atlas.pack()
    original.user_remap(atlas)
    bpy.data.images.remove(original)
    atlas.name = 'Midolan_BaseColor'
    obj['motion_ink_texels'] = len(indices)
    return len(indices)
