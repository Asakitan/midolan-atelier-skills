"""One shared UV atlas for a low-poly character, painted from model-space positions (runs inside Blender)."""
import bpy
import numpy as np

from lowpoly import SCALE


def unwrap(objects, boost=None, margin=0.004):
    """Seam unwrap, equal texel density, then boost[name] scales the islands that need more pixels."""
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = objects[0]
    for ob in objects:
        ob.select_set(True)
        layer = ob.data.uv_layers.new(name='UVMap')
        ob.data.uv_layers.active = layer
        layer.active_render = True
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.001)
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode='OBJECT')
    for ob in objects:
        k = (boost or {}).get(ob.name, 1)
        if k != 1:
            for d in ob.data.uv_layers['UVMap'].data:
                d.uv = d.uv * k
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='FRACTION', margin=margin)
    bpy.ops.object.mode_set(mode='OBJECT')


def raster(objects, size):
    """Per-texel position (sheet units), Param UV and (object, material) key."""
    pos = np.zeros((size, size, 3), np.float32)
    par = np.zeros((size, size, 2), np.float32)
    key = np.full((size, size), -1, np.int16)
    hits = np.zeros((size, size), np.uint8)
    keys = []
    for ob in objects:
        me = ob.data
        me.calc_loop_triangles()
        n = len(me.loops)
        uv, pa, co = np.empty(n * 2, np.float32), np.empty(n * 2, np.float32), np.empty(len(me.vertices) * 3, np.float32)
        me.uv_layers['UVMap'].data.foreach_get('uv', uv)
        me.uv_layers['Param'].data.foreach_get('uv', pa)
        me.vertices.foreach_get('co', co)
        uv, pa, co = uv.reshape(-1, 2) * size, pa.reshape(-1, 2), co.reshape(-1, 3) / SCALE
        base = len(keys)
        keys += [(ob.name, m.name) for m in me.materials]
        for tri in me.loop_triangles:
            loops = list(tri.loops)
            a, b, c = uv[loops]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-6:
                continue
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1, size)
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            wb = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / det
            wc = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / det
            wa = 1 - wb - wc
            inside = (wa >= 0) & (wb >= 0) & (wc >= 0)
            w = np.stack([wa, wb, wc], -1)[inside]
            box = np.s_[y0:y1, x0:x1]
            pos[box][inside] = w @ co[list(tri.vertices)]
            par[box][inside] = w @ pa[loops]
            key[box][inside] = base + tri.material_index
            hits[box][inside] += 1
    print(f'atlas coverage {(key >= 0).mean():.1%}, overlapping texels {(hits > 1).mean():.3%}')
    return pos, par, key, keys


def pad(image, filled, steps):
    image, filled = image.copy(), filled.copy()
    for _ in range(steps):
        for axis, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            near = np.roll(filled, d, axis) & ~filled
            image[near] = np.roll(image, d, axis)[near]
            filled |= near
    return image


def half(image):
    return (image[::2, ::2] + image[1::2, ::2] + image[::2, 1::2] + image[1::2, 1::2]) / 4


def save(name, array, path, data=False):
    """array: rows bottom-up, values as stored in the file (sRGB for colour maps)."""
    h, w = array.shape[:2]
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    im = bpy.data.images.new(name, w, h, alpha=False, is_data=data)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = array if array.ndim == 3 else array[..., None]
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path)
    im.file_format = 'PNG'
    im.save()
    return im
