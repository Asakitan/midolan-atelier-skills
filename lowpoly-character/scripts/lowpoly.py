"""Low-poly character kit for Blender build scripts (blender -b --factory-startup -P build.py).

Coordinates follow sheet.py: sheet pixels, x right in the front view, y towards the back, z up.
"""
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

SCALE = 0.002


def oval(n, x0, x1, y0, y1, z, p=2.0):
    """Closed ring starting at the front centre; p > 2 squares the section off."""
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    ring = []
    for i in range(n):
        s, c = math.sin(2 * math.pi * i / n), math.cos(2 * math.pi * i / n)
        ring.append((cx + hx * math.copysign(abs(s) ** (2 / p), s), cy - hy * math.copysign(abs(c) ** (2 / p), c), z))
    return ring


def table(rows, z):
    """Linear interpolation in [(z, a, b, ...), ...]."""
    rows = sorted(rows)
    if z <= rows[0][0]:
        return rows[0][1:]
    for lo, hi in zip(rows, rows[1:]):
        if z <= hi[0]:
            k = (z - lo[0]) / (hi[0] - lo[0])
            return tuple(a + (b - a) * k for a, b in zip(lo[1:], hi[1:]))
    return rows[-1][1:]


def curve(points, count, bias=1.0):
    """Catmull-Rom through points, count samples by arc length; bias > 1 crowds them towards the tip."""
    p = [Vector(q) for q in points]
    p = [p[0] * 2 - p[1]] + p + [p[-1] * 2 - p[-2]]
    dense = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        for k in range(16):
            t = k / 16
            dense.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    dense.append(p[-2])
    dist = [0.0]
    for a, b in zip(dense, dense[1:]):
        dist.append(dist[-1] + (b - a).length)
    out, j = [], 0
    for i in range(count):
        want = dist[-1] * (1 - (1 - i / (count - 1)) ** bias)
        while j < len(dist) - 2 and dist[j + 1] < want:
            j += 1
        k = (want - dist[j]) / max(dist[j + 1] - dist[j], 1e-9)
        out.append(dense[j].lerp(dense[j + 1], min(1, k)))
    return out


class Shape:
    def __init__(self, name):
        self.name, self.v, self.f, self.m, self.uv, self.seams = name, [], [], [], [], []

    def add(self, points):
        base = len(self.v)
        self.v += [tuple(p) for p in points]
        return list(range(base, len(self.v)))

    def face(self, idx, mat, uv=None):
        self.f.append(tuple(idx))
        self.m.append(mat)
        self.uv.append(uv or [(0.5, 0.5)] * len(idx))

    def grid(self, rows, mat, close=True, seam=None):
        """Quads between rows. A closed grid gets one lengthwise UV seam, by default at the back."""
        ids = [self.add(r) for r in rows]
        n, m = len(rows[0]), len(rows) - 1
        if close:
            c = n // 2 if seam is None else seam
            self.seams += [(a[c], b[c]) for a, b in zip(ids, ids[1:])]
        k = n if close else n - 1
        for i in range(m):
            for j in range(k):
                self.face((ids[i][j], ids[i][(j + 1) % n], ids[i + 1][(j + 1) % n], ids[i + 1][j]),
                          mat(i, j) if callable(mat) else mat,
                          [(j / k, i / m), ((j + 1) / k, i / m), ((j + 1) / k, (i + 1) / m), (j / k, (i + 1) / m)])
        return ids

    def ladder(self, ring, mat):
        """Close an even ring with quad rungs instead of a triangle fan."""
        n = len(ring)
        self.seams += [(ring[i], ring[(i + 1) % n]) for i in range(n)]
        for i in range(n // 2 - 1):
            self.face((ring[i], ring[i + 1], ring[n - 2 - i], ring[n - 1 - i]), mat)

    def tip(self, ring, point, mat, seam=None):
        t = self.add([point])[0]
        n = len(ring)
        self.seams.append((ring[n // 2 if seam is None else seam], t))
        for j in range(n):
            self.face((ring[j], ring[(j + 1) % n], t), mat, [(j / n, 1), ((j + 1) / n, 1), ((j + .5) / n, 1)])

    def lock(self, points, width, thick, out, mat, rings=7, sides=4, root=0.35, belly=0.35, blunt=0.0, across=None, bias=1.0):
        """Tapered hair clump along points, broad side facing out.

        Pass across for clumps whose tip flicks outwards: the width axis stays fixed, so the section
        cannot collapse when the path turns parallel to out.
        """
        path = curve(points, rings, bias)
        rows = []
        for i, c in enumerate(path if blunt else path[:-1]):
            t = 1 - (1 - i / (rings - 1)) ** bias
            tangent = (path[min(i + 1, rings - 1)] - path[max(0, i - 1)]).normalized()
            if across is None:
                side = tangent.cross(Vector(out)).normalized()
            else:
                side = Vector(across)
                side = (side - tangent * side.dot(tangent)).normalized()
            normal = side.cross(tangent).normalized()
            k = root + (1 - root) * math.sin(min(1, t / belly) * math.pi / 2) if t < belly else 1 - (1 - blunt) * ((t - belly) / (1 - belly)) ** 2.2
            w, h = width / 2 * k, thick / 2 * ((0.4 + 0.6 * k) if t < belly or blunt else (0.1 + 0.9 * k))
            if sides == 4:
                section = [(1, 0), (0, 1), (-1, 0), (0, -0.7)]
            else:
                section = [(1, 0), (0.5, 0.85), (-0.5, 0.85), (-1, 0), (-0.5, -0.6), (0.5, -0.6)]
            rows.append([c + side * w * a + normal * h * b for a, b in section])
        under = sides * 3 // 4
        ids = self.grid(rows, mat, seam=under)
        end = mat(0, 0) if callable(mat) else mat
        self.ladder(ids[0], end)
        if blunt:
            self.ladder(ids[-1], end)
        else:
            self.tip(ids[-1], path[-1], end, seam=under)

    def mirror(self):
        n = len(self.v)
        self.v += [(-x, y, z) for x, y, z in self.v]
        self.f += [tuple(i + n for i in reversed(f)) for f in self.f]
        self.m += list(self.m)
        self.uv += [list(reversed(u)) for u in self.uv]
        self.seams += [(a + n, b + n) for a, b in self.seams]
        return self

    def build(self, colors, angle=40, collection=None):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata([[c * SCALE for c in p] for p in self.v], [], self.f)
        names = sorted(set(self.m))
        for name in names:
            me.materials.append(material(name, colors[name]))
        layer = me.uv_layers.new(name='Param')
        for poly, mat, uv in zip(me.polygons, self.m, self.uv):
            poly.material_index = names.index(mat)
            for li, c in zip(poly.loop_indices, uv):
                layer.data[li].uv = c
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        for a, b in self.seams:
            edge = bm.edges.get((bm.verts[a], bm.verts[b]))
            if edge:
                edge.seam = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if angle:
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(angle))
        ob = bpy.data.objects.new(self.name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(name, color):
    mat = bpy.data.materials.get(name)
    if not mat:
        mat = bpy.data.materials.new(name)
        rgb = [linear(int(color[i:i + 2], 16) / 255) for i in (1, 3, 5)]
        mat.diffuse_color = (*rgb, 1)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes['Principled BSDF']
        bsdf.inputs['Base Color'].default_value = (*rgb, 1)
        bsdf.inputs['Roughness'].default_value = 0.8
    return mat


def report(objects):
    total = 0
    for ob in objects:
        ob.data.calc_loop_triangles()
        n = len(ob.data.loop_triangles)
        total += n
        print(f'  {ob.name:14s} {n:6d} tris   ngons {sum(len(p.vertices) > 4 for p in ob.data.polygons)}')
    print(f'TOTAL {total} tris')
    return total


VIEWS = {'front': (0, -1), 'left': (1, 0), 'back': (0, 1), 'right': (-1, 0)}


def shots(folder, views=('front', 'left', 'back', 'right'), u=(-240, 240), z=(-20, 860), px=2, engine='BLENDER_WORKBENCH', tag=''):
    """Orthographic renders on the canvas that compare.py expects. A view may also be (name, degrees)."""
    scene = bpy.context.scene
    cam = bpy.data.objects.get('ShotCam') or bpy.data.objects.new('ShotCam', bpy.data.cameras.new('ShotCam'))
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = max(u[1] - u[0], z[1] - z[0]) * SCALE
    cam.data.clip_end = 100
    scene.render.engine = engine
    scene.render.resolution_x, scene.render.resolution_y = int((u[1] - u[0]) * px), int((z[1] - z[0]) * px)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'Standard'
    if engine == 'BLENDER_WORKBENCH':
        s = scene.display.shading
        s.light, s.color_type, s.show_cavity, s.show_object_outline = 'STUDIO', 'MATERIAL', True, False
    for view in views:
        name, d = (view[0], (math.sin(math.radians(view[1])), -math.cos(math.radians(view[1])))) if isinstance(view, tuple) else (view, VIEWS[view])
        fwd, up = Vector((-d[0], -d[1], 0)), Vector((0, 0, 1))
        right = fwd.cross(up)
        mid = right * (u[0] + u[1]) / 2 * SCALE + up * (z[0] + z[1]) / 2 * SCALE
        cam.matrix_world = Matrix.Translation(mid - fwd * 10) @ Matrix((right, up, -fwd)).transposed().to_4x4()
        scene.render.filepath = str(Path(folder) / f'{tag}{name}.png')
        bpy.ops.render.render(write_still=True)
