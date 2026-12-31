"""Transparent single-figure prints; keep the registration and diptych lenses separate.

After NLA binding and before save: cameras = install(scene, 3)
In the disposable rendering process: lens.settings(final=True), then
with expose(scene, scene.objects[NAMES[key]]):
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
No camera markers, handlers, constraints, model transforms, or image resizing.
"""
from contextlib import contextmanager

import numpy as np

from light15 import lens_basis


# Native width, height, centre of the opaque horizontal span, horn top and
# sole baseline. Half-open bounds; alpha >= 128 ignores the old I04 fringe.
PAPER = {'I00': (832, 1216, 415.5, 228., 1057.), 'I04': (1037, 1516, 552., 55., 1474.)}
NAMES = {'I00': 'I00 · 合袖闭目 · 842', 'I04': 'I04 · 偏首回望 · 844'}


def shot(key, box, factor=3):
    """Return pose, region, pixels for lens.camera(pose,region=region,pixels=pixels)."""
    from cel16 import VIEWS
    if factor not in (2, 3):
        raise ValueError('Use 2x or 3x paper resolution')
    pose = (*VIEWS[key], 0.)
    right, down, _ = np.array(lens_basis(pose))
    w, h, cx, top, ground = PAPER[key]
    l, t, r, b = box
    # Hold the bottom anchor. Fit in one scale, never squeeze the hair laterally.
    margin = .02*h
    k = min((ground-top)/(b-t), 2*(min(cx,w-cx)-margin)/(r-l))
    centre = right*((l+r)*.5-(cx-w*.5)/k) + down*(b-(ground-h*.5)/k)
    return pose, (tuple(centre), w/k, h/k), int(factor*h)


def plan(scene, factor=3):
    """Read both posed skins, including the pressure of render-only ink hulls."""
    import bpy
    import cel16
    from contour16 import _weights
    from motion_review import SCALE, vertices
    before = scene.frame_current, scene.frame_subframe
    result = {}
    try:
        for key, frame in zip(cel16.CELS, cel16.FRAMES):
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            basis = np.array(lens_basis((*cel16.VIEWS[key], 0.)))[:2]
            lo, hi = [], []
            for obj in scene.objects:
                if obj.type != 'MESH' or obj.hide_render:
                    continue
                p = vertices(obj, graph) @ basis.T
                rim = obj.modifiers.get('Outline')
                ink = 0.
                if rim and rim.show_render and not rim.show_viewport:
                    ink = _weights(obj)[:, None]*abs(rim.thickness)/SCALE
                lo.append((p-ink).min(0))
                hi.append((p+ink).max(0))
            box = np.r_[np.min(lo, axis=0), np.max(hi, axis=0)]
            result[key] = (frame, *shot(key, box, factor))
    finally:
        scene.frame_set(before[0], subframe=before[1])
    return result


def install(scene, factor=3):
    """Call once in a fresh build. Do not call lens.camera: it edits AtelierCamera."""
    import bpy
    from mathutils import Matrix, Vector
    from lowpoly import SCALE
    specs = plan(scene, factor)
    group = bpy.data.collections.new('米多岚 · 立绘镜位')
    scene.collection.children.link(group)
    for key, (frame, pose, (centre, w, h), pixels) in specs.items():
        data = bpy.data.cameras.new(NAMES[key])
        data.type, data.sensor_fit, data.ortho_scale = 'ORTHO', 'VERTICAL', h*SCALE
        data.clip_start, data.clip_end, data.display_size = .01, 50., .085
        cam = bpy.data.objects.new(NAMES[key], data)
        group.objects.link(cam)
        r, d, n = np.array(lens_basis(pose))
        axes = Matrix(np.column_stack((r, -d, n))).to_4x4()
        cam.matrix_world = Matrix.Translation(Vector(np.array(centre)*SCALE+n*6.)) @ axes
        cam['cel_frame'] = frame
        cam['cel_size'] = [round(pixels*w/h), pixels]
    return {key: scene.objects[name] for key, name in NAMES.items()}


@contextmanager
def expose(scene, camera):
    """Pixel dimensions belong to the scene, so restore them as well as the lens."""
    r = scene.render
    prior = (scene.camera, scene.frame_current, scene.frame_subframe, r.filepath,
             r.resolution_x, r.resolution_y, r.resolution_percentage)
    try:
        scene.frame_set(camera['cel_frame'])
        scene.camera = camera
        r.resolution_x, r.resolution_y = camera['cel_size']
        r.resolution_percentage = 100
        yield
    finally:
        scene.frame_set(prior[1], subframe=prior[2])
        scene.camera, r.filepath = prior[0], prior[3]
        r.resolution_x, r.resolution_y, r.resolution_percentage = prior[4:]
