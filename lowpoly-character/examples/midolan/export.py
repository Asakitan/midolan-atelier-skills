"""blender -b midolan_paint.blend -P export.py -- OUT_DIR VERSION"""
import shutil
import sys
from pathlib import Path

import bpy

out, version = Path(sys.argv[-2]), sys.argv[-1]
if not version.startswith('v') or not version[1:].isdecimal():
    raise ValueError('Expected a version such as v002')
bpy.context.preferences.filepaths.save_version = 0
texture_dir = out / 'textures' / f'midolan_{version}'
if any(out.glob(f'midolan_{version}.*')) or any(out.glob(f'midolan_{version}_*')):
    raise FileExistsError(f'Choose a new version: {version}')
texture_dir.mkdir(parents=True, exist_ok=False)
scene = bpy.context.scene
scene.camera.location = (0, -10, .84)
scene.camera.rotation_euler = (1.57079632679, 0, 0)
scene.camera.data.ortho_scale = 1.76
scene.render.resolution_x, scene.render.resolution_y = 960, 1760
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.overlay.show_overlays = True
            space.overlay.show_extras = True
            space.region_3d.view_location = (0, 0, .84)
            space.region_3d.view_distance = 2.5
            space.region_3d.view_rotation = (.70710678, .70710678, 0, 0)
            space.region_3d.view_perspective = 'ORTHO'
            space.shading.type = 'SOLID'
            space.shading.color_type = 'TEXTURE'
meshes = [o for o in scene.objects if o.type == 'MESH']
groups = {'Hair': ('Hair', 'Bangs'), 'Clothes': ('Torso', 'Collar', 'Jabot', 'Placket', 'Sleeves', 'Cuffs', 'Skirt'), 'Body': ('Head', 'Ears', 'Hands', 'Legs', 'Horns', 'Iris')}
root = bpy.data.collections.new('Midolan')
scene.collection.children.link(root)
for name, prefixes in groups.items():
    col = bpy.data.collections.new(name)
    root.children.link(col)
    for ob in meshes:
        if ob.name.startswith(prefixes):
            for old in list(ob.users_collection):
                old.objects.unlink(ob)
            col.objects.link(ob)

for im in bpy.data.images:
    if im.name.startswith('Midolan_'):
        target = texture_dir / f'{im.name}.png'
        shutil.copyfile(bpy.path.abspath(im.filepath_raw), target)
        im.filepath = str(target)
        im.reload()
        im.pack()

renders = Path(bpy.data.filepath).parent / 'renders'
shutil.copyfile(renders / 'paint_iso.jpg', out / f'midolan_{version}_preview.jpg')
shutil.copyfile(renders / 'head.jpg', out / f'midolan_{version}_head.jpg')
if (renders / 'face.png').is_file():
    shutil.copyfile(renders / 'face.png', out / f'midolan_{version}_face.png')
if (renders / 'study.png').is_file():
    shutil.copyfile(renders / 'study.png', out / f'midolan_{version}_study.png')
bpy.ops.object.select_all(action='DESELECT')
bpy.context.view_layer.objects.active = bpy.data.objects['Head']
blend = out / f'midolan_{version}.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
bpy.ops.file.make_paths_relative()
bpy.ops.wm.save_mainfile(compress=True)

toon, pbr = bpy.data.materials['Midolan_Toon'], bpy.data.materials['Midolan_PBR']
for ob in meshes:
    ob.modifiers.clear()
    ob.data.materials.clear()
    ob.data.materials.append(pbr)
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(out / f'midolan_{version}.glb'), use_selection=True, export_format='GLB', export_yup=True)
