"""Render registered diagnostic passes without saving the open Kite study.

blender --factory-startup -b Kite.blend --python-exit-code 1 -P stages.py -- views.json --out NEWDIR [--only front near left wink]
"""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio import setup_camera


def ink_material(source):
    """Key the original UV pigments to paper, retaining their actual seat and culling."""
    name = source.name
    mat = source.copy()
    tree = mat.node_tree
    image = next((node for node in tree.nodes if node.type == 'TEX_IMAGE'), None)
    if image is None:
        # Pale cloth planes keep seams visible without the black jacket fill.
        tone = {'ink_skin': .022, 'ink_hair': .009, 'ink_cloth': .005,
                'line': .01, 'linen': .70, 'collar': .76, 'shade': .35,
                'gold_dark': .17, 'accent': .47, 'Tint': .03}.get(name, .98)
        swatch = next(node for node in tree.nodes if node.type == 'RGB')
        swatch.outputs[0].default_value = (tone, tone, tone, 1.)
        return mat

    # Linear light, not an edge filter on a rendered frame. The thresholds
    # recover Kite's dark pen accents while dropping skin and lock shadows.
    if name.startswith('Ink.'):
        stops = [(0., .012), (.39, .98)]
    elif name.startswith('Pigment.'):
        stops = [(.003, .005), (.015, .075), (.09, .42), (.42, .85), (.8, .99)]
    elif name == 'Brows and blush':
        stops = [(.018, .015), (.58, .98)]
    else:
        stops = [(0., .005), (.86, .98)]
    gray = tree.nodes.new('ShaderNodeRGBToBW')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    elements = ramp.color_ramp.elements
    for i, (x, y) in enumerate(stops):
        e = elements[0] if i == 0 else elements[-1] if i == len(stops)-1 else elements.new(x)
        e.position, e.color = x, (y, y, y, 1.)
    output = next(node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL')
    tree.links.new(image.outputs['Color'], gray.inputs[0])
    tree.links.new(gray.outputs[0], ramp.inputs[0])
    tree.links.new(ramp.outputs['Color'], output.inputs['Surface'])
    return mat


def ink(meshes):
    copies = {}
    for ob in meshes:
        for slot in ob.material_slots:
            source = slot.material
            # The narrow sewn strokes are not reverse-wound shells.
            if ob.name.startswith('Stroke.') and not source.use_backface_culling:
                source = bpy.data.materials['line']
            if source not in copies:
                copies[source] = ink_material(source)
            slot.material = copies[source]


def matte(name, value):
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value = (value, value, value, 1.)
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(diffuse.outputs[0], output.inputs['Surface'])
    return mat


def clay(scene, meshes):
    # Keep the two independently animated globes inside the actual socket.
    # 'Flight jacket' is the shoulder volume, before the sewn-on panels.
    skin = matte('Plaster', .79)
    globe = matte('Porcelain', .98)
    shoulder = matte('Shoulder mass', .63)
    keep = {'Face': skin, 'Ear.L': skin, 'Ear.R': skin, 'Neck': skin,
            'Globe.L': globe, 'Globe.R': globe, 'Flight jacket': shoulder}
    if any(ob.name=='FlightSkirt' for ob in meshes):
        keep['FlightSkirt']=shoulder
        for tag in ('L','R'):
            keep['Flight sleeve.'+tag]=shoulder
            keep['Leg.'+tag]=skin
            keep['Glove.'+tag]=skin
    if not keep.keys() <= {ob.name for ob in meshes}:
        raise ValueError('Kite study is missing a clay surface')
    for ob in meshes:
        ob.hide_render = ob.name not in keep
        if not ob.hide_render:
            for slot in ob.material_slots:
                slot.material = keep[ob.name]
    # Neutral fill and sampled contact shadows expose the jaw and socket
    # return rather than losing both to the key's black terminator.
    background = next(n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND')
    background.inputs['Color'].default_value = (.18, .18, .18, 1.)
    scene.eevee.shadow_ray_count = 4
    scene.eevee.taa_render_samples = 48
    for name, power, direction, shadow in (
            ('Key', 1.70, (-.62, .78, .79), True),
            ('Fill', .80, (.78, -.28, .78), False)):
        light = bpy.data.lights.new(name, 'SUN')
        light.energy, light.angle, light.use_shadow = power, math.radians(18), shadow
        ob = bpy.data.objects.new(name, light)
        scene.collection.objects.link(ob)
        ob.parent = scene.camera
        ob.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler()


def read_views(path, only, last):
    views = json.loads(path.read_text(encoding='utf-8-sig'))
    if only:
        views = [v for v in views if v['name'] in only]
        if set(only) - {v['name'] for v in views}:
            raise ValueError('Unknown shot in --only')
    if not views:
        raise ValueError('No windows to render')
    seen = set()
    for v in views:
        name = v['name']
        if (not name or name.casefold() in seen or any(c in name for c in '/\\:#')):
            raise ValueError('Invalid or repeated shot name: ' + name)
        seen.add(name.casefold())
        if (v.get('clip', 0) != 0 or not 0. <= v['t']*24 <= last+1.e-6 or
                len(v['anchor']) != 3 or v['span'] <= 0. or
                not all(map(math.isfinite, [*v['anchor'], v['span'], v['yaw'], v['pitch'], v['roll']])) or
                len(v['size']) != 2 or not all(isinstance(n, int) and n > 0 for n in v['size'])):
            raise ValueError('Invalid Kite camera or time: ' + name)
    return views


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('views', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--only', nargs='+', metavar='NAME')
    cli.add_argument('--material-only', action='store_true',
                     help='Write the native colour gates and exact schedule for proof.py --native')
    args = cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene = bpy.context.scene
    rig = scene.objects.get('Kite')
    if (not bpy.app.background or not bpy.data.filepath or not rig or
            rig.get('source_profile') != 'Kite' or scene.render.fps / scene.render.fps_base != 24):
        cli.error('Open a generated 24 fps Kite.blend in background Blender')
    views = read_views(args.views, args.only, scene.frame_end)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # JSON already contains metres; never multiply by metres_per_unit twice.
    view = setup_camera(scene, 1.)
    meshes = [ob for ob in scene.objects if ob.type == 'MESH']
    # Finish every original-material render before diagnostic substitutions.
    modes = ('beauty',) if args.material_only else ('beauty', 'ink', 'clay')
    for stage in modes:
        if stage == 'ink':
            ink(meshes)
        elif stage == 'clay':
            clay(scene, meshes)
        for v in views:
            f = v['t']*24
            scene.frame_set(math.floor(f), subframe=f % 1.)
            if v.get('eyes_neutral'):
                # Match reproject.expression_parts. Keep lid morphs and
                # the head transform at this time, suppress only eye aim.
                for tag in ('Eye.L', 'Eye.R'):
                    rig.pose.bones[tag].rotation_quaternion = (1., 0., 0., 0.)
                bpy.context.view_layer.update()
            view(v)
            if [scene.render.resolution_x, scene.render.resolution_y] != v['size']:
                raise ValueError('Blender clamped the requested gate: ' + v['name'])
            suffix = '' if args.material_only else '-' + stage
            scene.render.filepath = str(out / (v['name'] + suffix + '.png'))
            bpy.ops.render.render(write_still=True)
    if args.material_only:
        (out/'views.json').write_text(json.dumps(views, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
