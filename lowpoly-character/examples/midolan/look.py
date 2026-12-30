"""Atlas materials: a four-map PBR material for export and a two-step cel material for display."""
import math

import bpy

from lowpoly import SCALE


def textures(nt, maps, names):
    coord = nt.nodes.new('ShaderNodeTexCoord')
    mapping = nt.nodes.new('ShaderNodeMapping')
    coord.location, mapping.location = (-1100, 0), (-900, 0)
    nt.links.new(coord.outputs['UV'], mapping.inputs['Vector'])
    out = {}
    for i, name in enumerate(names):
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.image, tex.label, tex.name = maps[name], name, name
        tex.location = (-660, 420 - 300 * i)
        nt.links.new(mapping.outputs['Vector'], tex.inputs['Vector'])
        out[name] = tex.outputs['Color']
    return out


def pbr(maps):
    mat = bpy.data.materials.new('Midolan_PBR')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']
    t = textures(nt, maps, ('BaseColor', 'Metallic', 'Roughness', 'Normal'))
    bump = nt.nodes.new('ShaderNodeNormalMap')
    bump.location = (-320, -480)
    nt.links.new(t['BaseColor'], bsdf.inputs['Base Color'])
    nt.links.new(t['Metallic'], bsdf.inputs['Metallic'])
    nt.links.new(t['Roughness'], bsdf.inputs['Roughness'])
    nt.links.new(t['Normal'], bump.inputs['Color'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def toon(maps):
    mat = bpy.data.materials.new('Midolan_Toon')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    t = textures(nt, maps, ('BaseColor',))
    diffuse, split, ramp, mix, glow, output = (nt.nodes.new(k) for k in (
        'ShaderNodeBsdfDiffuse', 'ShaderNodeShaderToRGB', 'ShaderNodeValToRGB', 'ShaderNodeMix', 'ShaderNodeEmission', 'ShaderNodeOutputMaterial'))
    for node, x, y in ((diffuse, -660, -20), (split, -460, -20), (ramp, -260, -20), (mix, 60, 200), (glow, 260, 200), (output, 460, 200)):
        node.location = (x, y)
    ramp.color_ramp.interpolation = 'CONSTANT'
    ramp.color_ramp.elements[0].color = (0.80, 0.73, 0.89, 1)
    ramp.color_ramp.elements[1].position = 0.12
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1
    a, b = [s for s in mix.inputs if s.type == 'RGBA']
    nt.links.new(diffuse.outputs[0], split.inputs[0])
    nt.links.new(split.outputs['Color'], ramp.inputs[0])
    nt.links.new(t['BaseColor'], a)
    nt.links.new(ramp.outputs['Color'], b)
    nt.links.new([s for s in mix.outputs if s.type == 'RGBA'][0], glow.inputs['Color'])
    nt.links.new(glow.outputs[0], output.inputs[0])
    return mat


def dress(objects, maps):
    pbr(maps).use_fake_user = True
    mat = toon(maps)
    portrait = mat.copy()
    portrait.name = 'Midolan_Face'
    shadow = next(node for node in portrait.node_tree.nodes if node.type == 'VALTORGB')
    shadow.color_ramp.elements[0].color = (0.99, 0.96, 0.98, 1)
    for ob in objects:
        ob.data.materials.clear()
        ob.data.materials.append(portrait if ob.name in ('Head', 'Ears') else mat)
        ob.data.polygons.foreach_set('material_index', [0] * len(ob.data.polygons))
        ob.data.uv_layers.remove(ob.data.uv_layers['Param'])
    sun = bpy.data.objects.new('Key', bpy.data.lights.new('Key', 'SUN'))
    sun.data.energy = 3.2
    sun.data.use_shadow = False
    sun.rotation_euler = (math.radians(38), 0, math.radians(-24))
    bpy.context.scene.collection.objects.link(sun)
    back = bpy.data.objects.new('Back', bpy.data.lights.new('Back', 'SUN'))
    back.data.energy = 2.4
    back.data.use_shadow = False
    back.rotation_euler = (math.radians(38), 0, math.radians(156))
    bpy.context.scene.collection.objects.link(back)
    world = bpy.data.worlds.new('World')
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (0.04, 0.04, 0.05, 1)


def outline(objects, width=1.1):
    """Inverted hull, a display extra: it doubles what the renderer draws, so it is not part of the model budget."""
    ink = bpy.data.materials.new('Midolan_Ink')
    ink.use_nodes = True
    ink.use_backface_culling = True
    nt = ink.node_tree
    nt.nodes.clear()
    glow, output = nt.nodes.new('ShaderNodeEmission'), nt.nodes.new('ShaderNodeOutputMaterial')
    output.location = (220, 0)
    glow.inputs['Color'].default_value = (0.035, 0.022, 0.05, 1)
    nt.links.new(glow.outputs[0], output.inputs[0])
    for ob in objects:
        ob.data.materials.append(ink)
        m = ob.modifiers.new('Outline', 'SOLIDIFY')
        m.thickness, m.offset, m.use_flip_normals, m.use_rim = width * SCALE, 1, True, False
        m.material_offset = 1
        m.show_viewport = False
