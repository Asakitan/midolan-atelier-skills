"""Run against the painted blend, without saving changes to it."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from lowpoly import shots, linear


def aim(eyes, target):
    for eye in eyes:
        axis = Vector(eye['neutral_axis'])
        direction = Vector(target) - eye.location
        if direction.length < 1e-8:
            raise ValueError('Target coincides with the eye centre')
        eye.rotation_mode = 'QUATERNION'
        eye.rotation_quaternion = axis.rotation_difference(direction.normalized())
        normal = eye.rotation_quaternion @ axis
        iris = eye.location + normal * eye['iris_distance']
        assert (iris - eye.location).normalized().dot(direction.normalized()) > .99999


def flat(name, value):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*[linear(channel / 255) for channel in bytes.fromhex(value)], 1)
    material.use_nodes = True
    tree = material.node_tree
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Color'].default_value = material.diffuse_color
    tree.links.new(emission.outputs[0], tree.nodes['Material Output'].inputs[0])
    return material


def study(folder):
    folder.mkdir(exist_ok=True, parents=True)
    objects = {obj.name: obj for obj in bpy.context.scene.objects if obj.type == 'MESH'}
    originals = {name: obj.data.materials[0] for name, obj in objects.items()}
    regions = {'HairShell': '8171ba', 'HairBack': '8171ba', 'HairFront': '56b193', 'Bangs': 'e67783'}
    palette = {value: flat(value, value) for value in set(regions.values())}
    grey = flat('Clay', 'b7b7bd')
    eyes = [objects[name] for name in ('IrisLeft', 'IrisRight')]
    for stage in ('clay', 'zones', 'behind', 'finish', 'target'):
        for name, obj in objects.items():
            obj.hide_render = (stage == 'clay' and name not in ('Head', 'Ears')) or (stage == 'behind' and name in ('Bangs', 'HairFront'))
            obj.data.materials[0] = grey if stage == 'clay' else palette[regions[name]] if stage == 'zones' and name in regions else originals[name]
        if stage == 'target':
            aim(eyes, (.48, -2.6, 1.53))
        shots(folder, [(stage, 28)], u=(-176, 176), z=(535, 875), px=3,
              engine='BLENDER_WORKBENCH' if stage == 'clay' else 'BLENDER_EEVEE', tag='study_')


if __name__ == '__main__':
    study(Path(sys.argv[-1]))
