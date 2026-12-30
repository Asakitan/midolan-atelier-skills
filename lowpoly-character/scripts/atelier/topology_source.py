"""blender -b FILE.blend -P topology_source.py -- --out cage.json"""
import argparse
import json
import sys
from pathlib import Path

import bpy


def cage(obj):
    """Read the original +X control cage, not the evaluated outline or armature."""
    mesh = obj.data
    world = obj.matrix_world
    points = [world @ v.co for v in mesh.vertices]
    ids = [i for i, p in enumerate(points) if p.x > 0]
    index = {i: j for j, i in enumerate(ids)}

    def remap(elements):
        return [[index[i] for i in e.vertices] for e in elements
                if all(i in index for i in e.vertices)]

    return dict(vertices=[[c / .002 for c in points[i]] for i in ids],
                faces=remap(mesh.polygons),
                seams=remap(e for e in mesh.edges if e.use_seam))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args(sys.argv[sys.argv.index('--') + 1:]).out
    if out.resolve().suffix.lower() != '.json':
        parser.error('Expected a .json output file')
    data = {name: cage(bpy.data.objects[name]) for name in ('Hands', 'Legs')}
    data['source'] = Path(bpy.data.filepath).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False), encoding='utf8')
