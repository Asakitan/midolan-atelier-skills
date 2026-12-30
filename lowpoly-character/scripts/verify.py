"""Reopen check: blender -b MODEL.blend --python-exit-code 1 -P verify.py -- [MAX_TRIS]

Counts the editable meshes (modifiers excluded) and fails on n-gons, missing UVs, UVs outside the tile,
zero-area faces, missing images or locked selection.
"""
import sys

import bpy

arguments = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
limit = int(arguments[0]) if arguments else None
problems, total, quads = [], 0, 0
for ob in bpy.context.scene.objects:
    if ob.hide_select:
        problems.append(f'{ob.name}: selection locked')
    if ob.type != 'MESH':
        continue
    me = ob.data
    me.calc_loop_triangles()
    total += len(me.loop_triangles)
    quads += sum(len(p.vertices) == 4 for p in me.polygons)
    if any(len(p.vertices) > 4 for p in me.polygons):
        problems.append(f'{ob.name}: n-gons')
    flat = sum(t.area < 1e-10 for t in me.loop_triangles)
    if flat:
        problems.append(f'{ob.name}: {flat} zero-area triangles')
    if len(me.uv_layers) != 1:
        problems.append(f'{ob.name}: {len(me.uv_layers)} UV layers')
    elif any(not (-1e-4 <= c <= 1.0001) for d in me.uv_layers[0].data for c in d.uv):
        problems.append(f'{ob.name}: UVs outside 0-1')
for im in bpy.data.images:
    if im.source == 'FILE' and not im.has_data and not im.packed_file:
        problems.append(f'{im.name}: missing image')
budget = f'limit {limit}' if limit is not None else 'soft target ~10k'
print(f'VERIFY {total} tris ({budget}), {quads} quads, {len(bpy.data.materials)} materials, images '
      + ', '.join(f'{i.name} {i.size[0]}x{i.size[1]}' for i in bpy.data.images if i.source == 'FILE'))
if not total:
    problems.append('empty model')
if limit is None and total > 14000:
    print('VERIFY NOTE: review local detail costs above 14k; avoid global subdivision')
if limit is not None and total > limit:
    problems.append(f'{total} tris over the limit')
for p in problems:
    print('VERIFY FAIL', p)
if problems:
    raise SystemExit(1)
print('VERIFY OK')
