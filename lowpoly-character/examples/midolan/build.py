"""blender -b --factory-startup -P build.py -- [body|all|paint]"""
import sys
from pathlib import Path

import bpy

source = Path(__file__).parent
arguments = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = Path(arguments[1]).resolve() if len(arguments) > 1 else source
sys.path[:0] = [str(source), str(source.resolve().parents[1] / 'scripts')]
sys.dont_write_bytecode = True

import body
import lowpoly
import portrait

stage = arguments[0] if arguments else 'all'
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)

parts = [portrait.head if part == body.head else part for part in body.PARTS]
angles = dict(body.ANGLES)
if stage == 'clay':
    parts = [portrait.head, body.ears]
elif stage != 'body':
    import hair
    parts += hair.PARTS
    angles |= hair.ANGLES
if stage != 'clay':
    parts += [lambda: portrait.iris(-1), lambda: portrait.iris(1)]
objects = []
for part in parts:
    shape = part()
    objects.append(shape.build(body.COLORS, angles.get(shape.name, 40)))
lowpoly.report(objects)
out = HERE / 'renders'
out.mkdir(parents=True, exist_ok=True)
views = ['front', 'left', 'back', ('iso', 35), ('isoback', 215)]
if stage == 'clay':
    lowpoly.shots(out, ['front', ('iso', 40), 'left'], u=(-120, 120), z=(610, 810), px=3, tag='clay_')
    raise SystemExit(0)
if stage == 'paint':
    import look
    import paint
    portrait.pigment(paint)
    maps = paint.run(objects, HERE / 'textures')
    portrait.pivots(objects)
    look.dress(objects, maps)
    look.outline([obj for obj in objects if obj.name not in portrait.EYES], width=.78)
    lowpoly.shots(out, views, tag='paint_', engine='BLENDER_EEVEE')
    lowpoly.shots(out, ['front', ('iso', 40), 'left', ('isoback', 215)], u=(-205, 205), z=(580, 860), px=3, tag='head_', engine='BLENDER_EEVEE')
else:
    lowpoly.shots(out, views, tag=f'{stage}_')
bpy.ops.wm.save_as_mainfile(filepath=str(HERE / f'midolan_{stage}.blend'), compress=True)
