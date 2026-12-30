"""Blender entry. Stage clay first, then head or paint. All paths are explicit."""
from pathlib import Path
import argparse
import sys

import bpy

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SKILLS=HERE.parents[2]
KIT=SKILLS/'lowpoly-character'
sys.path[:0]=[str(HERE),str(SKILLS/'anime-character-drawing/scripts/atelier'),
              str(KIT/'scripts'),str(KIT/'examples/midolan')]

import body
import cascade
import familiar
import fringe
import lens
import lowpoly
import orbits
import silk
import stature


def parts(stage):
    yield orbits.head()
    yield orbits.neck()
    yield familiar.ears()
    if stage=='clay':
        yield orbits.globe(-1)
        yield orbits.globe(1)
        return
    yield orbits.lashes()
    yield orbits.globe(-1)
    yield orbits.globe(1)
    yield familiar.horns()
    yield cascade.shell()
    yield cascade.back()
    yield fringe.bangs()
    yield fringe.fringe()
    yield silk.threads()
    if stage=='paint':
        import extremities
        import tailor
        yield from tailor.parts()
        yield extremities.hands()
        yield extremities.legs()


def objects(stage):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    angles = body.ANGLES | {'Head':68,'Neck':65,'Ears':64,'Horns':65,'Lashes':52,
             'HairFront':66,'HairBack':64,'HairShell':65,'Bangs':68}
    result=[]
    for shape in parts(stage):
        used={i for face in shape.f for i in face}
        if used!=set(range(len(shape.v))) or len(shape.f)!=len(shape.m) or len(shape.uv)!=len(shape.f):
            raise ValueError(f'{shape.name}: invalid section or UV indices')
        result.append(shape.build(body.COLORS,angles.get(shape.name,54)))
    lowpoly.report(result)
    issues=[]
    for ob in result:
        me=ob.data
        bad=sum(t.area<1.e-10 for t in me.loop_triangles)
        if bad or any(len(face.vertices)>4 for face in me.polygons):
            issues.append((ob.name,bad))
    if issues:
        raise ValueError(f'Check topology before unwrapping: {issues}')
    return result


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['clay','head','paint'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',type=int,default=4096)
    parser.add_argument('--plan',type=Path,help='Standing calibration from figure.py; required for paint')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.stage=='paint' and not args.plan:
        parser.error('Draw the body first: paint requires --plan midolan_plan.json')
    plan=stature.read_plan(args.plan) if args.plan else None
    dest=args.out.resolve()
    obs=objects(args.stage)
    if args.stage=='clay':
        orbits.pivots(obs)
        stature.place(obs)
        lens.grey(obs,dest)
    else:
        from pigments import finish
        finish(obs,dest,args.size,args.stage,plan)


if __name__=='__main__':
    run()
