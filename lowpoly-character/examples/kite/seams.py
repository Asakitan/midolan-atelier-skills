"""Inspect Kite's assembled clothing at neutral frame 1; never save the scene.

blender --factory-startup -b Kite.blend --python-exit-code 1 -P seams.py -- --out NEW.json
All windows below describe this costume in its own drawing units, not anatomical
or engine tolerances. Run contacts.py separately for the head and animated poses.
"""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from charbuild.collide import Surface


JACKET, SKIRT = 'Flight jacket', 'FlightSkirt'
BODICE, COLLAR, KNOT = 'Shirt front', 'Collar stand', 'Silk knot'
PLACKET = 'Stroke.Placket'  # coloured cloth, NOT an offset of a mesh named Placket
SIDES = ('L', 'R')
CORE = [JACKET, SKIRT]+[name+'.'+s for s in SIDES for name in ('Flight sleeve', 'Glove', 'Leg')]


def permissions():
    """Pairs and bounded [x, v down, z front] windows for intentional insertion."""
    rules = {}

    def allow(a, b, v, x=(-48., 48.), z=(-22., 58.)):
        rules[frozenset((a, b))] = np.array([x, v, z], float).T

    # Upper layers share fabric only inside their actual mounting regions.
    allow(JACKET, SKIRT, (275, 286), (-39, 39), (-11, 53))
    allow(JACKET, 'Neck', (185, 219), (-14, 14), (-13, 27))
    allow('Neck', COLLAR, (172, 205), (-14, 14), (-14, 26))
    allow(JACKET, COLLAR, (187, 209), (-18, 18), (-14, 30))
    allow(JACKET, BODICE, (190, 255), (-15, 15), (20, 59))
    allow(JACKET, 'Brevet shield', (220, 241), (22, 41), (20, 53))
    allow(JACKET, PLACKET, (237, 284), (-1, 1), (40, 59))
    allow(SKIRT, PLACKET, (275, 284), (-1, 1), (40, 54))
    allow(BODICE, PLACKET, (237, 255), (-1, 1), (40, 59))
    for support in (JACKET, COLLAR, BODICE, 'Kite clasp'):
        allow(support, KNOT, (181, 209), (-7, 7), (15, 40))
    for silk in ('Silk tail', 'Silk return'):
        allow(KNOT, silk, (195, 210), (-6, 6), (20, 44))  # root only
    for s in SIDES:
        sleeve, strap = 'Flight sleeve.'+s, 'Shoulder strap.'+s
        point, lapel, pin = 'Collar point.'+s, 'Lapel.'+s, 'Brevet.'+s
        side = (26, 54) if s == 'L' else (-54, -26)
        allow(JACKET, sleeve, (198, 274), side, (-19, 33))
        allow(JACKET, strap, (188, 217), side, (-7, 27))
        allow(sleeve, strap, (198, 217), side, (-7, 27))
        allow(COLLAR, point, (171, 196), (-17, 17), (7, 30))
        allow(KNOT, point, (183, 209), (-7, 7), (15, 40))
        for support in (JACKET, BODICE, PLACKET):
            allow(support, lapel, (191, 264), (-27, 27), (20, 59))
        for support in (JACKET, 'Brevet shield'):
            allow(support, pin, (219, 242), (20, 43), (20, 52))
        for i in (0, 1):
            allow(JACKET, f'Coat stud.{i}.{s}', (233, 266), (-18, 18), (42, 58))
            allow(SKIRT, f'WaistStud.{i+1}.{s}', (282, 310), (-24, 24), (40, 52))
    return rules


def crossing_bounds(a, b):
    """Locate BVH candidates by testing six directed edges per triangle pair."""
    def dot(p, q):
        return (p*q).sum(-1)

    def cut(p, q):
        normal = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
        edge = np.roll(p, -1, axis=1)-p
        divisor = dot(edge, normal[:, None])
        usable = abs(divisor) > 1.e-13
        t = np.divide(dot(q[:, :1]-p, normal[:, None]), divisor,
                      where=usable, out=np.zeros_like(divisor))
        point = p+t[..., None]*edge
        area = np.cross((np.roll(q, -1, axis=1)-q)[:, None],
                        point[:, :, None]-q[:, None])
        inside = dot(area, normal[:, None, None]).min(2) >= -1.e-7*dot(normal, normal)[:, None]
        return point, usable & (t >= -1.e-7) & (t <= 1.+1.e-7) & inside

    p, m = cut(a, b)
    q, n = cut(b, a)
    pt, ok = np.concatenate((p, q), axis=1), np.concatenate((m, n), axis=1)
    lo = np.where(ok[..., None], pt, np.inf).min(1)
    hi = np.where(ok[..., None], pt, -np.inf).max(1)
    # Do not replace a short unresolved/coplanar overlap by a guessed point.
    unknown = ~ok.any(1)
    lo[unknown] = np.maximum(a[unknown].min(1), b[unknown].min(1))
    hi[unknown] = np.minimum(a[unknown].max(1), b[unknown].max(1))
    return lo, hi, int(unknown.sum())


def examine(scene,frame=1):
    if not bpy.app.background or not bpy.data.filepath:
        raise ValueError('Open the assembled Kite.blend in background mode')
    rig = scene.objects['Kite']
    # Earlier calibrated rigs predate this property; their design() used D=70.5.
    unit = float(rig['metres_per_unit'])*float(rig.get('unit_per_grid', 70.5/44.93))
    if not np.isfinite(unit) or unit <= 0.:
        raise ValueError('Invalid working scale')
    scene.frame_set(frame)
    context = bpy.context.evaluated_depsgraph_get()
    objects = {o.name: o for o in scene.objects if o.type == 'MESH' and
               o.vertex_groups.get('Base') is not None}
    mesh = {name: Surface(obj, context) for name, obj in objects.items()
            if name == PLACKET or not name.startswith('Stroke.')}
    missing = set(CORE)-set(mesh)
    if missing:
        raise ValueError('Missing full-figure cages: '+str(sorted(missing)))

    def grid(p):
        return np.asarray(p)[..., [0, 2, 1]]*[1., -1., -1.]/unit+[0., 135., 0.]

    coords = {k: grid(m.p) for k, m in mesh.items()}
    # Material cap IDs, not the uppermost WORLD points of a bent sleeve.
    # These inserted cages have stable topology and no object-space transform.
    bind = {k:grid(np.array([v.co[:] for v in objects[k].data.vertices]))
            for k in mesh if k.startswith(('Leg.','Glove.'))}
    errors, warnings, joins, clear, ink = [], [], [], [], []
    rules = permissions()
    links = {k: set() for k in mesh}
    report = dict(schema='kite.seams/1', frame=frame, metres_per_grid=unit,
                  axes='drawing units: x right, v down from eye=135, z forward',
                  scale_source='rig' if 'unit_per_grid' in rig else 'calibrated Kite D=70.5 over 44.93',
                  triangle_counts={k: len(v.f) for k, v in mesh.items()},
                  contacts=joins, free_core_pairs=clear, ink_candidates=ink,
                  errors=errors, warnings=warnings)
    for a, b in combinations_with_replacement(mesh, 2):
        key = frozenset((a, b))
        x, y = mesh[a], mesh[b]
        hits = x.hits(y)
        label = a+' / '+b
        if not len(hits):
            if a != b and a in CORE and b in CORE:
                clear.append([a, b])
            continue
        lo, hi, unknown = crossing_bounds(coords[a][x.f[hits[:, 0]]], coords[b][y.f[hits[:, 1]]])
        rule = rules.get(key)
        invalid = np.ones(len(hits), dtype=bool)
        if rule is not None:
            invalid = ((lo < rule[0]-.001) | (hi > rule[1]+.001)).any(1)
        if (~invalid).any():
            links[a].add(b)
            links[b].add(a)
        status = 'sewn'
        if invalid.any():
            status = 'self' if a == b else ('outside seam' if rule is not None else 'unexpected')
            errors.append(f'{status}: {label} ({int(invalid.sum())} triangle pairs)')
        focus = invalid if invalid.any() else ~invalid
        joins.append(dict(pair=[a, b], status=status, count=len(hits),
                          violations=int(invalid.sum()), permitted_box=rule, box_only=unknown,
                          focus_box=[lo[focus].min(0), hi[focus].max(0)],
                          example_triangle_ids=hits[focus][:6]))
        if unknown:
            warnings.append(f'{label}: {unknown} candidate boxes without a resolved segment')
        if JACKET in key and any(k.startswith('Flight sleeve.') for k in key):
            if not ((hi[:, 1] <= 230.) & ~invalid).any():
                errors.append('No shoulder-cap contact: '+label)

    # Only permitted contacts carry an attachment. A stray crossing of a loose
    # end must never connect an otherwise floating part to the jacket.
    connected = {JACKET}
    for _ in mesh:
        reached = connected.union(*(links[n] for n in connected))
        if reached == connected:
            break
        connected = reached
    inserts = {'Glove.'+s for s in SIDES} | {'Leg.'+s for s in SIDES}
    report['detached'] = sorted(set(mesh)-connected-inserts)
    if report['detached']:
        errors.append('No approved attachment path: '+', '.join(report['detached']))
    for piece in (SKIRT, 'Flight sleeve.L', 'Flight sleeve.R'):
        if piece not in links[JACKET]:
            errors.append('Missing direct seam to jacket: '+piece)

    def radius(name, v, z, direction, outside):
        # Cast from outside for the outer envelope, from inside for a cavity.
        d = Vector((float(direction[0]), -float(direction[1]), 0.))
        o = Vector((0., -z, 135.-v))
        origin = (o+150.*d if outside else o)*unit
        hit = mesh[name].tree.ray_cast(origin, -d if outside else d, 150.*unit)
        return None if hit[0] is None else (150.-hit[3]/unit if outside else hit[3]/unit)

    samples = {}
    report['overlays'] = samples
    # Two horizontal cuts below each folded edge. Contact alone would not
    # detect a jacket jutting out through the belt, or skin through the stand.
    for inner, outer, levels, z in ((JACKET, SKIRT, (280.5, 282.5), 22.),
                                    ('Neck', COLLAR, (188., 192.), 10.)):
        if inner not in mesh or outer not in mesh:
            continue
        for v in levels:
            delta = []
            for deg in range(0, 360, 5):
                t = np.deg2rad(deg)
                d = (np.sin(t), np.cos(t))
                a, b = [radius(k, v, z, d, True) for k in (inner, outer)]
                if a is not None and b is not None:
                    delta.append((a-b, deg, [a*d[0], v, z+a*d[1]]))
            label = f'{inner} under {outer} at {v}'
            worst = max(delta) if delta else None
            samples[label] = dict(valid=len(delta), total=72, max_inner_minus_outer=worst)
            if len(delta) != 72:
                errors.append('Incomplete radial coverage: '+label)
            if worst and worst[0] > .1:
                errors.append(f'Protrusion: {label} by {worst[0]:.3f} grid units')

    # Vertex-to-triangle samples bound the minimum from above. Edge pairs
    # can be closer; never use these distances instead of the collision test.
    def nearest(a, b):
        def witness(i, j):
            source, target = mesh[i], mesh[j]
            best = None
            for index, point in enumerate(source.p):
                q, _, face, dist = target.tree.find_nearest(Vector(point))
                if best is None or dist < best[0]:
                    best = dist, i, index, j, face, [grid(point), grid(q)]
            return best
        distance, i, index, j, face, points = min(witness(a, b), witness(b, a))
        return dict(distance=distance/unit, vertex=[i, index], triangle=[j, face], points=points)

    margin = [nearest('Leg.L', 'Leg.R')]
    for s in SIDES:
        margin.extend(nearest(name+'.'+s, SKIRT) for name in ('Flight sleeve', 'Glove', 'Leg'))
    report['nearest_vertex_surface_samples'] = margin
    fits = {}
    report['inserts'] = fits
    for side in SIDES:
        arm, hand, leg = 'Flight sleeve.'+side, 'Glove.'+side, 'Leg.'+side
        # Hidden glove cap seats against the inner stay. A lateral near miss
        # at the free edge does not count as seating the wrist.
        top = bind[hand][:,1].min()
        cap = np.flatnonzero(bind[hand][:,1] <= top+.01)
        gap = [mesh[arm].tree.find_nearest(Vector(mesh[hand].p[j]))[3]/unit for j in cap]
        fits[hand] = dict(bind_cap_v=top,cap_v=coords[hand][cap,1].mean(),
                          samples=len(cap), cap_to_sleeve=[min(gap), max(gap)])
        if not 430. <= top <= 436. or max(gap) > 1.:
            errors.append('Unseated wrist cap: '+hand)
        # A hidden thigh end is not sewn to the skirt. Check its containment
        # and both ground patches, without claiming a pelvis connection.
        p = coords[leg]
        v = p[:, 1].min()
        distances = []
        for x, h, z in p[p[:, 1] <= v+.01]:
            r = np.hypot(x, z)
            wall = radius(SKIRT, h, 0., (x/r, z/r), False) if r else None
            if wall is not None:
                distances.append(wall-r)
        count = int(np.sum(p[:, 1] <= v+.01))
        if not 395. < v < 445. or len(distances) != count or min(distances) <= 0.:
            errors.append('Thigh cap not fully under skirt: '+leg)
        contact = {key: 861.-float(np.max(p[m, 1])) if m.any() else None
                   for key, m in [('heel', bind[leg][:, 2] < -10.), ('ball', bind[leg][:, 2] > 18.)]}
        fits[leg] = dict(cap_v=v, samples=count, valid=len(distances),
                         min_inner_radial_gap=min(distances, default=None),
                         floor_minus_deepest_v=contact)
        if any(val is None or abs(val) > .1 for val in contact.values()) or p[:, 1].max() > 861.1:
            errors.append('Foot contact outside 0.1 grid unit: '+leg)

    # Reverse shells are a rendering device, not cloth. Log close calls apart
    # from physical failures; a shell hit is not evidence of a visible leak.
    shells = {k: Surface(objects['Stroke.'+k], context) for k in CORE if 'Stroke.'+k in objects}
    for a, b in clear:
        if a in shells and b in shells:
            hits = shells[a].hits(shells[b])
            if len(hits):
                ia, ib = hits[0]
                p = grid(shells[a].p[shells[a].f[ia]])
                q = grid(shells[b].p[shells[b].f[ib]])
                ink.append(dict(pair=[a, b], count=len(hits), example_triangle_ids=[ia, ib],
                                example_box=[np.maximum(p.min(0), q.min(0)), np.minimum(p.max(0), q.max(0))]))
    report.update(cages=len(mesh), pair_tests=len(mesh)*(len(mesh)+1)//2,
                  self_tests=len(mesh), shell_cages=sorted(shells),
                  shell_tests=sum(a in shells and b in shells for a, b in clear),
                  criteria='Seam boxes in grid units; 0.001 numerical allowance. Shoulder contact by v230. '
                           'Bind wrist cap v430-436 within 1 unit. Thigh cap v395-445 inside skirt. '
                           'Heel, ball and cover tolerances 0.1 unit. Overlay triples: excess, degrees from +Z, point.',
                  limits='Single-frame evaluated triangles; adjacent self pairs excluded. BVH is not a general '
                         'containment or coplanarity proof. Cavity, cover and sole checks are sampled. '
                         'Only free core shell pairs inspected; no visibility or motion claim.',
                  ok=not errors)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.out.exists():
        cli.error('Choose a fresh report path')
    result = examine(bpy.context.scene)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(result, stream, default=lambda value: value.tolist(), allow_nan=False, indent=2)
        stream.write('\n')
    print(result['cages'], 'cages;', result['pair_tests'], 'pair tests;', len(result['errors']), 'findings')
    if not result['ok']:
        raise ValueError(result['errors'])
