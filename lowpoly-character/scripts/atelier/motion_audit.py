"""Evaluated surface contacts for the standing character. No pose edits or I/O.

Construct Audit() once in neutral with outline modifiers disabled. After each
scene.frame_set(), call audit.sample(). The neutral triangle identities, side
membership and seam pairing stay fixed. World positions are in mm, +X is L.
Counts are intersecting triangle pairs, not penetration depth or swept volume.
"""
from itertools import combinations

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from arm_measure import bind_seam


ARMS = ('Sleeves', 'Cuffs', 'Hands')
BACK = ('HairBack', 'HairShell')
BODY = ('Skirt', 'Legs', *BACK, 'Torso', 'Collar', 'HairFront', 'HairSilk', 'Placket', 'Jabot', 'Head', 'Neck')
SIDES = (('L', 1), ('R', -1))


class _Part:
    """Read current Blender triangulation, rebuilding a BVH only when needed."""
    def __init__(self, v, f, sign=0):
        self.verts = np.flatnonzero(v[:, 0]*sign > 0) if sign else slice(None)
        self.rows = np.flatnonzero(v[f[:, 0], 0]*sign > 0) if sign else slice(None)
        self.v = self.f = None
        self.update(v, f)
        if sign:
            e = np.stack((self.f, np.roll(self.f, 1, axis=1)), -1).reshape(-1, 2)
            edges, n = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
            self.border = edges[n == 1]

    def update(self, v, f):
        faces = f[self.rows]
        if not np.array_equal(self.f, faces):
            self.f, self.polygons = faces, faces.tolist()
        elif np.array_equal(self.v, v):
            return
        self.v, self._tree = v, None
        points = v[self.verts]
        self.lo, self.hi = points.min(0), points.max(0)

    def tree(self):
        if self._tree is None:
            self._tree = BVHTree.FromPolygons(self.v.tolist(), self.polygons, all_triangles=True)
        return self._tree


def _pierce(a, b):
    """Intersect all three edges of each A with the corresponding B face."""
    u, v = b[:, 1]-b[:, 0], b[:, 2]-b[:, 0]
    n = np.cross(u, v)
    signed = ((a-b[:, :1])*n[:, None]).sum(-1)
    denom = signed - np.roll(signed, -1, axis=1)
    t = np.divide(signed, denom, out=np.zeros_like(signed), where=denom != 0)
    p = a + t[..., None]*(np.roll(a, -1, axis=1)-a)
    q = p - b[:, :1]
    s = (q*np.cross(v, n)[:, None]).sum(-1)
    r = (q*np.cross(n, u)[:, None]).sum(-1)
    area = (n*n).sum(-1)[:, None]
    eps = 1e-8
    hit = ((denom != 0) & (t >= -eps) & (t <= 1+eps) & (area > 0) &
           (s >= -eps*area) & (r >= -eps*area) & (s+r <= (1+eps)*area))
    return p, hit


def _region(lo, hi, mask):
    # Each segment contributes its midpoint once, not a pair of face centres.
    ok = mask & np.isfinite(lo[:, 0])
    if not ok.any():
        return dict(center_mm=None, min_mm=None, max_mm=None, unresolved=int(mask.sum()))
    p, q = lo[ok], hi[ok]
    return dict(center_mm=((p+q).mean(0)*.5).tolist(), min_mm=p.min(0).tolist(),
                max_mm=q.max(0).tolist(), unresolved=int(mask.sum()-ok.sum()))


def _contacts(a, b, seam, baseline, record):
    empty = dict(count=0, new=0)
    if (a.hi < b.lo).any() or (a.lo > b.hi).any():
        return empty
    pairs = a.tree().overlap(b.tree())
    if not pairs:
        return empty
    i, j = np.asarray(pairs).T
    f, g = a.f[i], b.f[j]
    if a is b:
        # BVH self queries can return both orders; exclude only 1-ring neighbours.
        keep = (i < j) & ~(f[:, :, None] == g[:, None, :]).any(axis=(1, 2))
        f, g = f[keep], g[keep]
        if not len(f):
            return empty
    x, y = a.v[f].astype(float), b.v[g].astype(float)
    p, h = _pierce(x, y)
    q, k = _pierce(y, x)
    pts, hits = np.concatenate((p, q), 1), np.concatenate((h, k), 1)
    lo = np.where(hits[..., None], pts, np.inf).min(1)
    hi = np.where(hits[..., None], pts, -np.inf).max(1)
    if seam is not None:
        # Ignore contact *on* a shared stitch, never the whole neighbouring
        # band. Keep a fold crossing beyond that stitch and any unresolved hit.
        match = (seam[f, None] == g[:, None, :]) & (np.abs(x[:, :, None]-y[:, None]) <= .001).all(-1)
        shared = match.any(-1)[..., None]
        start = np.where(shared, x, np.inf).min(1)
        end = np.where(shared, x, -np.inf).max(1)
        keep = ~((lo >= start-.001) & (hi <= end+.001) & np.isfinite(lo)).all(1)
        f, g, lo, hi = f[keep], g[keep], lo[keep], hi[keep]
        if not len(f):
            return empty
    keys = list(map(tuple, np.column_stack((np.sort(f, axis=1), np.sort(g, axis=1)))))
    if record:
        baseline.update(keys)
        new = np.zeros(len(f), bool)
    else:
        new = np.array([key not in baseline for key in keys])
    result = dict(count=len(f), new=int(new.sum()), **_region(lo, hi, np.ones(len(f), bool)))
    if new.any():
        result.update({'new_'+k: v for k, v in _region(lo, hi, new).items()})
    return result


class Audit:
    def __init__(self):
        self.objects = {k: bpy.context.scene.objects[k] for k in (*ARMS, *BODY)}
        rig=bpy.context.scene.objects.get('ArmGuide')
        kinetic=rig is not None and rig.get('kinetic_version')==15
        if kinetic:
            self.objects['Bangs']=bpy.context.scene.objects['Bangs']
        self.parts = {}
        self._evaluate()
        self.stitches = {}
        self.alias = {}
        for side, _ in SIDES:
            black, white = 'Sleeves.'+side, 'Cuffs.'+side
            a, b, linked = bind_seam(self.parts[black], self.parts[white])
            if len(a) != 40 or not linked:
                raise ValueError(f'Invalid 40-point binding on {side}')
            self.stitches[side] = a, b
            lookup = np.full(len(self.parts[black].v), -1, dtype=int)
            lookup[a] = b
            self.alias[black, white] = lookup
        arm = [k+'.'+side for side, _ in SIDES for k in ARMS]
        pairs = list(combinations(arm, 2)) + [(a, b) for a in arm for b in BODY]
        pairs += [('Skirt', b) for b in ('Legs', *BACK, 'Torso', 'Placket')]
        pairs += [('Collar', b) for b in (*BACK, 'HairFront', 'HairSilk', 'Jabot', 'Head', 'Torso')]
        pairs += [(a, a) for a in (*arm, 'Skirt', 'Collar', 'Torso')]
        if 'hem_edge_ring' in self.objects['Skirt']:
            # One welded pair: self testing also checks the two wider
            # forefeet against each other without filtering at the midline.
            pairs.append(('Legs','Legs'))
        if kinetic:
            # Intentional overlaps: scalp/roots, head/neck, and only the
            # upper sleeve inset. The new neckline and free folds must clear.
            pairs += [('Collar','Neck'),('Collar','Placket'),('Torso','Placket'),
                      ('Torso','Jabot'),('Neck','Jabot'),('Placket','Jabot')]
            pairs += [(k,'Bangs') for k in arm]
        self.checks = {a+'/'+('self' if a == b else b): (a, b) for a, b in pairs}
        self.base = {key: set() for key in self.checks}
        self.neutral = self._read(record=True)

    def _evaluate(self):
        graph = bpy.context.evaluated_depsgraph_get()
        for name, source in self.objects.items():
            if any(m.show_viewport and m.name.startswith('Outline') for m in source.modifiers):
                raise ValueError('Disable Outline before sampling')
            obj = source.evaluated_get(graph)
            mesh = obj.data
            xyz = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get('co', xyz.ravel())
            mat = np.asarray(obj.matrix_world)
            v = (xyz @ mat[:3, :3].T + mat[:3, 3])*1000.
            f = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.loop_triangles.foreach_get('vertices', f.ravel())
            for side, sign in SIDES if name in ARMS else (('', 0),):
                key = name+'.'+side if side else name
                if key in self.parts:
                    self.parts[key].update(v, f)
                else:
                    self.parts[key] = _Part(v, f, sign)
            if name == 'Legs' and not hasattr(self, 'feet'):
                below = v[:, 2] <= source['stocking_cut_m'] * 1000 + .001
                self.feet = {s: np.flatnonzero(below & (v[:, 0]*sign > 0)) for s, sign in SIDES}

    def _read(self, record=False):
        p = self.parts
        seams, feet, pairs = {}, {}, {}
        for side, (a, b) in self.stitches.items():
            delta = p['Sleeves.'+side].v[a] - p['Cuffs.'+side].v[b]
            seams[side] = float(np.linalg.norm(delta, axis=1).max())
            feet[side] = float(p['Legs'].v[self.feet[side], 2].min())
        total = new = core_total = core_new = 0
        for key, (a, b) in self.checks.items():
            result = pairs[key] = _contacts(p[a], p[b], self.alias.get((a, b)), self.base[key], record)
            if result['count'] and a.startswith('Sleeves.') and b=='Torso':
                # Both shoulders start inside the fitted shirt. Distinguish the
                # sewn upper rings from any contact lower on the free sleeve.
                hits=np.asarray(p[a].tree().overlap(p[b].tree()))[:,0]
                rings=(p[a].f[hits]%920)//40
                result['last_row']=int(rings.max())
            total += result['count']
            new += result['new']
            if not (a.startswith('Sleeves.') and b in ('Torso', 'Collar')):
                core_total += result['count']
                core_new += result['new']
        return dict(seam_mm=seams, foot_min_z_mm=feet, pairs=pairs, total=total, new=new,
                    core_total=core_total, core_new=core_new)

    def sample(self):
        self._evaluate()
        return self._read()
