"""Hair contacts relative to the actual neutral mesh, in world mm.

    comb = Comb(audit.parts)                 # neutral Audit or ExportAudit
    row = comb.sample(audit.sample())        # use just-updated parts

No geometry edits or animation assumptions. GLB indices must have been mapped
to the bind cage as in ExportAudit. Sampled surfaces, not swept volumes.

flagged = nonadjacent same-lock folds, new lock combinations, contacts beyond
the paired one-ring bind patch, hard garment/neck contacts or new sight blocks.
slide is triangle turnover *within* an existing joint patch. Inspect reach_mm
even if counts stay constant. Lost links may be detachment or natural parting.
"""
from itertools import combinations_with_replacement, product
import numpy as np
from motion_audit import _pierce


def _components(part):
    """Connected material islands. A proximity weld would merge crossing locks."""
    f = part.f
    roots = np.arange(len(part.v))
    while True:
        old = roots.copy()
        np.minimum.at(roots, f, roots[f].min(1)[:, None])
        roots = roots[roots]
        if np.array_equal(old, roots):
            return np.unique(roots, return_inverse=True)[1].ravel()


def _hits(a, b):
    if (a.hi < b.lo).any() or (a.lo > b.hi).any():
        return np.empty((2, 0), int)
    i, j = np.asarray(a.tree().overlap(b.tree()), dtype=int).reshape(-1, 2).T
    if a is b:
        ok = (i < j) & ~(a.f[i, :, None] == b.f[j, None, :]).any((1, 2))
        i, j = i[ok], j[ok]
    return i, j


def _in(codes, reference):
    return reference[np.searchsorted(reference, codes)] == codes


def _table(codes):
    return np.r_[np.unique(codes), np.iinfo(np.int64).max]


def _reach(a, b, rest_a, rest_b):
    """Map actual edge/face hits back to material space. How far was the
    intersecting material point from the opposite face's bind plane?
    Unlike a world displacement this is invariant to a shared rigid turn.
    It is a change indicator, NOT a signed penetration depth.
    """
    point, hit = _pierce(a, b)
    i, j = np.nonzero(hit)
    k = (j+1) % 3
    e = a[i, k]-a[i, j]
    t = ((point[i, j]-a[i, j])*e).sum(1) / (e*e).sum(1)
    ref = rest_a[i, j] + t[:, None]*(rest_a[i, k]-rest_a[i, j])
    normal = np.cross(rest_b[:, 1]-rest_b[:, 0], rest_b[:, 2]-rest_b[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    distance = abs(((ref-rest_b[i, 0])*normal[i]).sum(1))
    return float(distance.max(initial=0)), hit.any(1)


def _separation(x,y):
    """Signed maximum separating-axis gap in mm, computed at binary64 precision.

    The BVH uses single-precision coordinates. At the actual GLB precision
    some candidate contacts are separated by a few nanometres. A positive
    projection gap on any unit axis proves disjointness; unresolved touching
    triangles and coplanar overlaps still block acceptance.
    """
    e,f=np.roll(x,-1,axis=0)-x,np.roll(y,-1,axis=0)-y
    n,m=np.cross(e[0],e[1]),np.cross(f[0],f[1])
    axes=np.vstack([n,m,np.cross(e[:,None,:],f[None,:,:]).reshape(-1,3),
                    np.cross(e,n),np.cross(f,m)])
    axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1.e-32)
    p,q=x@axes.T,y@axes.T
    return float(max(np.max(p.min(0)-q.max(0)),np.max(q.min(0)-p.max(0))))


class _Layer:
    def __init__(self, a, b, islands, bind):
        self.disjoint=0
        self.min_gap=np.inf
        self.a, self.b = a, b
        self.units = islands[a], islands[b]
        self.bind = bind[a], bind[b]
        i, j = _hits(a, b)
        self.exact = _table(i*len(b.f)+j)
        self.bundles = _table(self._bundle(a.f[i], b.f[j]))
        self.patch = _table(self._pairs(a.f[i], b.f[j]))

    def _pairs(self, f, g):
        # A pair lies on the same local patch iff its two triangles each
        # share a vertex with the two sides of ONE neutral intersection.
        return f.astype(np.int64)[:, :, None]*len(self.b.v)+g[:, None, :]

    def _bundle(self, f, g):
        a, b = self.units
        return a[f[:, 0]]*len(b)+b[g[:, 0]]

    def read(self):
        a, b = self.a, self.b
        i, j = _hits(a, b)
        f, g = a.f[i], b.f[j]
        bundle = self._bundle(f, g)
        active = np.searchsorted(self.bundles, bundle)
        known = self.bundles[active] == bundle
        lost = np.ones(len(self.bundles)-1, bool)
        lost[active[known]] = False
        removed = [list(divmod(int(r), len(b.v))) for r in self.bundles[:-1][lost]]
        if not len(i):
            return dict(hits=0, changed=0, lost_links=removed, same_lock=0, new_lock_pairs=0,
                        new_lock_hits=0, escaped=0, slide=0, unresolved=0, reach_mm=0.) if removed else None
        fresh = ~_in(i*len(b.f)+j, self.exact)
        # Re-tessellated quads can keep a triangle slot but change its vertices.
        (va, fa), (vb, fb) = self.bind
        fresh |= (fa[i] != f).any(1) | (fb[j] != g).any(1)
        inside = (self.units[0][f[:, 0]] == self.units[1][g[:, 0]]) & (a is b)
        foreign = ~known & ~inside
        escaped = fresh & ~foreign & ~inside
        escaped[escaped] = ~_in(self._pairs(f[escaped], g[escaped]), self.patch).any((1, 2))
        suspect = inside | foreign | escaped
        x, y = a.v[f].astype(float), b.v[g].astype(float)
        da, ha = _reach(x, y, va[f], vb[g])
        db, hb = _reach(y, x, vb[g], va[f])
        unresolved=~(ha|hb)
        separated=np.zeros(len(i),bool)
        for k in np.flatnonzero(unresolved):
            gap=_separation(x[k],y[k])
            if gap>1.e-8:
                self.disjoint+=1
                self.min_gap=min(self.min_gap,gap)
                separated[k]=True
        if separated.any():
            inside &= ~separated
            foreign &= ~separated
            escaped &= ~separated
            fresh &= ~separated
            suspect &= ~separated
            unresolved &= ~separated
        row = dict(hits=int((~separated).sum()), changed=int(fresh.sum()), same_lock=int(inside.sum()), lost_links=removed,
                   new_lock_pairs=len(np.unique(bundle[foreign])), new_lock_hits=int(foreign.sum()),
                   escaped=int(escaped.sum()), slide=int((fresh & ~suspect).sum()),
                   unresolved=int(unresolved.sum()), reach_mm=max(da, db))
        if suspect.any():
            k = int(np.flatnonzero(suspect)[0])
            row['example'] = dict(faces=[int(i[k]), int(j[k])],
                                  islands=[int(self.units[0][f[k, 0]]), int(self.units[1][g[k, 0]])],
                                  triangles_mm=[x[k].round(3).tolist(), y[k].round(3).tolist()])
        return row


class Comb:
    def __init__(self, parts):
        self.parts = parts
        self.hair = ('HairShell', 'HairFront', 'HairSilk', 'HairBack')
        if 'Bangs' in parts:
            self.hair += ('Bangs',)
        sources = [parts[k] for k in (*self.hair, 'Head')]
        bind = {p: (p.v.astype(float), p.f.copy()) for p in sources}
        islands = {p: _components(p) for p in sources}
        self.islands = {k: int(islands[parts[k]].max()+1) for k in self.hair}
        rows = [*combinations_with_replacement(self.hair, 2), *product(self.hair, ('Head',))]
        self.layers = {a+'/'+b: _Layer(parts[a], parts[b], islands, bind) for a, b in rows}
        cuffs = ('Cuffs.L', 'Cuffs.R')
        targets = ('Neck', 'Collar', 'Jabot', 'Placket')
        self.hard = [*product(self.hair, (*targets, 'Torso', 'Skirt', *cuffs)), *product(cuffs, targets)]
        head = bind[parts['Head']][0]
        if len(head) != 7600:
            raise ValueError('Expected registered v014/v015 head topology')
        # Posterior skull is rigid, unlike the blinking lid loops.
        self.ids = np.flatnonzero(head[:, 1] > 0)[::8]
        self.ref = head[self.ids]-head[self.ids].mean(0)
        self.bind_cover = self._blocked()

    def _blocked(self):
        """Probe actual socket chords and lip vertices in head-relative views.
        Counts refer to rays, not pixels. Opaque hair, no outlines or lighting.
        """
        skin = self.parts['Head']
        head = skin.v
        skull = head[self.ids].astype(float)
        u, _, vh = np.linalg.svd(self.ref.T @ (skull-skull.mean(0)))
        # orbits.socket: 72 samples per loop; upper arc 30 edges, lower 42.
        # complexion.py lip y=165, actual mouth row on the positive-X-first cage.
        samples = {'mouth': head[[3053, 3054, 3055, 2958, 2959, 2960, 2961]]}
        for name, first in (('eye.L', 6231), ('eye.R', 4646)):
            loop = head[first:first+72]
            k = np.arange(1, 30)
            a, b = loop[k], loop[-np.rint(k*42/30).astype(int)]
            samples[name] = np.vstack([a+t*(b-a) for t in (.2, .5, .8)])
        trees = [(k, self.parts[k].tree()) for k in self.hair]
        blocked = set()
        self.rays = 3*sum(len(points) for points in samples.values())
        for yaw in (-20, 0, 20):
            t = np.radians(yaw)
            ray = np.array([-np.sin(t), np.cos(t), 0.]) @ u @ vh
            for label, points in samples.items():
                for index, point in enumerate(points):
                    origin = point - 2000.*ray
                    d = skin.tree().ray_cast(origin, ray, 2000.)[3]
                    for name, tree in trees:
                        if tree.ray_cast(origin, ray, d if d is not None else 2000.)[0] is not None:
                            blocked.add((label, yaw, index, name))
        return blocked

    def sample(self, step=None):
        pairs = {}
        for name, layer in self.layers.items():
            row = layer.read()
            if row:
                pairs[name] = row
        external = {}
        existing = step['pairs'] if step is not None else {}
        for a, b in self.hard:
            status = existing.get(a+'/'+b, existing.get(b+'/'+a))
            count = status['count'] if status is not None else len(_hits(self.parts[a], self.parts[b])[0])
            if count:
                external[a+'/'+b] = count
        covered = self._blocked()
        new_cover = sorted(covered-self.bind_cover)
        flags = [k for k, r in pairs.items() if r['hits'] and
                 (r['same_lock'] or r['new_lock_hits'] or r['escaped'] or r['unresolved'])]
        flags.extend(external)
        if new_cover:
            flags.append('face')
        return dict(pairs=pairs, external=external, rays=self.rays, covered=sorted(covered),
                    new_cover=new_cover, flagged=flags)


class Sweep:
    """Summarise one playback without mistaking buried joined roots for tangles."""
    def __init__(self,audit,receipt):
        self.comb=Comb(audit.parts)
        self.data=receipt['locks']=dict(islands=self.comb.islands, samples=0,
            blocked=0,face_rays=0,hard_pairs=len(self.comb.hard),layers=len(self.comb.layers),
            flagged_frames=0,peak_shift_mm=0.,lost_neutral_pairs={},examples=[])
        self.audit=audit

    def add(self,step,clip,f):
        data=self.data
        out=self.comb.sample(step)
        rejected=sum(layer.disjoint for layer in self.comb.layers.values())
        if rejected:
            data.update(disjoint_by_double_sat=rejected,
                        min_proven_gap_mm=min(layer.min_gap for layer in self.comb.layers.values()))
        data['samples']+=1
        data['face_rays']+=out['rays']
        data['blocked']+=len(out['covered'])
        for key,row in out['pairs'].items():
            if row['lost_links']:
                lost=data['lost_neutral_pairs']
                lost[key]=max(lost.get(key,0),len(row['lost_links']))
            if row['reach_mm']>data['peak_shift_mm']:
                data.update(peak_shift_mm=row['reach_mm'],peak=[clip,f,key])
        # Exposed throat must remain joined inside the skull; the collar
        # never gets the same exemption. Report any new view obstruction.
        parts=self.audit.parts
        flags=list(out['flagged'])
        if not parts['Neck'].tree().overlap(parts['Head'].tree()):
            flags.append('head_detached')
        if out['covered'] and 'face' not in flags:
            flags.append('face')
        if flags:
            data['flagged_frames']+=1
            if len(data['examples'])<18:
                data['examples'].append(dict(clip=clip,frame=f,flags=flags,
                    hits={k:out['pairs'][k] for k in flags if k in out['pairs']},
                    contacts=out['external'],blocked=out['covered'][:3]))
