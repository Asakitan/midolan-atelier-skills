"""Kite ridge ablation: compare two physical exports, never register their poses.

python -B ridge_guard.py PLAN_A GLB_A PLAN_B GLB_B --out NEW.json
Exit 1 on a contract violation, including a real change of triangle diagonals.
An identical A/A pair passes; inspect face.moved to confirm an intervention.
Coordinates and all positional tolerances are in head-local U unless marked.
"""
import argparse
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from reproject import Study, neutral, lip, read, save, rotation, front_map, section
from charbuild.delivery import tracks
from cage import head


# Float32 transport of this metre-scale character, not an artistic tolerance.
POS, SCALAR, UV = 2.e-4, 2.e-6, 2.e-7
FACE, HULL = 'Face', 'Stroke.Face'
FRAMES = (1, 29, 31, 49)


def peak(x):
    return float(np.max(np.abs(x), initial=0.))


class Guard:
    def __init__(self):
        self.errors = []
        self.order = []
        self.maxima = {}
        self.report = dict(schema='ridge-guard/1', errors=self.errors, order_only=self.order,
                           peaks=self.maxima, tolerances=dict(position_U=POS, scalar=SCALAR, uv=UV))

    def test(self, label, ok):
        if not ok:
            self.errors.append(label)

    def delta(self, key, a, b, name='', tol=SCALAR):
        if np.ndim(b) and np.shape(a) != np.shape(b):
            raise ValueError(f'{key} size changed: {name}')
        value = peak(np.asarray(a, float)-np.asarray(b, float))
        self.maxima[key] = max(value, self.maxima.get(key, 0.))
        self.test(f'{key} {name}: {value:g} > {tol:g}', value <= tol)
        return value


def material_table(src):
    """Resolve resource indices before comparing the unlit materials by name."""
    d = src.doc
    images = {r['name']: src.view(r['bufferView']) for r in d['images']}
    mats = {m['name']: deepcopy(m) for m in d['materials']}
    if len(mats) != len(d['materials']) or len(images) != len(d['images']):
        raise ValueError('Kite requires unique image and material names')
    for m in mats.values():
        for block in (m, m.get('pbrMetallicRoughness', {})):
            for key, slot in block.items():
                if key.endswith('Texture'):
                    tex = dict(d['textures'][slot['index']])
                    tex['source'] = d['images'][tex['source']]['name']
                    if 'sampler' in tex:
                        tex['sampler'] = d['samplers'][tex['sampler']]
                    slot['index'] = tex
    return mats, images


def clips(s):
    return {anim['name']: {(s.nodes[i][0]['name'], path): tr
            for (i, path), tr in tracks(s.source, anim, s.nodes, s.defaults).items()}
            for anim in s.source.doc['animations']}


def node(s, n):
    row, parent, local = s.nodes[n]
    return (s.nodes[parent][0]['name'] if parent is not None else None,
            'mesh' in row, 'skin' in row), local


def rig(g, a, b):
    sa, sb = a.scene, b.scene
    g.test('Unexpected camera', not any(s.source.doc.get('cameras') for s in (sa,sb)))
    ma, ia = material_table(sa.source)
    mb, ib = material_table(sb.source)
    g.test('Material or texture assignment changed', ma == mb and ia.keys() == ib.keys())
    repacked = []
    for k in ia.keys() & ib.keys():
        if ia[k] != ib[k]:
            with Image.open(BytesIO(ia[k])) as p, Image.open(BytesIO(ib[k])) as q:
                if np.array_equal(np.asarray(p.convert('RGBA')), np.asarray(q.convert('RGBA'))):
                    repacked.append(k)
                else:
                    g.errors.append('Changed texture pixels: '+k)
    if a.ids.keys() != b.ids.keys() or any(len(x.ids) != len(x.scene.nodes) for x in (a,b)):
        raise ValueError('Active node names changed or ambiguous')
    if a.ids != b.ids or list(ma) != list(mb) or list(ia) != list(ib):
        g.order.append('Node/material/image indices')
    for k, i in a.ids.items():
        j = b.ids[k]
        p, x = node(sa,i)
        q, y = node(sb,j)
        g.test('Changed parent or node type: '+k, p == q)
        g.delta('node_matrix', x, y, k)
    ca, cb = clips(sa), clips(sb)
    if (not ca or ca.keys() != cb.keys() or
            any(len(ca) != len(s.source.doc['animations']) for s in (sa,sb))):
        raise ValueError('Animation list changed or ambiguous')
    for clip, ta in ca.items():
        tb = cb[clip]
        if ta.keys() != tb.keys():
            raise ValueError('Animation tracks changed: '+clip)
        for key, p in ta.items():
            q = tb[key]
            label = '/'.join((clip, *key))
            g.test('Sampler changed: '+label, p.mode == q.mode)
            g.delta('key_times_s', p.time, q.time, label)
            data = q.data
            if p.rotation and p.mode=='LINEAR' and p.data.shape==q.data.shape:
                # The player takes the short arc; q and -q are the same key.
                flip = np.sum(p.data*q.data,axis=-1,keepdims=True)<0
                if flip.any():
                    g.order.append(label+' quaternion signs')
                    data = np.where(flip,-data,data)
            g.delta('key_data', p.data, data, label)
    g.report['resources'] = dict(materials=len(ma), images=len(ia), repacked=repacked,
        nodes=len(a.ids), meshes=len(sa.parts), clips={k: len(v) for k,v in ca.items()})


def blocks(st, name):
    """One primitive per Kite material. Resolve palette indices to bone names."""
    s, i = st.scene, st.ids[name]
    node = s.nodes[i][0]
    doc = s.source.doc
    mesh = doc['meshes'][node['mesh']]
    joints, inv = s.skins[node['skin']]
    bones = [s.nodes[j][0]['name'] for j in joints]
    out, off = {}, 0
    for p, (_, f, (ids,w), _, _) in zip(mesh['primitives'], s.parts[i]):
        tag = doc['materials'][p['material']]['name']
        if tag in out:
            raise ValueError('Ambiguous material at '+name)
        attrs = {k: s.source.array(v) for k,v in p['attributes'].items()
                 if not k.startswith(('WEIGHTS_', 'JOINTS_'))}
        n = len(w)
        weights = np.zeros((n, len(bones)))
        np.add.at(weights, (np.arange(n)[:,None], ids), w)
        attrs['skin'] = weights[:,np.argsort(bones)]
        for t, target in enumerate(p.get('targets', [])):
            for key, index in target.items():
                attrs[f'{t}.{key}'] = s.source.morph(index,n)
        out[tag] = (off, f, attrs)
        off += n
    names = mesh.get('extras', {}).get('targetNames', [])
    return out, sorted(bones), inv[np.argsort(bones)], names, s.defaults[i]


def cyclic(f):
    # Ordered triangles, modulo a cyclic shift only. A reversed winding is a change.
    return np.take_along_axis(f,(np.argmin(f,1)[:,None]+np.arange(3))%3,axis=1)


def diagonal_changes(f, h, ids, quads):
    """Count complete diagonal switches, not just changed triangle rows."""
    before, after = (Counter(map(tuple, cyclic(t))) for t in (f,h))
    drop, add = before-after, after-before
    old = sum(drop.values())
    if ids is not None:
        edges = {(a,b): c for tri in drop for a,b,c in
                 (tri, (tri[1],tri[2],tri[0]), (tri[2],tri[0],tri[1]))}
        def tri(a,b,c):
            return min((a,b,c),(b,c,a),(c,a,b))
        for (i,j), k in edges.items():
            l = edges.get((j,i))
            if l is None or tuple(sorted(ids[[i,j,k,l]])) not in quads:
                continue
            u,v,w,x = tri(i,j,k),tri(j,i,l),tri(j,k,l),tri(k,i,l)
            if drop[u] and drop[v] and add[w] and add[x]:
                drop[u] -= 1
                drop[v] -= 1
                add[w] -= 1
                add[x] -= 1
    return dict(removed=old, diagonal_flips=(old-sum(drop.values()))//2,
                other_removed=sum(drop.values()), other_added=sum(add.values()))


def pen_points(st, pressure):
    # studio.pen at A's rest cage. Do NOT re-evaluate pressure on B.
    chunks = blocks(st, FACE)[0]
    n = np.vstack([attrs['NORMAL'] for _,_,attrs in chunks.values()])[st.ordered].astype(float)
    lengths = np.linalg.norm(n,axis=1)
    if peak(lengths-1.)>SCALAR:
        raise ValueError('Invalid Face normals')
    n /= lengths[:,None]
    return st.xyz[st.ordered] + .70*pressure[:,None]*n


def shell(g, a, b, order):
    base=a.base
    if 'cheek_revision' in b.plan['design']:
        source=deepcopy(a.plan)
        source['design'].pop('ridge_field',None)
        base=head(source)[0]
    x,y,z = base.T
    p = np.maximum.reduce([np.clip(t,0.,1.) for t in ((abs(x)-61)/11, (-y-32)/19, (10-z)/9)])
    p = np.maximum(p, np.clip((5.8-abs(x))/3.,0.,1.)*np.clip((z-59.)/8.,0.,1.))
    ref = pen_points(a,p)
    u = a.rest[a.ids[HULL]][0]/a.unit
    v = b.rest[b.ids[HULL]][0][order]/b.unit
    _, ids = cKDTree(ref).query(u)  # bind ONCE in A, apply without a second nearest search
    g.delta('shell_A_U', u, ref[ids],tol=POS)
    g.delta('shell_B_U', v, pen_points(b,p)[ids],tol=POS)
    d = v-u
    g.report['stroke'] = dict(source_vertices=len(np.unique(ids)),
            changed_rows=int((np.linalg.norm(d,axis=1)>POS).sum()), peak_xyz_U=abs(d).max(0))
    return ids


def compare_meshes(g, a, b, dx):
    maps, differences = {}, {}
    counts = [0,0]
    # Face and hull get their normals from the changing skin. No other
    # attributes may move, including POSITION deltas on every shape key.
    def key(st,name,off,attrs):
        uv = attrs['TEXCOORD_0']
        if name == FACE:
            return np.c_[uv, st.bind[off:off+len(uv)]]
        if name == HULL:
            return uv
        return np.c_[uv, attrs['POSITION'].astype(float)/st.unit]
    # A changed corner affects normals on incident quads. Two triangle
    # hops cover even the opposite corner, twice that for the offset hull.
    halo = {}
    changed = abs(a.base[:,0]-b.base[:,0])>1.e-10
    tris = a.bind[a.tri]
    for kind in (FACE,HULL):
        for _ in range(2):
            changed[tris[changed[tris].any(1)]] = True
        halo[kind] = changed.copy()
    quads = None
    for name,i in a.ids.items():
        if i not in a.rest:
            continue
        p,ja,ia,ka,wa = blocks(a,name)
        q,jb,ib,kb,wb = blocks(b,name)
        if p.keys()!=q.keys() or ja!=jb or ka!=kb:
            raise ValueError('Changed primitives, skin or morphs: '+name)
        if list(p)!=list(q):
            g.order.append(name+' primitives')
        g.delta('inverse_bind', ia, ib, name)
        g.delta('default_weights', wa, wb, name)
        maps[name] = np.empty(len(a.rest[i][0]),int)
        for tag,(off,f,attrs) in p.items():
            dst,t,other = q[tag]
            label = name+'/'+tag
            ka,kb = key(a,name,off,attrs),key(b,name,dst,other)
            if ka.shape!=kb.shape or attrs.keys()!=other.keys():
                raise ValueError('Vertex or attribute count changed: '+label)
            counts[0] += len(ka)
            counts[1] += len(f)
            order = np.arange(len(ka))
            if not np.array_equal(ka,kb):
                _,order = cKDTree(kb).query(ka)
                if len(np.unique(order))!=len(order):
                    raise ValueError('No one-to-one bind/UV correspondence: '+label)
                if np.any(np.diff(order)<0):
                    g.order.append(label+' vertices')
            maps[name][off:off+len(order)] = dst+order
            ids = None
            if name == FACE:
                ids = a.bind[off:off+len(order)]
                g.test(label+' bind IDs', np.array_equal(ids,b.bind[dst+order]))
            if name == HULL:
                if len(p)!=1:
                    raise ValueError('Expected one Stroke.Face material')
                ids = shell(g,a,b,maps[name])
            for k,v in attrs.items():
                d = other[k][order].astype(float)-v
                if k == 'POSITION' and ids is not None:
                    if name == FACE:
                        d[:,0] -= dx[ids]*a.unit
                        g.delta('face_split_residual_U',d/a.unit,0,label,POS)
                    continue
                if k.endswith('NORMAL') and ids is not None:
                    metric = name+'_normal_delta'
                    g.maxima[metric] = max(peak(d), g.maxima.get(metric,0.))
                    g.delta('remote_normals',d[~halo[name][ids]],0,label+'/'+k)
                elif k.endswith('POSITION'):
                    metric = 'unchanged_U' if k=='POSITION' else 'morph_delta_U'
                    g.delta(metric, d/a.unit,0,label+'/'+k,POS)
                else:
                    g.delta(k,d,0,label,UV if k.startswith('TEXCOORD') else SCALAR)
            h = np.argsort(order)[t]
            if np.array_equal(f,h):
                continue
            if ids is not None and quads is None:
                quads = {tuple(sorted(row)) for row in head(a.plan)[1] if len(row)==4}
            diff = diagonal_changes(f,h,ids,quads)
            if diff['removed'] or diff['other_added']:
                differences[label] = diff
                g.errors.append('Oriented triangulation changed: '+label)
            else:
                g.order.append(label+' triangles')
    g.test('Missing Stroke.Face', HULL in maps)
    g.report.update(vertices_A=counts[0], triangles_A=counts[1], topology_changes=differences)
    return maps


def face(g, a, b):
    origin,D = neutral(a)
    ob,db = neutral(b)
    g.delta('origin_D_U',np.r_[origin,D],np.r_[ob,db],tol=POS)
    p,q = [st.xyz[st.ordered] for st in (a,b)]
    if p.shape!=q.shape:
        raise ValueError('Different face cage sizes')
    dx = q[:,0]-p[:,0]
    g.delta('profile_YZ_U',p[:,1:],q[:,1:],tol=POS)
    # Read the painted line through each file's own UVs, not a paper landmark.
    ma, mb = lip(a, a.xyz), lip(b, b.xyz)
    for k in ma:
        g.delta('mouth_U', ma[k], mb[k], k, POS)
    # The oblique experiment keeps both extrema. In a separately declared
    # width edit compare against its predicted supports; also enforce the
    # untouched midline, sockets, eye movement, normals, paint and profile.
    narrow='cheek_revision' in b.plan['design']
    front=b.base if narrow else p
    if narrow:
        spec=b.plan['design']['cheek_revision']
        # Reconstruct the source cut independently. Above y=-29 the
        # lateral meridians may move, but none of the orbital windows can.
        layout={}
        head(a.plan,layout=layout)
        chart=layout['ids']
        r=layout['rings']
        columns=np.minimum(np.arange(144),144-np.arange(144))
        allowed=(chart>=0)&(r[:,:,1]<0.)&(abs(r[:,:,0])>spec['core'])
        allowed&=((r[:,:,1]<-29.)|((columns>26)&(columns<72-26)))
        core=np.ones(len(p),bool)
        core[chart[allowed]]=False
        g.delta('fixed_core_U',p[core],q[core],tol=POS)
        g.test('Moved the orbital support',not np.any(abs(dx[np.concatenate(
            [v[0] for v in a.spans.values()])])>POS))
        g.test('Unsigned expansion', not np.any(abs(q[:,0])>abs(p[:,0])+POS))
        g.test('Expected a real local correction',np.max(abs(dx))>POS)
    ys, ix = np.unique(p[:,1],return_inverse=True)
    order = np.argsort(ix)
    start = np.flatnonzero(np.r_[True, np.diff(ix[order])!=0])
    for op in (np.minimum,np.maximum):
        g.delta('planned_extrema_error_U' if narrow else 'front_extrema_U',
                op.reduceat(front[order,0],start),
                op.reduceat(q[order,0],start),tol=POS)
    for label,st in zip(('A','B'),(a,b)):
        g.delta('recipe_U',st.xyz,st.base[st.bind],label,POS)
        g.test(label+' head topology/material errors: '+str(st.errors), not st.errors)
    aperture = np.concatenate([a.bind[v.ravel()] for v in a.aperture.values()])
    keep = dict(aperture=aperture, cup=a.bind[a.tri[a.wall]],
                ink=a.bind[a.tri[a.material=='Lid ink']],
                centre=np.flatnonzero(abs(p[:,0]-origin[0])<=POS),
                upper=np.flatnonzero(p[:,1]>=origin[1]-POS))
    for key,ids in keep.items():
        g.delta(key+'_U',p[ids],q[ids],tol=POS)
    g.test('Crossed sagittal centre',not np.any(p[:,0]*q[:,0]<-POS*POS))
    sections = [section(st.xyz,st.tri[~st.wall],[1,0,0],origin[0])[0].reshape(-1,3)
                for st in (a,b)]
    gap = max(peak(cKDTree(x).query(y)[0]) for x,y in (sections,sections[::-1]))
    g.delta('sagittal_cut_U',gap,0,tol=POS)
    active = np.flatnonzero(abs(dx)>POS)
    sockets = np.concatenate([v[0] for v in a.spans.values()])
    g.report['face'] = dict(origin_U=origin, D_U=D, cage=a.cage,
        bounds_U=[[x.min(0),x.max(0)] for x in (p,q)],
        protected={k:len(np.unique(ids)) for k,ids in keep.items()},
        latitudes=len(ys), moved=len(active), moving_socket_points=len(np.intersect1d(active,sockets)),
        peak_X_U=peak(dx), dx_range_U=[dx.min(),dx.max()],
        lower_lid_min_y_U=p[aperture,1].min(),
        moved_box_A_U=[p[active].min(0),p[active].max(0)] if len(active) else None,
        columns=['cage_id','x_A_U','y_A_U','z_A_U','dx_U'],
        points=[[int(i),*p[i],dx[i]] for i in active])
    return dx


def eye_maps(st, parts):
    # F1 ruler and fixed head-local cameras. Bare face plus the two globes.
    v,f,labels = st.panels(parts)[0]
    for yaw in (0,-90,90):
        xyz = (v-[0.,34.,0.])@rotation(yaw,0,0).T
        yield front_map(xyz,f,labels,(800,800),4.)[0]


def poses(g,a,b,maps,dx):
    rows = {}
    for frame in FRAMES:
        wa,_,p = a.get(frame)
        wb,_,q = b.get(frame)
        g.delta('world_matrix', [wa[i] for i in a.ids.values()],
                [wb[b.ids[k]] for k in a.ids],str(frame))
        for name,order in maps.items():
            i,j = a.ids[name],b.ids[name]
            u,v = p[i][0],q[j][0][order]
            if frame==1:
                g.delta('neutral_U',u,a.rest[i][0]/a.unit,name,POS)
                g.delta('neutral_U',v,b.rest[j][0][order]/b.unit,name,POS)
            d = v-u
            if name==FACE:
                d[:,0] -= dx[a.bind]
            elif name==HULL:
                d -= b.rest[j][0][order]/b.unit-a.rest[i][0]/a.unit
            g.delta('posed_residual_U',d,0,f'{frame}/{name}',POS)
        row = dict(rim_U={},max_open_U={},bare_pixels={})
        for side in ('R','L'):
            x,y = [parts[st.face_id][0][st.aperture[side]] for st,parts in ((a,p),(b,q))]
            row['rim_U'][side] = g.delta('posed_rim_U',x,y,side,POS)
            gaps = [float(np.linalg.norm(t[0]-t[1],axis=1).max()) for t in (x,y)]
            row['max_open_U'][side] = gaps
            if frame==31:
                g.test('Closed aperture gap: '+side, max(gaps)<=POS)
        for yaw,x,y in zip((0,-90,90),eye_maps(a,p),eye_maps(b,q)):
            eye = (x>=10)|(y>=10)|(x==2)|(y==2)
            row['bare_pixels'][yaw] = dict(eye_labels_changed=int(((x!=y)&eye).sum()),
                    silhouette_changed=int(((x==0)!=(y==0)).sum()))
        rows[frame] = row
    g.report.update(frames=rows,
        raster='Diagnostic only: 800 square, 4 px/U at (0,34,0), head-local yaw; no hair, outline or tint.')


def compare(g,a,b):
    pa,pb = deepcopy(a.plan),deepcopy(b.plan)
    if 'cheek_revision' in pb['design']:
        pb['design'].pop('cheek_revision')
        g.test('Plan differs outside the approved cheek revision',pa==pb)
    else:
        for plan in (pa,pb):
            plan['design'].pop('ridge_field',None)
        g.test('Plan differs outside design.ridge_field',pa==pb)
    rig(g,a,b)
    dx = face(g,a,b)
    maps = compare_meshes(g,a,b,dx)
    poses(g,a,b,maps,dx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan_a','glb_a','plan_b','glb_b'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new report path')
    g = Guard()
    try:
        compare(g, Study(read(args.plan_a),args.glb_a), Study(read(args.plan_b),args.glb_b))
    except (ValueError,KeyError) as exc:
        g.errors.append('Incomplete comparison: '+str(exc))
    g.report['ok'] = not g.errors
    save(args.out,g.report)
    print('matched' if not g.errors else 'failed:', *g.errors, sep='\n')
    return int(bool(g.errors))


if __name__ == '__main__':
    raise SystemExit(main())
