"""Read the exported Blender GLB in rest pose itself; no Blender session or image library.

python -B inspect_glb.py character.glb [--out report.json]

Count triangle instances in the default scene. Measurements use world-space metres,
glTF Y up, neutral character facing +Z. For IrisLeft/Right the node origins are the
rotation centres, not the disc centres. EyeLeft/Right instead denote textured
whole eyeballs. Their local +Z is the paint axis; centre_m is the fitted iris
chord centre, pupil_m is the surface pole inferred from the fitted sphere.
Neither texture pixels nor runtime eye tracking are inferred from vertex data.
Exit 1 for geometric or atlas issues (including non-planar iris walls); 2 for
unreadable or unsupported input. Image dimensions come from PNG/JPEG headers.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

DISCS = ('IrisLeft', 'IrisRight')
GLOBES = ('EyeLeft', 'EyeRight')


class GLB:
    """One uncompressed GLB 2.0 binary buffer, including interleaved vertex data."""

    def __init__(self, path):
        data = memoryview(path.read_bytes())
        magic, version, size, n, tag = struct.unpack_from('<4sIII4s', data)
        if (magic, version, size, tag) != (b'glTF', 2, len(data), b'JSON'):
            raise ValueError('Expected GLB 2.0 with matching length')
        self.doc = json.loads(bytes(data[20:20+n]))
        length, tag = struct.unpack_from('<I4s', data, 20+n)
        buffers = self.doc['buffers']
        if tag != b'BIN\0' or length != size - 28 - n or len(buffers) != 1 or 'uri' in buffers[0]:
            raise ValueError('Expected one embedded BIN chunk')
        used = buffers[0]['byteLength']
        if not 0 <= length - used <= 3:
            raise ValueError('Invalid binary buffer length')
        self.binary = data[28+n:28+n+used]

    def view(self, index):
        descriptor = self.doc['bufferViews'][index]
        start, size = descriptor.get('byteOffset', 0), descriptor['byteLength']
        if descriptor['buffer'] != 0 or start < 0 or size <= 0 or start + size > len(self.binary):
            raise ValueError(f'Invalid bufferView {index}')
        return self.binary[start:start+size]

    def array(self, index):
        a = self.doc['accessors'][index]
        if 'sparse' in a or 'bufferView' not in a:
            raise ValueError(f'Expected a dense, uncompressed accessor at {index}')
        dtype = np.dtype({5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2',
                          5125: '<u4', 5126: '<f4'}[a['componentType']])
        dim = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        view = a['bufferView']
        stride = self.doc['bufferViews'][view].get('byteStride', dim * dtype.itemsize)
        arr = np.ndarray((a['count'], dim), dtype, self.view(view), a.get('byteOffset', 0),
                         strides=(stride, dtype.itemsize))
        if not np.isfinite(arr).all():
            raise ValueError(f'Non-finite component in accessor {index}')
        if a.get('normalized'):
            arr = np.maximum(-1., arr.astype(float) / np.iinfo(dtype).max)
        return arr


def image_size(data, mime):
    """PNG IHDR or JPEG start-of-frame dimensions, not a pixel decode."""
    if mime == 'image/png' and data[:8] == b'\x89PNG\r\n\x1a\n' and data[12:16] == b'IHDR':
        return struct.unpack_from('>II', data, 16)
    if mime == 'image/jpeg' and data[:2] == b'\xff\xd8':
        i = 2
        while i + 4 < len(data) and data[i] == 255:
            marker, length = struct.unpack_from('>BH', data, i + 1)
            if marker in (192, 193, 194):
                h, w = struct.unpack_from('>HH', data, i + 5)
                return w, h
            if marker == 218 or length < 2:
                break
            i += length + 2
    raise ValueError(f'Expected valid embedded PNG or JPEG header, got {mime}')


def surfaces(glb):
    doc = glb.doc
    images, materials = [], []
    for image in doc.get('images', []):
        data = glb.view(image['bufferView'])
        size = image_size(data, image['mimeType'])
        if min(size) <= 0:
            raise ValueError('Empty embedded image')
        images.append(dict(name=image.get('name'), mime=image['mimeType'], size=size, bytes=len(data)))
    for mat in doc.get('materials', []):
        maps = {}
        for block in (mat, mat.get('pbrMetallicRoughness', {})):
            for slot, info in block.items():
                if not slot.endswith('Texture'):
                    continue
                index = info['index']
                source = doc['textures'][index]['source']
                if index < 0 or not 0 <= source < len(images):
                    raise ValueError(f'Broken texture reference: {slot}')
                maps[slot] = dict(texture=index, image=source, uv=info.get('texCoord', 0))
        unlit = 'KHR_materials_unlit' in mat.get('extensions', {})
        materials.append(dict(name=mat.get('name'), shader='unlit' if unlit else 'PBR',
                              double_sided=mat.get('doubleSided', False), maps=maps))
    return images, materials


def local_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = node.get('rotation', (0, 0, 0, 1))
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    m[:3, :3] = (np.eye(3) + 2 * (w * skew + skew @ skew)) * node.get('scale', (1, 1, 1))
    m[:3, 3] = node.get('translation', (0, 0, 0))
    return m


def nodes(doc):
    def walk(index, parent, ancestors):
        if index in ancestors:
            raise ValueError('Cyclic node hierarchy')
        node = doc['nodes'][index]
        world = parent @ local_matrix(node)
        if not np.isfinite(world).all():
            raise ValueError(f'Non-finite transform at node {index}')
        yield index, node, world, ancestors
        for child in node.get('children', []):
            yield from walk(child, world, ancestors + (index,))

    for root in doc['scenes'][doc.get('scene', 0)]['nodes']:
        yield from walk(root, np.eye(4), ())


def instances(doc):
    yield from (row for row in nodes(doc) if 'mesh' in row[1])


def bind_info(glb,node,world):
    """Measure the neutral mesh only after proving its bind transforms.

    glTF matrices are column-major. A posed skin cannot be measured as a
    static local mesh: each joint times its inverse bind must recover the
    same world matrix, and the vertex weights must form a partition of one.
    """
    skin=glb.doc['skins'][node['skin']]
    table={i:m for i,_,m,_ in nodes(glb.doc)}
    joints=skin['joints']
    ibm=glb.array(skin['inverseBindMatrices'])
    if len(set(joints))!=len(joints) or ibm.shape!=(len(joints),16) or not joints:
        raise ValueError(f"{node['name']}: invalid skin table")
    rest=np.array([table[j] for j in joints]) @ ibm.reshape(-1,4,4).transpose(0,2,1)
    error=float(np.max(np.abs(rest-world)))
    if error>2.e-6:
        raise ValueError(f"{node['name']}: not in bind pose (matrix error {error:g})")
    return dict(name=skin.get('name'),joints=[glb.doc['nodes'][j]['name'] for j in joints],
                matrix_error=error,weight_error=0.,max_influences=0)


def check_weights(info,attrs,label):
    j,w=attrs.get('JOINTS_0'),attrs.get('WEIGHTS_0')
    if j is None or w is None or j.dtype.kind not in 'iu' or j.shape!=w.shape or j.shape[1]!=4:
        raise ValueError(f'{label}: missing or invalid skin weights')
    if 'WEIGHTS_1' in attrs or 'JOINTS_1' in attrs:
        raise ValueError(f'{label}: expected a single four-influence skin')
    if j.max()>=len(info['joints']) or w.min()<0.:
        raise ValueError(f'{label}: invalid joint index or negative weight')
    err=float(np.abs(w.sum(axis=1)-1.).max())
    if err>2.e-6:
        raise ValueError(f'{label}: unnormalised skin weights ({err:g})')
    info['weight_error']=max(info['weight_error'],err)
    info['max_influences']=max(info['max_influences'],int((w>0.).sum(axis=1).max()))


def circle_fit(points):
    # Keep arc vertices, dropping interior tessellation and collinear eyelid cuts.
    # After a parent rotation, roundoff puts some straight-chord samples just
    # outside the segment. Compare their distance, not the exact turn sign.
    tolerance = np.ptp(points, axis=0).max() * 1e-6

    def chain(seq):
        result = []
        for point in seq:
            while len(result) > 1:
                x, y = result[-1] - result[-2]
                u, v = point - result[-1]
                if x * v - y * u > tolerance * math.hypot(x + u, y + v):
                    break
                result.pop()
            result.append(point)
        return result[:-1]

    ordered = np.unique(points, axis=0)
    rim = np.array(chain(ordered) + chain(ordered[::-1]))
    if len(rim) < 3:
        raise ValueError('No finite-area iris disc')
    x, y, k = np.linalg.lstsq(np.column_stack((2 * rim, np.ones(len(rim)))),
                              (rim ** 2).sum(axis=1), rcond=None)[0]
    radius = math.sqrt(k + x*x + y*y)
    error = np.abs(np.linalg.norm(rim - (x, y), axis=1) - radius)
    return np.array([x, y]), radius, float(error.max())


def eye_geometry(tri, pivot, forward):
    # The largest individual triangle can belong to a bent sidewall. Group by
    # normal and sum *area* before fitting, rather than averaging all vertices.
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    weight = np.linalg.norm(cross, axis=1)
    valid = weight > 0
    if not valid.any():
        raise ValueError('No finite-area iris triangles')
    normals = cross[valid] / weight[valid, None]
    normals[normals @ forward < 0] *= -1
    groups = np.unique(normals.round(4), axis=0, return_inverse=True)[1].ravel()
    main = groups == np.bincount(groups, weights=weight[valid]).argmax()
    n = np.average(normals[main], axis=0, weights=weight[valid][main])
    n /= np.linalg.norm(n)
    depth = np.median((tri[valid][main] - pivot) @ n)
    distance = (tri - pivot) @ n - depth
    tolerance = max(1e-7, float(np.ptp(tri.reshape(-1, 3), axis=0).max()) * 1e-5)
    on_plane = np.abs(distance).max(axis=1) <= tolerance
    u = np.cross(np.eye(3)[np.argmin(abs(n))], n)
    u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(n, u)], axis=1)
    offset, radius, radial_error = circle_fit((tri[on_plane].reshape(-1, 3) - pivot) @ basis)
    centre = pivot + n * depth + basis @ offset
    length = float(np.linalg.norm(centre - pivot))
    deviation = math.degrees(math.atan2(np.linalg.norm(offset), depth)) if length > tolerance else None
    return dict(pivot_m=pivot.tolist(), centre_m=centre.tolist(), normal=n.tolist(),
                radius_m=radius, rim_max_error_m=radial_error, length_m=length,
                axis_error_deg=deviation, head_angle_deg=math.degrees(math.acos(np.clip(n @ forward, -1, 1))),
                plane_max_error_m=float(abs(distance).max()), off_plane_triangles=int((~on_plane).sum()),
                plane_tolerance_m=tolerance)


def surface_edges(xyz):
    """Reunite split UV seams for topology, not for measuring positions."""
    _,keep,ids=np.unique(xyz.round(8),axis=0,return_index=True,return_inverse=True)
    faces=ids.reshape(-1,3)
    edges=np.stack((faces,np.roll(faces,-1,axis=1)),axis=-1).reshape(-1,2)
    unique,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    return keep,unique,int((counts!=2).sum()),len(keep)-len(counts)+len(faces)


def stocking_geometry(tri,cut,errors):
    """Verify a pair of continuous closed surfaces, not five individual tubes.

    Only the static standing sheet declares a cut. The mesh itself must be
    welded at that height; cutting it is a reversible preview operation.
    """
    data={}
    if np.any(np.ptp(np.sign(tri[:,:,0]),axis=1)>0):
        errors.append('Legs: faces cross the symmetry plane')
    for side,label in [(-1,'negative_x'),(1,'positive_x')]:
        part=tri[side*tri[:,:,0].mean(axis=1)>0]
        if not len(part):
            errors.append(f'Legs: missing half {label}')
            continue
        pts=part.reshape(-1,3)
        keep,edges,bad,chi=surface_edges(pts)
        links=[[] for _ in keep]
        for a,b in edges:
            links[a].append(b)
            links[b].append(a)
        pending=[0]
        seen={0}
        while pending:
            for j in links[pending.pop()]:
                if j not in seen:
                    seen.add(j)
                    pending.append(j)
        if len(seen)!=len(keep) or bad or chi!=2:
            errors.append(f'Legs: {label} is not one closed shell')
        height=part[:,:,1]
        eps=1.e-6
        below=height.max(axis=1)<=cut+eps
        above=height.min(axis=1)>=cut-eps
        if not below.any() or not above.any() or not (below | above).all():
            errors.append(f'Legs: {label} invalid ankle ring')
            continue
        foot=part[below].reshape(-1,3)
        contact=foot[np.abs(foot[:,1])<=eps,2]
        if foot[:,1].min() < -eps or not len(contact) or contact.min()>=0 or contact.max()<=0:
            errors.append(f'Legs: {label} needs heel and forefoot on the same ground plane')
        data[label]=dict(triangles=len(part),welded_vertices=len(keep),euler=chi,
                         bad_edges=bad,connected=len(seen)==len(keep),
                         inspection_triangles=int(below.sum()),height_m=float(foot[:,1].min()),
                         length_m=float(np.ptp(foot[:,2])),ground_z_m=np.unique(contact).tolist())
    return dict(inspection_cut_m=cut,halves=data)


def sphere_geometry(tri, world, head, extra, name, errors):
    """Fit the *exported* sphere in world metres, independently of its pivot."""
    pivot, linear = world[:3, 3], world[:3, :3]
    xyz = tri.reshape(-1, 3) - pivot
    keep, _, bad_edges, chi = surface_edges(xyz)
    if bad_edges or chi != 2:
        errors.append(f'{name}: not a closed sphere ({bad_edges} unpaired/nonmanifold edges, Euler {chi})')
    p = xyz[keep]
    coeff, _, rank, _ = np.linalg.lstsq(np.column_stack((2*p, np.ones(len(p)))),
                                         (p*p).sum(axis=1), rcond=None)
    if rank != 4 or np.linalg.det(linear) <= 0:
        errors.append(f'{name}: flat geometry or singular/reflected eye transform')
        return dict(pivot_m=pivot.tolist())
    offset = coeff[:3]
    radius = math.sqrt(coeff[3] + offset @ offset)
    tolerance = max(radius * 1e-5, 1e-7)
    residual = np.linalg.norm(p - offset, axis=1) - radius
    n = linear[:, 2] / np.linalg.norm(linear[:, 2])
    local = np.linalg.solve(head, n)
    local /= np.linalg.norm(local)
    centre = pivot + offset
    result = dict(pivot_m=pivot.tolist(), sphere_centre_m=centre.tolist(), eye_radius_m=radius,
                  pivot_error_m=float(np.linalg.norm(offset)), sphere_max_error_m=float(abs(residual).max()),
                  pupil_m=(centre + n * radius).tolist(), normal=n.tolist(),
                  yaw_deg=math.degrees(math.atan2(local[0], local[2])), bad_edges=bad_edges, euler=chi,
                  head_angle_deg=math.degrees(math.acos(np.clip(local[2], -1, 1))), tolerance_m=tolerance)
    if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-5) or result['sphere_max_error_m'] > tolerance:
        errors.append(f'{name}: scaled or non-spherical eyeball')
    if result['pivot_error_m'] > tolerance:
        errors.append(f'{name}: rotation pivot is not the fitted sphere centre')
    keys = ('eye_radius_m', 'iris_radius', 'iris_distance', 'rest_cant_deg')
    if any(not isinstance(extra.get(k), (float, int)) or not math.isfinite(extra[k]) for k in keys):
        errors.append(f'{name}: missing or invalid eye dimensions/rest angle')
        return result
    expected, iris, depth, yaw = (extra[k] for k in keys)
    angle = math.radians(yaw)
    direction = [math.sin(angle), 0., math.cos(angle)]
    result['rest_error_deg'] = math.degrees(math.acos(np.clip(local @ direction, -1, 1)))
    if result['rest_error_deg'] > .1:
        errors.append(f'{name}: local +Z disagrees with rest_cant_deg')
    if min(iris, depth) <= 0 or max(abs(expected - radius), abs(math.hypot(iris, depth) - radius)) > tolerance:
        errors.append(f'{name}: eye radius or iris chord dimensions disagree with measured sphere')

    # The reference depth selects the explicit latitude. Fit its normal, radius
    # and centre using actual vertices, not a reconstructed analytic ring.
    ring = p[abs(np.linalg.solve(linear, p.T)[2] - depth) <= tolerance]
    result['ring_vertices'] = len(ring)
    if len(ring) < 3:
        errors.append(f'{name}: missing iris chord ring')
        return result
    origin = ring.mean(axis=0)
    u, v, normal = np.linalg.svd(ring - origin, full_matrices=False)[2]
    if normal @ n < 0:
        normal *= -1
    basis = np.column_stack((u, v))
    xy, rim_radius, radial_error = circle_fit((ring - origin) @ basis)
    disk = origin + basis @ xy
    arm = disk - offset
    length = float(arm @ normal)
    tilt = math.degrees(math.acos(np.clip(normal @ n, -1, 1)))
    plane_error = float(abs((ring - origin) @ normal).max())
    result.update(centre_m=(pivot + disk).tolist(), length_m=length, radius_m=rim_radius,
                  ring_normal=normal.tolist(), rim_max_error_m=radial_error,
                  plane_max_error_m=plane_error, axis_error_deg=tilt)
    if tilt > .1 or max(plane_error, radial_error, abs(length-depth), abs(rim_radius-iris),
                         np.linalg.norm(arm - n*depth)) > tolerance:
        errors.append(f'{name}: iris chord is off-axis, off-plane or has incorrect size')
    return result


def mesh_geometry(glb, node, world, materials, errors):
    mesh = glb.doc['meshes'][node['mesh']]
    name = node.get('name', mesh.get('name'))
    pieces, slots, uv_ranges, collapsed = [], set(), {}, {}
    skin=bind_info(glb,node,world) if 'skin' in node else None
    for i, prim in enumerate(mesh['primitives']):
        label = f'{name}[{i}]'
        if prim.get('mode', 4) != 4 or 'KHR_draco_mesh_compression' in prim.get('extensions', {}):
            raise ValueError(f'{label}: expected uncompressed triangles')
        attrs = {k: glb.array(v) for k, v in prim['attributes'].items()}
        if skin is not None:
            check_weights(skin,attrs,label)
        p = attrs['POSITION'].astype(float)
        if p.shape[1] != 3 or any(len(v) != len(p) for v in attrs.values()):
            raise ValueError(f'{label}: inconsistent vertex attributes')
        idx = glb.array(prim['indices']).ravel() if 'indices' in prim else np.arange(len(p))
        if not len(idx) or len(idx) % 3 or idx.dtype.kind not in 'iu' or idx.min() < 0 or idx.max() >= len(p):
            raise ValueError(f'{label}: invalid triangle indices')
        maps = {}
        if 'material' in prim:
            slot = prim['material']
            if not 0 <= slot < len(materials):
                raise ValueError(f'{label}: invalid material reference')
            slots.add(slot)
            maps = materials[slot]['maps']
        sampled = {k: f"TEXCOORD_{info['uv']}" for k, info in maps.items()}
        for key, channel in sampled.items():
            if channel not in attrs:
                errors.append(f'{label}: missing UV for {key}')
        if name in GLOBES and 'baseColorTexture' not in maps:
            errors.append(f'{label}: whole eye requires a base colour texture')
        for key, uv in attrs.items():
            if key.startswith('TEXCOORD_'):
                lo, hi = uv_ranges.get(key, (math.inf, -math.inf))
                uv_ranges[key] = min(lo, float(uv.min())), max(hi, float(uv.max()))
                if uv.shape[1] != 2 or uv.min() < -1e-4 or uv.max() > 1.0001:
                    errors.append(f'{label}: invalid atlas {key}')
                elif key in sampled.values():
                    a, b, c = uv[idx.reshape(-1, 3)].astype(float).transpose(1, 0, 2)
                    u, v = (b - a).T
                    s, t = (c - a).T
                    # A constant colour swatch may collapse intentionally. Report,
                    # but do not reject a valid point sample as a 3D degeneracy.
                    flat = int((u * t == v * s).sum())
                    collapsed[key] = collapsed.get(key, 0) + flat
                    if name in GLOBES and flat:
                        errors.append(f'{label}: collapsed painted-eye UVs')
        pieces.append((p @ world[:3, :3].T + world[:3, 3])[idx.reshape(-1, 3)])
    tri = np.concatenate(pieces)
    areas = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    degenerate = int((areas < 1e-10).sum())  # Same square-metre threshold as verify.py
    if degenerate:
        errors.append(f'{name}: {degenerate} degenerate triangles')
    bounds = [tri.min(axis=(0, 1)).tolist(), tri.max(axis=(0, 1)).tolist()]
    return dict(name=name, mesh=node['mesh'], triangles=len(tri), degenerate=degenerate,
                bounds_m=bounds, uv_ranges=uv_ranges, collapsed_uv=collapsed, materials=sorted(slots), skin=skin), tri


def inspect(path):
    glb = GLB(Path(path))
    images, materials = surfaces(glb)
    meshes, errors, eye_data, eyes = [], [], {}, {}
    head, expects_pair = np.eye(3), False
    stocking = None
    for index, node, world, ancestors in instances(glb.doc):
        row, tri = mesh_geometry(glb, node, world, materials, errors)
        meshes.append(dict(row, node=index))
        name = row['name']
        if name == 'Head':
            head = world[:3, :3]
            expects_pair = 'drawing_ipd' in node.get('extras', {})
        elif name=='Legs' and 'stocking_cut_m' in node.get('extras',{}):
            stocking=stocking_geometry(tri,node['extras']['stocking_cut_m'],errors)
        elif name in DISCS + GLOBES:
            if name in eye_data:
                raise ValueError(f'Non-unique eye node: {name}')
            eye_data[name] = (tri, world, index, ancestors, node.get('extras', {}))
    if not meshes:
        raise ValueError('Default scene has no meshes')
    globes = any(name in eye_data for name in GLOBES) or (expects_pair and not eye_data)
    names = GLOBES if globes else DISCS
    if globes:
        for row in meshes:
            if (row['name'] or '').startswith(('Iris', 'Pupil', 'EyeLeft.', 'EyeRight.')):
                errors.append(f"{row['name']}: separate iris/pupil or duplicate on a whole-eye model")
    for name in names:
        if name not in eye_data:
            if eye_data or expects_pair:
                errors.append(f'Missing eye node: {name}')
            continue
        tri, world, _, ancestors, extra = eye_data[name]
        if globes:
            eyes[name] = sphere_geometry(tri, world, head, extra, name, errors)
        else:
            forward = head[:, 2] / np.linalg.norm(head[:, 2])
            eye = eyes[name] = eye_geometry(tri, world[:3, 3], forward)
            if eye['off_plane_triangles']:
                errors.append(f'{name}: {eye["off_plane_triangles"]} triangles outside the iris plane')
            if eye['axis_error_deg'] is None or eye['axis_error_deg'] > .1:
                errors.append(f'{name}: pivot-to-disc axis is not normal to the iris plane')
        if any(data[2] in ancestors for data in eye_data.values()):
            errors.append(f'{name}: inherits rotation from the other eye')
    spacing = {}
    if len(eyes) == 2:
        for key in ('pivot_m', 'centre_m', 'sphere_centre_m', 'pupil_m'):
            if not all(key in eye for eye in eyes.values()):
                continue
            spacing[key] = math.dist(eyes[names[0]][key], eyes[names[1]][key])
            if spacing[key] <= 1e-7:
                errors.append(f'Coincident eye {key}')
    boxes = np.array([m['bounds_m'] for m in meshes])
    bounds = [boxes[:, 0].min(axis=0).tolist(), boxes[:, 1].max(axis=0).tolist()]
    return dict(file=Path(path).name, mesh_instances=len(meshes), triangles=sum(m['triangles'] for m in meshes),
                degenerate=sum(m['degenerate'] for m in meshes), bounds_m=bounds, meshes=meshes,
                images=images, materials=materials, eyes=eyes, spacing_m=spacing, stocking=stocking, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.glb)
    except (ValueError, IndexError, KeyError, OSError, struct.error) as exc:
        parser.error(f'{args.glb}: {exc}')
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        if args.out.resolve() == args.glb.resolve():
            parser.error('Output cannot overwrite the model')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + '\n', encoding='utf-8')
        print(f"{report['mesh_instances']} mesh instances, {report['triangles']} tris, "
              f"{len(report['images'])} images, {len(report['errors'])} errors: {args.out}")
        for error in report['errors']:
            print(error)
    else:
        print(encoded)
    raise SystemExit(int(bool(report['errors'])))
