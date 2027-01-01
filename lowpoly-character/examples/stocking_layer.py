"""Read-only v016b foot calibration and a separate in-memory textile experiment.

A is the delivered opaque atlas. B borrows the OUTER silhouette only: synthetic
inset, assumed lining colour and one-sided fibre coverage. No body is inferred.
No GLB is written. Requires the JSON from sole_motion.py for stress poses.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sole_motion import LowerChain, UNIT
from sole_views import load, VIEWS, basis, label
from charbuild.delivery import pose, tracks
from charbuild.layers import coverage, inset, normals, separation
from charbuild.observatory import read, save
from charbuild.texels import sample_rgb
from charbuild.visibility import front_map

# Design assumptions for the optical swatch only, NOT recovered shell properties.
DEPTH = .05
TAU = .82
GRAZING = .22
BASE = [251, 238, 242]  # measured neck palette, not a sample from inside a stocking
FIBRE = [248, 247, 253]
U_LIMIT = .001


def normalized(n):
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def lin(c):
    s = np.asarray(c)/255.
    return np.where(s <= .04045, s/12.92, ((s+.055)/1.055)**2.4)


def srgb(rgb):
    s = np.clip(rgb, 0., 1.)
    return np.rint(255.*np.where(s <= .0031308, 12.92*s, 1.055*s**(1./2.4)-.055)).astype('uint8')


def ease(v, a, b):
    t = np.clip((v-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def pigment(xyz, n, rgb8):
    """Original *byte-space* paint gate below 71 U, not an alpha channel."""
    x, h, z = xyz.T
    a = abs(x)
    nx, ny, nz = n.T
    turn = ease(-.86*nz-.46*np.sign(x)*nx-.18*ny, .42, .59)*ease(h, 24., 53.)
    edge = ease(z+.43*(a-18.), 35., 42.)*ease(h, 14., 8.)
    sole = ease(ny, -.25, -.57)*ease(h, 11., 7.)
    cap = edge*ease(h, 2.5, 4.5)*ease(a, 31.5, 29.)
    base = [244., 240., 244.] + turn[:, None]*np.array([-9., -10., -7.])
    base += ([244., 237., 241.] - base)*edge[:, None]
    base += ([226., 220., 227.] - base)*sole[:, None]
    d = [197., 181., 190.] - base
    value = np.sum((rgb8-base)*d, 1) / np.sum(d*d, 1)
    return np.clip(value, 0., cap)


def before_cut(cage):
    p, tri, weights, targets, info = cage.parts[cage.key][0]
    v, first, ix = np.unique(p, axis=0, return_index=True, return_inverse=True)
    ix = ix.reshape(-1)
    v = v/UNIT
    if targets or any(not np.array_equal(a[first][ix], a) for a in weights):
        raise ValueError('Unmatched seam weights, or a morph not carried by the inset')
    f = ix[tri]
    t = f[v[f, 1].max(1) <= cage.cut+U_LIMIT]
    inner, dot = inset(v, f, DEPTH)
    parts = {cage.key: [cage.parts[cage.key][0], (inner[ix]*UNIT, tri, weights, targets, info)]}
    return first, ix, f, t, parts, dot


def sampled_layers(cage, motion):
    first, ix, f, t, parts, dot = before_cut(cage)
    counts = dict(faces=len(t), min_triangle_cosine=dot, offset_U=DEPTH, poses=[])
    cases = [(None, 0.)]
    if (motion['schema'] != 'sole-motion/1' or motion['unit_m'] != UNIT or
            motion['legs_vertices'] != len(cage.points)):
        raise ValueError('Use the sole_motion.py record from this same mesh')
    for name in ('Step', 'Walk', 'Run', 'Turn'):
        for side in 'LR':
            entry = motion['clips'][name]['feet'][side]['motion']
            for joint in ('Foot', 'Toe'):
                angle = entry[joint]['from_bind_deg']
                if angle['value'] > .001 and (name, angle['frame']) not in cases:
                    cases.append((name, angle['frame']))
    for name, frame in cases:
        channels = {}
        if name is not None:
            anim, = [a for a in cage.scene.source.doc['animations'] if a['name'] == name]
            channels = {k: v for k, v in tracks(cage.scene.source, anim, cage.scene.nodes,
                                                 cage.scene.defaults).items() if k[0] in cage.nodes}
        _, values = pose(cage.nodes, cage.scene.defaults, cage.skins, parts,
                         channels, frame / motion['frame_hz'])
        exterior, interior = [x[first]/UNIT for x in values[cage.key]]
        a, b, c = exterior[t].transpose(1, 0, 2)
        normal = normalized(np.cross(b-a, c-a))
        signed = np.einsum('fij,fj->fi', (exterior-interior)[t], normal)
        layer = separation(exterior, t, DEPTH, other=(interior, t))
        own = [separation(x, t, U_LIMIT) for x in (exterior, interior)]
        counts['poses'].append(dict(clip=name, frame=frame, separation=layer, nonadjacent=own,
                                    min_local_normal_step_U=float(signed.min()),
                                    clear=min(layer['bound'], signed.min()) > U_LIMIT
                                          and all(v['bound'] >= U_LIMIT for v in own)))
        if name is None:
            reference = interior[ix]
            shading = normals(exterior, f)[ix]
    return reference, shading, counts


def cast(view, t, size, scale, origin):
    ids, z = front_map(view, t, np.arange(1, len(t)+1), size, scale, origin, front_only=True)
    y, x = np.nonzero(ids)
    f = t[ids[y, x]-1]
    a, b, c = view[f, :2].transpose(1, 0, 2)
    point = (np.c_[x, y]-origin)/[scale, -scale]
    u, v, d = b-a, c-a, point-a
    def cross(m, n):
        return m[:, 0]*n[:, 1] - m[:, 1]*n[:, 0]
    den = cross(u, v)
    s, w = cross(d, v)/den, cross(u, d)/den
    weights = np.column_stack((1.-s-w, s, w))
    def sample(attribute):
        return np.einsum('ij,ijk->ik', weights, attribute[f])
    return (y, x), z, sample


def tape(p, t, normal, uv, atlas, sign, level):
    """Horizontal front tape; trace in the original atlas, never through a UV seam."""
    view = p*[sign, 1., 1.]
    tri = t[:, ::-1] if sign < 0 else t
    hits, _, sample = cast(view, tri, (1800, 1), 50., [0., level*50.])
    chart, pos = sample(uv), sample(p)
    ink = pigment(pos, normalized(sample(normal)), sample_rgb(atlas, chart, encoding='linear')*255.)
    data = np.c_[hits[1]/50., chart*atlas.shape[:2][::-1]-.5, ink]
    results = []
    for lo, hi in [(8, 15), (15, 21), (21, 25), (25, 30)]:
        region = data[(data[:, 0] >= lo) & (data[:, 0] < hi)]
        k = np.argmax(region[:, 3])
        peak = region[k, 3]
        left = np.flatnonzero(region[:k, 3] < peak*.5)
        right = np.flatnonzero(region[k:, 3] < peak*.5)
        if peak < .025 or not len(left) or not len(right):
            results.append(None)
            continue
        i, j = left[-1], k+right[0]
        def edge(r):
            a, b = region[r:r+2]
            return a+(b-a)*((peak*.5-a[3])/(b[3]-a[3]))
        band = np.vstack((edge(i), region[i+1:j], edge(j-1)))
        steps = np.linalg.norm(np.diff(band[:, 1:3], axis=0), axis=1)
        results.append(dict(abs_X_U=region[k, 0], peak=peak, width_U=band[-1, 0]-band[0, 0],
                            uv_path_px=steps.sum() if steps.max() < .33 else None))
    return results


def swatches(p, t, n, uv, atlas, inner, shaded, path):
    """Optical comparison at the same pixel centres. Ray-order check on two surfaces."""
    w, h, scale, ss = 498, 395, 4.2, 2
    image = Image.new('RGB', (60+w*3, 210+h*3), '#f4f4f3')
    draw = ImageDraw.Draw(image)
    label(draw, (18, 17), 'TEXTILE    /    ONE OUTER GEOMETRY', 27)
    label(draw, (18, 60), 'A   Original opaque atlas      B   Assumed inner carrier + white fibre coverage      C   Coverage map, not transmission', 20)
    for i, s in enumerate(['A     Stored base', 'B     Experiment only', 'C     Low teal / high violet']):
        label(draw, (16+i*(w+12), 101), s, 17)
    data = {}
    for j, number in enumerate([0, 1, 5]):
        name, *orient = VIEWS[number]
        axes = basis(*orient)
        scale2 = scale*ss
        size = (w*ss, h*ss)
        center = (np.array(size)-1.)/2 - (axes @ [0., 33., 12.])[:2]*[scale2, -scale2]
        hits, ext_z, sample = cast(p @ axes.T, t, size, scale2, center)
        _, int_z, _ = cast(inner @ axes.T, t, size, scale2, center)
        mask = np.isfinite(int_z[hits])
        fail = np.isfinite(int_z) & (int_z >= ext_z)
        chart = sample(uv)
        raw = sample_rgb(atlas, chart)
        ink = pigment(sample(p), normalized(sample(n)), sample_rgb(atlas, chart, encoding='linear')*255.)
        smooth = normalized(sample(shaded)) @ axes.T
        cosine = np.clip(smooth[:, 2], 0., 1.)
        alpha = coverage(cosine, TAU, grazing=GRAZING)
        white = lin(FIBRE) + ink[:, None]*(lin([203, 188, 204])-lin(FIBRE))
        under = np.where(mask[:, None], lin(BASE), lin([197, 209, 221]))
        blend = white*alpha[:, None] + under*(1.-alpha[:, None])
        guide = lin([39, 155, 161]) + ((alpha-.55)/.45)[:, None]*(lin([78, 48, 118])-lin([39, 155, 161]))
        key = .84+.16*np.clip(smooth @ normalized(np.array([-.35, .54, .76])), 0., 1.)
        for col, rgb in enumerate([raw*key[:, None], blend*key[:, None], guide]):
            pixels = np.full((size[1], size[0], 3), [197, 209, 221], dtype=np.uint8)
            pixels[hits] = srgb(rgb)
            frame = Image.fromarray(pixels).resize((w, h), Image.Resampling.BOX)
            loc = 16+col*(w+12), 133+j*(h+8)
            image.paste(frame, loc)
            label(draw, (loc[0]+10, loc[1]+8), name, 15)
        data[name] = dict(outer_samples=int(mask.size), both_samples=int(mask.sum()),
                          carrier_first_or_outside=int(fail.sum()), coverage_p05_p50_p95=np.quantile(alpha, [.05,.5,.95]))
    label(draw, (18, image.height-39), 'No edit to the GLB.  Layer B is a design study.  Same diffuse key and projection; the atlas is never alpha-blended again.', 17)
    image.save(path)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path)
    cli.add_argument('motion', type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    p, tri, n, uv, atlas, meta = load(args.model)
    cage = LowerChain(args.model)
    inner, shaded, result = sampled_layers(cage, read(args.motion))
    args.out.mkdir(parents=True, exist_ok=False)
    material = cage.scene.source.doc['materials']
    if len(material) != 1 or material[0].get('alphaMode', 'OPAQUE') != 'OPAQUE':
        raise ValueError('Expected the original opaque illustration')
    ink = {side: tape(p, tri, n, uv, atlas, sign, 6.) for side, sign in [('L', 1), ('R', -1)]}
    data = swatches(p, tri, n, uv, atlas, inner, shaded, args.out/'rays.png')
    passed = all(a['clear'] for a in result['poses']) and all(not r['carrier_first_or_outside'] for r in data.values())
    save(args.out/'layers.json', dict(schema='stocking-study/1', source='OPAQUE v016b', cut_U=meta['cut_Y_U'],
         tape=dict(height_U=6., step_U=.02, projected_pigment_FWHM=ink), trial=dict(
             assumption='One-sided optical coverage on observed exterior. Hypothetical inset and palette only.',
             limit='Discrete poses below the bind cut. No continuous sweep, open cut rim or shared-vertex self-test.',
             tau=TAU, grazing=GRAZING, lining_sRGB=BASE, fibre_sRGB=FIBRE, gap_tolerance_U=U_LIMIT,
             stress_poses=result, neutral_projection=data, passed=passed)))
    print(len(result['poses']), 'pose samples; positive spacing and ray ordering:', passed)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
