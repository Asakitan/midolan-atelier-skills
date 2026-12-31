"""Read back the v016 silver fringe and the two brows from the actual GLB.

python -B forehead16.py MODEL.glb --out MODEL_forehead.json
This checks the calibrated Idle portrait, not arbitrary characters or lighting.
"""
import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts/atelier'))
import hymme16
from master import BROW, M, spline
from motion_glb import Motion
from proportions import STANDING


@njit
def first_surface(query, points, tex, triangles, labels):
    """Nearest visible UV on each orthographic ray. The camera is at negative Y."""
    hit = np.zeros(len(query), np.uint8)
    uv = np.zeros((len(query), 2))
    depth = np.full(len(query), np.inf)
    x = query[:, 0].copy()  # sorted; only try rays in the projected triangle's span
    for face, (a, b, c) in enumerate(triangles):
        x0, y0, z0 = points[a]
        x1, y1, z1 = points[b]
        x2, y2, z2 = points[c]
        du, dv, ds, dt = x1-x0, z1-z0, x2-x0, z2-z0
        det = du*dt-dv*ds
        if abs(det) < 1.e-12:
            continue
        left = np.searchsorted(x, min(x0,x1,x2))
        right = np.searchsorted(x, max(x0,x1,x2), 'right')
        for j in range(left, right):
            p, q = x[j]-x0, query[j,2]-z0
            s, t = (p*dt-q*ds)/det, (q*du-p*dv)/det
            r = 1.-s-t
            y = r*y0+s*y1+t*y2
            if min(r,s,t) >= -1.e-9 and y < depth[j]:
                depth[j], hit[j] = y, labels[face]
                uv[j] = r*tex[a]+s*tex[b]+t*tex[c]
    return hit, uv


def read(path):
    m = Motion(path)
    points = m.vertices('Idle', 0.)
    # Trace the stroke in the paper's neutral coordinate system. The two
    # controls lie above and below it; the silhouette is not an image crop.
    u, _, z = hymme16.portrait(STANDING.sheet(M.band().project(spline(BROW,72)))).T
    half = np.linspace(u[0]+.1*hymme16.GAIN, u[-1]-.1*hymme16.GAIN, 512)
    x = np.r_[-half[::-1], half]
    centre = np.column_stack((x, np.zeros_like(x), np.interp(abs(x),u,z)))
    rays = np.stack([centre+[0.,0.,d*hymme16.GAIN] for d in (-.92,0.,.92)], axis=1)
    names = ['Bangs','Head'] + sorted(set(points)-{'Bangs','Head'})
    tex, triangles, labels = [], [], []
    offset = 0
    for code,name in enumerate(names,1):
        mesh = m.doc['nodes'][m.parts[name][0]]['mesh']
        for p in m.doc['meshes'][mesh]['primitives']:
            tex.append(m.glb.array(p['attributes']['TEXCOORD_0']))
        triangles.append(m.triangles[name]+offset)
        labels.append(np.full(len(m.triangles[name]),code,np.uint8))
        offset += len(points[name])
    hit, uv = first_surface(rays.reshape(-1,3), np.vstack([points[n] for n in names]),
                            np.vstack(tex), np.vstack(triangles), np.concatenate(labels))
    hit = hit.reshape(-1,3)
    # v016 uses a single embedded colour atlas. Sample in sRGB code values,
    # before lighting, display outlines, mipmapping or antialiasing.
    ref = m.doc['materials'][0]['pbrMetallicRoughness']['baseColorTexture']
    image = m.doc['images'][m.doc['textures'][ref['index']]['source']]
    with Image.open(BytesIO(m.glb.view(image['bufferView']))) as src:
        atlas = np.asarray(src.convert('RGB'))
    h, w = atlas.shape[:2]
    col, row = np.clip((uv*[w,h]).astype(int),0,[w-1,h-1]).T
    y = (atlas[row,col] @ np.array([.299,.587,.114])).reshape(-1,3)
    delta = .5*(y[:,0]+y[:,2])-y[:,1]
    results, errors = {}, []
    for side, mask in (('screen_left',x<0),('screen_right',x>0)):
        results[side] = {}
        for code, name in enumerate(names[:2],1):
            # Ignore crossings of an outline, a gap boundary or a dark fold.
            same = mask & (hit==code).all(1) & (y[:,0]>140.) & (y[:,2]>140.)
            traces = int((same & (delta>48.)).sum())
            n = int(same.sum())
            results[side][name] = dict(front_hits=int((mask & (hit[:,1]==code)).sum()),
                                       controls=n, dark_traces=traces,
                                       median_delta=round(float(np.median(delta[same])),2) if n else None)
            if not n:
                errors.append(f'{side}: no valid {name} controls')
            elif name=='Bangs' and traces:
                errors.append(f'{side}: dark stroke on the fringe, check the colour atlas')
            elif name=='Head' and traces*2<=n:
                errors.append(f'{side}: lost the visible brow in the gaps')
    return dict(frame='Idle + 0', rays=len(x), samples=results, errors=errors)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower()!='.json' or args.out.resolve()==args.glb.resolve():
        cli.error('Expected a separate JSON report')
    report = read(args.glb)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Forehead rays:', report['rays'], 'issues:', report['errors'])
    raise SystemExit(int(bool(report['errors'])))
