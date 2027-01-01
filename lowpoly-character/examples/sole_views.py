"""Same-ruler orthographic plates of the delivered Midolan v016b stocking mesh.

python -B sole_views.py MODEL.glb --out NEW_DIRECTORY

This is a read-only GLB viewport, not a footwear generator. Both plates use
the same exterior hits. No rig reset, mirror, per-foot fit or floor snap.
The cut is an existing ring; no invented lid covers its opening.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont

PAIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PAIR/'anime-character-drawing/scripts'),
                str(PAIR/'lowpoly-character/scripts')]
from charbuild.delivery import read_scene
from charbuild.visibility import front_map


UNIT = .002                    # metres per drawing unit in this edition
EPS = .001                     # U; only for contact labels and cut-ring inclusion
SCALE, SS = 5, 3               # px/U at native output; supersamples per axis
W, H = 116*SCALE, 104*SCALE
# The third axis points to the camera; each triad has positive determinant.
VIEWS = (
    ('Front', '+X', '+Y', '+Z'),
    ('Left profile', '-Z', '+Y', '+X'),
    ('Rear', '-X', '+Y', '-Z'),
    ('Top', '-X', '+Z', '+Y'),
    ('Right profile', '+Z', '+Y', '-X'),
    ('Bottom', '+X', '+Z', '-Y'),
)


def load(glb):
    scene = read_scene(glb)
    doc = scene.source.doc
    node_id, = [i for i in scene.parts if scene.nodes[i][0].get('name') == 'Legs']
    node = scene.nodes[node_id][0]
    cut = float(node['extras']['stocking_cut_m'])/UNIT
    p, faces = scene.sample()[1][node_id]
    p = p/UNIT
    prim, = doc['meshes'][node['mesh']]['primitives']
    attrs = prim['attributes']
    mat = doc['materials'][prim['material']]['pbrMetallicRoughness']
    tex = mat['baseColorTexture']
    image = doc['images'][doc['textures'][tex['index']]['source']]
    # This edition's atlas is opaque, directly indexed, with neutral modulation.
    if ('extensions' in tex or 'COLOR_0' in attrs or
            mat.get('baseColorFactor', [1.]*4) != [1.]*4):
        raise ValueError('Expected the unmodified v016b base-colour binding')
    with Image.open(BytesIO(scene.source.view(image['bufferView']))) as im:
        atlas = np.asarray(im.convert('RGB'))
    uv = scene.source.array(attrs['TEXCOORD_%d' % tex.get('texCoord', 0)])
    normals = scene.source.array(attrs['NORMAL'])
    bind = scene.source.array(attrs['POSITION'])/UNIT
    # Positions come from the posed scene. Only reuse the supplied smooth
    # normal field when the default skin really is in bind coordinates.
    if np.max(np.abs(bind-p)) > EPS:
        raise ValueError('The default pose differs from the original bind frame')
    tri = faces[p[faces,1].max(1) <= cut+EPS]
    used = np.unique(tri)
    if abs(p[used,1].max()-cut) > EPS:
        raise ValueError('Missing physical ring at the declared stocking cut')
    feet = {}
    for side, sign in [('L',1),('R',-1)]:
        q = p[used[p[used,0]*sign > 0]]
        feet[side] = dict(bounds_U=[q.min(0).tolist(),q.max(0).tolist()],
                          span_XYZ_U=np.ptp(q,axis=0).tolist(),
                          minimum_y_U=float(q[:,1].min()),
                          on_plane_vertices_U=q[abs(q[:,1]) <= EPS].tolist())
    meta = dict(node='Legs', pose='default, skinned world coordinates',
                metres_per_U=UNIT, plane_Y_U=0., epsilon_U=EPS, cut_Y_U=cut,
                feet=feet, triangles=len(tri), atlas=image.get('name'),
                atlas_size=[atlas.shape[1],atlas.shape[0]],
                pose_axes='X wearer left; Y up; Z forward. No alignment correction.',
                limits='Uncapped stocking envelope only. Plane ticks include UV splits; '
                       'neither projected ticks nor the bottom silhouette are contact area.',
                rendering='Linear-light bilinear base colour with 86% ambient + 14% diffuse key; '
                          'other material maps and silhouette shaders excluded. '
                          'Second plate: flat geometric normals and visible triangle edges.')
    return p, tri, normals, uv, atlas, meta


def basis(right, up, eye):
    return np.array([np.eye(3)['XYZ'.index(a[1])] * (1 if a[0]=='+' else -1)
                     for a in (right,up,eye)])


@njit
def _srgb(linear):
    x = min(1., max(0.,linear))
    y = 12.92*x if x<=.0031308 else 1.055*x**(1./2.4)-.055
    return int(y*255.+.5)


@njit
def _paint(owner, xy, tri, uv, soft, flat, pixels, lut):
    """Shade first-hit triangle IDs only. Screen barycentrics are affine."""
    h,w = owner.shape
    th,tw = pixels.shape[:2]
    paint = np.zeros((h,w,4),np.uint8)
    clay = np.zeros_like(paint)
    cut_samples = 0
    for j in range(h):
        for i in range(w):
            k = owner[j,i]-1
            if k < 0:
                continue
            a,b,c = tri[k]
            x,y = xy[a]
            dx,dy = xy[b,0]-x,xy[b,1]-y
            ex,ey = xy[c,0]-x,xy[c,1]-y
            det = dx*ey-dy*ex
            # The uncapped top exposes reverse faces through the truncated
            # shins. Hatch these rays instead of painting through the fabric.
            if det > 0.:
                cut_samples += 1
                tone = 198 if (i+j) % (7*SS) < SS else 228
                for m in range(3):
                    paint[j,i,m] = clay[j,i,m] = tone + 6*m
                paint[j,i,3] = clay[j,i,3] = 255
                continue
            v = ((i-x)*ey-(j-y)*ex)/det
            u = (dx*(j-y)-dy*(i-x))/det
            r = 1.-u-v
            px = (r*uv[a,0]+v*uv[b,0]+u*uv[c,0])*tw-.5
            py = (r*uv[a,1]+v*uv[b,1]+u*uv[c,1])*th-.5
            x0,y0 = int(np.floor(px)),int(np.floor(py))
            s,t = px-x0,py-y0
            x1,y1 = (x0+1)%tw,(y0+1)%th
            x0,y0 = x0%tw,y0%th
            key = .86 + .14*max(0., r*soft[a]+v*soft[b]+u*soft[c])
            # Barycentric distance to the nearest projected edge in output
            # pixels. This is a visibility overlay, not another mesh.
            dist = -det * min(r/np.hypot(ex-dx,ey-dy), v/np.hypot(ex,ey),
                              u/np.hypot(dx,dy))/SS
            wire = .54*max(0.,1.-dist/.72)
            light = .55+.45*max(0.,flat[k])
            for m in range(3):
                value = (1.-t)*((1.-s)*lut[pixels[y0,x0,m]]+s*lut[pixels[y0,x1,m]])
                value += t*((1.-s)*lut[pixels[y1,x0,m]]+s*lut[pixels[y1,x1,m]])
                paint[j,i,m] = _srgb(value*key)
                clay[j,i,m] = int((1.-wire)*light*(194+12*m)+wire*(28+21*m))
            paint[j,i,3] = clay[j,i,3] = 255
    return paint, clay, cut_samples


def viewport(p, tri, normals, uv, atlas, axes):
    # A shared world ruler. Centre the *window* between heel and toe rather
    # than following a vertex; zero height remains fixed in each elevation.
    origin = axes @ [0.,34.,12.]
    center = (np.array([W,H])-1.)/2 - origin[:2]*[SCALE,-SCALE]
    high = (center+.5)*SS-.5
    view = p @ axes.T
    owner, _ = front_map(view, tri, np.arange(1,len(tri)+1),
                         (W*SS,H*SS), SCALE*SS, high)
    a,b,c = view[tri].transpose(1,0,2)
    n = np.cross(b-a,c-a)
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    key = np.array([-.35,.54,.76])
    key /= np.linalg.norm(key)
    values = np.arange(256)/255.
    lut = np.where(values<=.04045,values/12.92,((values+.055)/1.055)**2.4)
    xy = view[:,:2]*[SCALE*SS,-SCALE*SS]+high
    rgb, bare, count = _paint(owner,xy,tri,uv,normals @ (axes.T @ key),n @ key,atlas,lut)
    frames = [Image.fromarray(x).resize((W,H),Image.Resampling.BOX) for x in (rgb,bare)]
    return frames,center,count

INK, SUB, ACCENT = '#173247', '#426478', '#a64b17'
MARGIN, STRIDE, ROW = 38, W+32, H+93


def label(draw, xy, s, size, color=INK, anchor='la'):
    draw.text(xy, s, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)


def sheet(name, legend, meta):
    paper = Image.new('RGB', (3*STRIDE+2*MARGIN-32,2*ROW+225), '#f8fafc')
    d = ImageDraw.Draw(paper)
    label(d,(MARGIN,25),'STOCKING ENVELOPE   /   '+name,33)
    label(d,(MARGIN,74),legend,20,SUB)
    label(d,(paper.width-MARGIN,27),'ORTHOGRAPHIC    /    1 U = 2 mm    /    5 px per U',19,INK,'ra')
    x,y = paper.width-MARGIN-20*SCALE,78
    label(d,(x-28,y-11),'20 U  /  40 mm',18,SUB,'ra')
    d.line((x,y,x+20*SCALE,y),INK,3)
    for n in range(0,21,5):
        d.line((x+n*SCALE,y-6,x+n*SCALE,y+6),INK,2)
    d.line((MARGIN,117,paper.width-MARGIN,117),'#9fb3bf',2)
    y = paper.height-82
    label(d,(MARGIN,y),f"Y = 0    /    Marks below datum: vertices within {EPS:g} U. "
          f"Hatching: open ring at Y = {meta['cut_Y_U']:g} U. "
          'Grid: 10 U. Both feet retained, no mirror or re-fit.',19,SUB)
    label(d,(MARGIN,y+34),'Raw minimum height:    ' + '       '.join(
          f'.{s}  {q["minimum_y_U"]:+.3g} U' for s,q in meta['feet'].items())
          + '       /       Silhouette and tick spacing are not a pressure map.',18,SUB)
    return paper


def tile(sheet, frame, loc, n, center, axes, meta):
    name,right,up,eye = VIEWS[n]
    x,y = loc
    head = ImageDraw.Draw(sheet)
    label(head,(x,y-42),f'{n+1:02d}   {name.upper()}',21)
    label(head,(x+W,y-39),f'from {eye}    right {right}    up {up}',17,SUB,'ra')
    panel = Image.new('RGB',(W,H),'#c8d7e0')
    d = ImageDraw.Draw(panel)
    cx,cy = center
    for i in np.arange(cx % (10*SCALE), W, 10*SCALE):
        d.line((i,0,i,H),'#d6e1e8')
    for j in np.arange(cy % (10*SCALE), H, 10*SCALE):
        d.line((0,j,W,j),'#d6e1e8')
    if up == '+Y':
        top = cy-meta['cut_Y_U']*SCALE
        for i in range(0,W,12):
            d.line((i,top,i+6,top),'#718a99')
        d.line((0,cy,W,cy),ACCENT,2)
        label(d,(13,cy+13),'Y = 0',16,ACCENT)
        for q in meta['feet'].values():
            for point in q['on_plane_vertices_U']:
                u = cx+SCALE*(axes[0] @ point)
                d.line((u,cy+5,u,cy+16),ACCENT,3)
    panel.paste(frame,(0,0),frame)
    if right[1]=='X':
        for s,sign in [('L',1),('R',-1)]:
            q = np.array(meta['feet'][s]['bounds_U']).mean(0)
            u = cx+SCALE*(axes[0] @ q)
            label(d,(u,H-29),'.'+s,17,SUB,'ma')
    sheet.paste(panel,loc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='Original Midolan v016b GLB')
    parser.add_argument('--out', type=Path, required=True, help='New directory for both plates and JSON')
    args = parser.parse_args()
    p,tri,normals,uv,atlas,meta = load(args.model)
    args.out.mkdir(exist_ok=False,parents=True)
    cards = (sheet('BASE COLOUR', 'A    /    Original atlas, soft diffuse key. Geometry and ground datum unchanged.',meta),
             sheet('MESH', 'B    /    Geometric normals and visible triangles only. Same hits and scale as plate A.',meta))
    meta.update(pixels_per_U=SCALE, samples_per_axis=SS, panel_size_px=[W,H],
                origin_convention='World zero in local panel pixel centres; first centre = (0,0).',
                views={})
    for n,(name,right,up,eye) in enumerate(VIEWS):
        axes = basis(right,up,eye)
        frames,center,count = viewport(p,tri,normals,uv,atlas,axes)
        loc = MARGIN+(n%3)*STRIDE, 188+(n//3)*ROW
        for board,frame in zip(cards,frames):
            tile(board,frame,loc,n,center,axes,meta)
        meta['views'][name] = dict(right=right, up=up, to_camera=eye,
                                   panel_xy_px=loc, origin_px=center.tolist(),
                                   hatched_subsamples=count)
    for board,path in zip(cards,['sole-atlas.png','sole-mesh.png']):
        board.save(args.out/path)
    (args.out/'sole-views.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"{meta['triangles']} triangles, two six-view plates: {args.out}")


if __name__ == '__main__':
    main()
