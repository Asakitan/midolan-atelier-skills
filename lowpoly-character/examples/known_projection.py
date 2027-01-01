"""Independent projection control for the older Midolan GLB, NOT an art-fit test.

From the paired skills root (local Three.js/esbuild, Python Playwright + Chromium):
python -B lowpoly-character/examples/known_projection.py INPUT.glb --out NEW_DIRECTORY

The unlit viewport uses the embedded base colour, original depth and sidedness.
A second pass labels surfaces, never changing pose, geometry or draw order.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / key / 'scripts') for key in ('lowpoly-character', 'anime-character-drawing')]
from charbuild.delivery import read_scene
from charbuild.visibility import front_map
from charfit.camera import rotation


ANGLES = [(yaw, 0, 0) for yaw in (0, -45, 45, -60, 60, -90, 90)]
ANGLES += [(0, -20, 0), (0, 20, 0), (35, 13, -11)]
ROLES = ('Head', 'EyeLeft', 'EyeRight')
LIMITS = dict(min_iou=.98, max_p95_px=2., alpha_min=128)


def write(path, data):
    with path.open('x', encoding='utf8') as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write('\n')


def prepare(path):
    scene = read_scene(path)
    _, parts = scene.sample()  # glTF defaults, never a clip's first sample
    doc = scene.source.doc
    materials = doc['materials']
    if (len(materials) != 1 or not materials[0].get('doubleSided')
            or materials[0].get('alphaMode', 'OPAQUE') != 'OPAQUE'
            or 'baseColorTexture' not in materials[0]['pbrMetallicRoughness']):
        raise ValueError('Control requires the original opaque double-sided atlas material')
    names = [scene.nodes[i][0]['name'] for i in parts]
    if any(names.count(name) != 1 for name in ROLES):
        raise ValueError('Expected one mesh per legacy head and eye label')
    offsets = np.cumsum([0] + [len(v) for v, _ in parts.values()])
    points = np.vstack([v for v, _ in parts.values()])
    faces = np.vstack([f + offsets[i] for i, (_, f) in enumerate(parts.values())])
    tags = np.repeat([ROLES.index(name) + 2 if name in ROLES else 1 for name in names],
                     [len(f) for _, f in parts.values()])
    # Two bind boxes and only two fixed gates. Both contain the entire scene;
    # the head view crops the viewport, never the triangle or occluder list.
    skull = list(parts.values())[names.index('Head')][0]
    shots = []
    for key, vertices, size, padding in (
            ('full', points, [1280, 1792], 1.12), ('head', skull, [2048, 1728], 1.80)):
        center = .5 * (vertices.max(0) + vertices.min(0))
        span = float(padding * np.ptp(vertices[:, 1]))
        for j, angles in enumerate(ANGLES):
            shots.append(dict(name=f'{key}-{j:02d}', gate=key, angles=angles, size=size,
                              center_m=center.tolist(), height_m=span))
    gates = dict(angles='degrees: yaw, pitch, roll. World to camera Rz(-roll) Rx(pitch) Ry(yaw).',
                 axes='+X right, +Y up, +Z near. Pixel (0,0) is the top-left centre.',
                 pose='default skin and morph weights, no animation', limits=LIMITS,
                 aabb_m=[points.min(0).tolist(), points.max(0).tolist()],
                 camera_distance_m=float(2 * np.linalg.norm(np.ptp(points, axis=0))),
                 mesh_count=len(parts), triangles=len(faces), shots=shots)
    return gates, (points, faces, tags)


# Bundled in memory from locally installed dependencies. No source conversion,
# external assets, web server, animation mixer or camera fitting in the browser.
CLIENT = """
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
window.setup = async ({data, roles, msaa}) => {
  const renderer = new T.WebGLRenderer({alpha:true, antialias:msaa, preserveDrawingBuffer:true});
  const gl = renderer.getContext(), debug = gl.getExtension('WEBGL_debug_renderer_info');
  document.body.appendChild(renderer.domElement);
  const manager = new T.LoadingManager();
  manager.setURLModifier(url => {
    if (!url.startsWith('blob:') && !url.startsWith('data:')) throw Error('External resource');
    return url;
  });
  const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
  const {scene,parser} = await new GLTFLoader(manager).parseAsync(bytes.buffer, '');
  const camera = new T.OrthographicCamera(), meshes = [], geometry = new Set();
  const label = new T.MeshBasicMaterial({side:T.DoubleSide, vertexColors:true});
  const identity = {};
  let beauty;
  scene.traverse(o => {
    if (!o.isMesh) return;
    const m = o.material;
    if (!m.map || m.side!==T.DoubleSide || m.transparent || !m.depthWrite || !m.depthTest ||
        m.alphaTest || m.vertexColors || geometry.has(o.geometry)) throw Error('Unsupported surface');
    if (!beauty) beauty = new T.MeshBasicMaterial({map:m.map, color:m.color, side:m.side});
    if (beauty.map!==m.map || !beauty.color.equals(m.color)) throw Error('Expected one atlas');
    geometry.add(o.geometry);
    const rgb = new Float32Array(o.geometry.attributes.position.count * 3);
    // Runtime names may be uniquified against an armature bone. Preserve
    // the original node identity even if that changes a display label.
    const id = parser.associations.get(o).nodes;
    const original = parser.json.nodes[id].name;
    const channel = roles.indexOf(original);
    if (channel >= 0) {
      identity[original]={node:id, runtime:o.name};
      for (let i=channel; i<rgb.length; i+=3) rgb[i]=1;
    }
    o.geometry.setAttribute('color', new T.BufferAttribute(rgb, 3));
    o.frustumCulled=false;
    meshes.push(o);
  });
  if (Object.keys(identity).length!==roles.length) throw Error('Unmapped label');
  window.shot = ({gate, distance, ids}) => {
    const {angles, size, center_m, height_m} = gate;
    const [w,h]=size, [y,p,r]=angles.map(a=>a*Math.PI/180);
    if (renderer.domElement.width!==w || renderer.domElement.height!==h) renderer.setSize(w,h);
    const half=height_m/2;
    Object.assign(camera,{left:-half*w/h,right:half*w/h,bottom:-half,top:half,near:0,far:2*distance});
    camera.quaternion.setFromEuler(new T.Euler(p,y,-r,'ZXY')).invert();
    camera.position.set(0,0,distance).applyQuaternion(camera.quaternion).add(new T.Vector3(...center_m));
    camera.updateProjectionMatrix();
    for (const mesh of meshes) mesh.material=ids?label:beauty;
    renderer.setClearColor(0,ids?1:0);
    renderer.render(scene,camera);
    return {size:[gl.drawingBufferWidth,gl.drawingBufferHeight], error:gl.getError(),
            triangles:renderer.info.render.triangles, calls:renderer.info.render.calls};
  };
  return {three:T.REVISION, identity, meshes:meshes.map(o=>o.name),
          renderer:gl.getParameter(debug?debug.UNMASKED_RENDERER_WEBGL:gl.RENDERER),
          gl:gl.getParameter(gl.VERSION), msaa:gl.getParameter(gl.SAMPLES),
          attributes:gl.getContextAttributes()};
};
"""


def capture(path, gates, out, msaa):
    bundle = subprocess.run(
        ['node', '-e', """const fs=require('node:fs');
        const build=require('esbuild').buildSync;
        const js=build({stdin:{contents:fs.readFileSync(0,'utf8'), resolveDir:process.cwd()},
                        bundle:true, format:'iife', minify:true, write:false});
        process.stdout.write(js.outputFiles[0].text);"""],
        input=CLIENT, cwd=Path.cwd(), capture_output=True, encoding='utf8', check=True).stdout
    status = dict(offline=True, requests=[], errors=[], shots=[])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            status['chromium'] = browser.version
            context = browser.new_context(offline=True, device_scale_factor=1)
            try:
                page = context.new_page()
                try:
                    page.on('request', lambda r: status['requests'].append(r.url.split(':')[0])
                            if r.url.startswith(('https:', 'http:')) else None)
                    page.on('pageerror', lambda e: status['errors'].append(str(e)))
                    page.on('console', lambda m: status['errors'].append(m.text) if m.type == 'error' else None)
                    page.set_content('<!doctype html><style>body{margin:0}canvas{display:block}</style>')
                    page.add_script_tag(content=bundle)
                    status['webgl'] = page.evaluate('args=>setup(args)', dict(
                        data=base64.b64encode(path.read_bytes()).decode('ascii'), roles=ROLES, msaa=msaa))
                    info = status['webgl']
                    if (info['attributes']['antialias'] != msaa or (info['msaa'] >= 2) != msaa
                            or len(info['meshes']) != gates['mesh_count']):
                        raise ValueError('Review antialiasing or scene membership')
                    for shot in gates['shots']:
                        w, h = shot['size']
                        if page.viewport_size != dict(width=w, height=h):
                            page.set_viewport_size(dict(width=w, height=h))
                        for folder in ('viewport', 'ids'):
                            state = page.evaluate('args=>window.shot(args)', dict(
                                gate=shot, distance=gates['camera_distance_m'], ids=folder == 'ids'))
                            status['shots'].append(dict(name=shot['name'], pass_name=folder, **state))
                            if (state['error'] or state['size'] != shot['size']
                                    or state['triangles'] != gates['triangles']):
                                raise ValueError('Unexpected WebGL frame: ' + shot['name'])
                            page.screenshot(path=out / folder / (shot['name'] + '.png'), omit_background=True)
                finally:
                    page.close()
                    status['tab_closed'] = page.is_closed() and not context.pages
            finally:
                context.close()
                status['context_closed'] = not browser.contexts
        finally:
            browser.close()
            status['disconnected'] = not browser.is_connected()
            write(out / 'browser.json', status)
    if (status['requests'] or status['errors']
            or not all(status[k] for k in ('tab_closed', 'context_closed', 'disconnected'))):
        raise ValueError('Check browser.json')
    return status


def compare(view, software):
    """Both directions use the same 8-connected inner edge at pixel centres."""
    a, b = int(view.sum()), int(software.sum())
    result = dict(view_pixels=a, software_pixels=b)
    if not a or not b:
        return dict(**result, status='empty_both' if a == b else 'missing_one')

    def edge(mask):
        # A crop edge is not itself a silhouette. Keep every true in-window
        # transition; the complete in-window sets still enter the area test.
        interior = binary_erosion(mask, np.ones((3, 3), bool), border_value=1)
        return np.argwhere(mask & ~interior)[:, ::-1]

    def directed(src, dst):
        distance = cKDTree(dst).query(src)[0]
        return dict(samples=len(src), p95_px=float(np.percentile(distance, 95)),
                    peak_px=float(distance.max()), worst_xy=src[distance.argmax()].tolist())

    x, y = edge(view), edge(software)
    if not len(x) or not len(y):
        return dict(**result, status='no_boundary')
    intersection = int((view & software).sum())
    return dict(**result, status='measured', iou=intersection / (a + b - intersection),
                view_to_software=directed(x, y), software_to_view=directed(y, x))


def passes(m):
    return (m['status'] == 'measured' and m['iou'] >= LIMITS['min_iou']
            and max(m[k]['p95_px'] for k in ('view_to_software', 'software_to_view'))
            <= LIMITS['max_p95_px'])


def evaluate(shot, mesh, out):
    """Orthographic projection on the independent, skin-evaluated glTF scene."""
    vertices, faces, tags = mesh
    file = shot['name'] + '.png'
    p = (vertices - shot['center_m']) @ rotation(*shot['angles']).T
    w, h = shot['size']
    scale = h / shot['height_m']
    owner, _ = front_map(p, faces, tags, (w, h), scale, front_only=False)
    palette = [240, 240, 241, 59, 66, 89, 249, 199, 168, 28, 157, 163, 219, 64, 115]
    im = Image.fromarray(owner.astype(np.uint8))
    im.putpalette(palette)
    im.save(out / 'software' / file)
    with Image.open(out / 'viewport' / file) as color, Image.open(out / 'ids' / file) as ids:
        if color.size != (w, h) or ids.size != color.size or 'A' not in color.getbands():
            raise ValueError('Native size or viewport transparency missing: ' + file)
        alpha = np.asarray(color.getchannel('A')) >= LIMITS['alpha_min']
        labels = np.asarray(ids.convert('RGB')) >= LIMITS['alpha_min']
    measured = dict(silhouette=compare(alpha, owner != 0))
    for j, name in enumerate(ROLES):
        measured[name] = compare(labels[:, :, j], owner == j + 2)
    # Also require the actual visible Head ID, not only the close-up's hair.
    failures = [k for k in ('silhouette', 'Head') if not passes(measured[k])]
    if shot['gate'] == 'full' and (alpha[[0, -1]].any() or alpha[:, [0, -1]].any()
                                  or owner[[0, -1]].any() or owner[:, [0, -1]].any()):
        failures.append('full_frame_crop')
    return dict(name=shot['name'], angles=shot['angles'], px_per_m=scale,
                masks=measured, failures=failures)


def board(out, results):
    """Selected native viewport pairs; never use these thumbnails for scoring."""
    selection = (0, 3, 6, 7, 9)
    sheet = Image.new('RGB', (1120, 98 + len(selection) * 258), '#f0f0f1')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=19)
    text = ImageFont.load_default(size=15)
    draw.text((16, 12), 'Legacy bind   /   actual unlit viewport vs independent triangle IDs',
              font=title, fill='#292842')
    draw.text((16, 42), 'Head: peach. EyeLeft / EyeRight: teal / rose. Other meshes: slate. '
              'Scores at original resolution; not a reference drawing.', font=text, fill='#46475a')
    for i, key in enumerate(selection):
        y = 80 + i * 258
        for gate, x, width in (('full', 16, 208), ('head', 464, 316)):
            name = f'{gate}-{key:02d}'
            row = results[name]
            m = row['masks']['silhouette']
            score = f"IoU {m['iou']:.5f}" if 'iou' in m else m['status']
            draw.text((x, y), f"{gate}  /  {row['angles']}  /  {score}", font=text, fill='#323645')
            for j, folder in enumerate(('viewport', 'software')):
                with Image.open(out / folder / (name + '.png')) as src:
                    image = src.convert('RGBA')
                image.thumbnail((width, 220), Image.Resampling.LANCZOS)
                at = (x + width * j + (width - image.width) // 2, y + 25)
                sheet.paste(image, at, image)
    sheet.save(out / 'board.png')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--sample-center', action='store_true',
                     help='Compare single-sample GPU to single-sample CPU, not MSAA to CPU')
    args = cli.parse_args()
    gates, mesh = prepare(args.glb)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for sub in ('viewport', 'ids', 'software'):
        (out / sub).mkdir()
    msaa = not args.sample_center
    gates['sample'] = 'MSAA' if msaa else 'single'
    write(out / 'gates.json', gates)
    run = capture(args.glb, gates, out, msaa)
    rows = {s['name']: evaluate(s, mesh, out) for s in gates['shots']}
    failures = {name: row['failures'] for name, row in rows.items() if row['failures']}
    report = dict(schema='known-projection/1', source=args.glb.name, limits=LIMITS,
                  renderer=run['webgl'], chromium=run['chromium'], closed=run['disconnected'],
                  notes=[
                      'Older project mesh. This tests projection and visibility, not fit to an original drawing.',
                      f"Viewport: unlit embedded base colour, {gates['sample']}, alpha >= 128, no clip playback.",
                      'Both: original opaque double-sided triangles, nearest depth. No generated outlines.',
                      'ID pass channels R/G/B: Head, EyeLeft, EyeRight. Threshold >= 128 on opaque black.',
                      'CPU labels 0 background, 1 other, 2 Head, 3 EyeLeft, 4 EyeRight. Pixel-centre samples.',
                      'Each full and close gate requires both whole-mask and visible Head thresholds.',
                      'Eye IDs are supplementary visible geometry only, not pigment recognition. No score on empty ranges.',
                      'P95: inner eight-neighbour boundary in the window; Euclidean distances in native pixels.'
                  ], results=rows, failures=failures)
    write(out / 'report.json', report)
    board(out, rows)
    print(len(rows), 'fixed gates; failures:', failures)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
