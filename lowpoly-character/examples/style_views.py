"""Registered neutral views of M/G/R and, with --glm, Z. No edits, motion or per-image fits.

Run beside style_pair.py with that program's measured JSON, not the names of
other subjects. The normalisers are different for face and full-length shots.
Use the pre-ink triangle data (not the outline) to measure actual geometry.
"""
import argparse
import base64
import io
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from style_pair import VIEWS, read, read_scene, save, section

HERE = Path(__file__).resolve().parent
LABEL = {'M': 'Midolan   /   v016b', 'G': 'Gen   /   as drawn', 'R': 'Yuji   /   Reen',
         'Z': 'GLM   /   v002b'}


def verify_source(src, spec):
    """Counts alone cannot distinguish cheek revisions or the GLM temple relief."""
    scene = read_scene(src)
    parts = scene.sample()[1]
    if spec['id'] == 'GLM-v002b':
        from glm_edition import verify_glm
        verify_glm(scene, parts)
        labels = ('head.Face',)
    else:
        labels = ('Head', 'Face')
    head, = [item for i, item in parts.items() if scene.nodes[i][0]['name'] in labels]
    p, t = head
    p = p/spec['unit_m'] - spec['eye_datum_U']
    if (len(parts) != spec['meshes'] or len(t) != spec['face_triangles']
            or sum(len(f) for _, f in parts.values()) != spec['triangles']):
        raise ValueError('Incorrect mesh edition')
    for row in spec['rows']:
        sec, _ = section(p, t, [0., 1., 0.], -row['q']*spec['lower_height_U'])
        x = sec[:, :, 0]
        if not np.allclose([x.min(), x.max()], row['bare_U'], atol=1.e-4, rtol=0.):
            raise ValueError('Mismatch in bare support at q=' + str(row['q']))


def gates(spec, *, wide=False):
    """Angles in degrees, x right/y up/z near. A fixed target per mode, in metres."""
    u = spec['unit_m']
    h = spec['lower_height_U']
    height = spec['cap_to_sole_U']
    origin = np.array(spec['eye_datum_U'])
    floor = height / spec['heads_with_cap'] - h - height
    for i, angles in enumerate(VIEWS):
        for mode in ('face', 'bare', 'full'):
            if mode == 'full':
                if i not in (0, 3, 4, 7, 8, 9):
                    continue
                center = origin + [0, floor + .55 * height, 0]
                # Z's tail reaches 312.45 U at -45 degrees, beyond the old
                # half-width of 295.87 U. Extend the whole set horizontally;
                # never shrink, recentre, or re-fit any individual view.
                width = 960 if wide or spec['id'] == 'GLM-v002b' else 864
                span, size = height * 1.22, [width, 1440]
            else:
                center = origin + [0, .65 * h, .10 * h]
                span, size = 4.15 * h, [1088, 1088]
            yield dict(mode=mode, name=f'{mode}-{i:02}', size=size, angles=angles,
                       center=(center * u).tolist(), span=span * u)


def compile_client():
    code = """const esbuild=require('esbuild'), fs=require('fs');
    const build=esbuild.buildSync({stdin:{contents:fs.readFileSync(0,'utf8'),resolveDir:process.cwd()},
                                 bundle:true,write:false,format:'iife',minify:true});
    process.stdout.write(build.outputFiles[0].text);"""
    return subprocess.run(['node', '-e', code], input=Path(__file__).with_suffix('.mjs').read_text('utf8'),
                          encoding='utf8', cwd=Path.cwd(), capture_output=True, check=True).stdout


def single(context, bundle, report, key, src, spec, dest, schedule):
    dest.mkdir()
    tab = context.new_page()
    record = report[key] = dict(shots=[])
    try:
        tab.on('request', lambda r: report['requests'].append(r.url.split(':', 1)[0])
               if r.url.startswith(('http:', 'https:')) else None)
        tab.on('pageerror', lambda e: report['errors'].append(str(e)))
        tab.on('console', lambda m: report['errors'].append(m.text) if m.type == 'error' else None)
        tab.set_content('<!doctype html><meta charset="UTF-8">')
        tab.add_script_tag(content=bundle)
        record['renderer'] = tab.evaluate('data=>loadStudy(data)', dict(
            bytes=base64.b64encode(src.read_bytes()).decode('ascii'), edition=key, count=spec['meshes']))
        for shot in schedule:
            obs = tab.evaluate('args=>studyFrame(args)', shot)
            content = base64.b64decode(obs.pop('png'), validate=True)
            with Image.open(io.BytesIO(content)) as im:
                box = im.getchannel('A').getbbox()
            record['shots'].append(dict(**shot, bounds=box, gl=obs))
            if obs['error'] or obs['size'] != shot['size'] or not box:
                raise ValueError('Missing geometry or invalid GL state: ' + shot['name'])
            if shot['mode'] == 'full' and (min(box[:2]) <= 0 or any(
                    extent >= limit for extent, limit in zip(box[2:], shot['size']))):
                raise ValueError('Full-length frame clips the subject: ' + shot['name'])
            (dest / (shot['name'] + '.png')).write_bytes(content)
    finally:
        tab.close()
        record['tab_closed'] = tab.is_closed() and not context.pages


def capture(paths, spec, dest, *, schedules=None):
    for key in paths:
        verify_source(paths[key], spec[key])
    bundle = compile_client()
    dest.mkdir(exist_ok=False, parents=True)
    report = dict(schema='registered-standards/1', errors=[], requests=[], units='metres',
                  projection='orthographic; Rz(-roll) Rx(pitch) Ry(yaw); x right, y up, z near',
                  pose='GLB neutral. M uses paper ink. Other editions use native embedded unlit strokes.',
                  scope='face and bare: same field and angle, crop to 4.15 lower faces. Full: 1.22 cap heights.')
    if schedules is not None:
        report['scope'] = 'Registered art windows from fixed measurements. No camera or aperture refit.'
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(offline=True)
            try:
                for key in paths:
                    sequence = gates(spec[key], wide='Z' in paths) if schedules is None else schedules[key]
                    single(context, bundle, report, key, paths[key], spec[key], dest / key, sequence)
            finally:
                context.close()
                report['closed'] = not browser.contexts
        finally:
            browser.close()
            report['disconnected'] = not browser.is_connected()
            save(dest / 'views.json', report)
    if (report['errors'] or report['requests'] or not report['closed'] or not report['disconnected']
            or not all(report[k]['tab_closed'] for k in paths)):
        raise ValueError('Review views.json')
    return report


def board(dest, name, cards, cell, keys='MGR'):
    """Contact sheet only. Source PNGs are the actual neutral WebGL frames."""
    w, h = cell
    out = Image.new('RGB', (len(keys) * (w + 16) + 16, 96 + (h + 54) * len(cards)), '#f6f5f2')
    draw = ImageDraw.Draw(out)
    big, small = ImageFont.load_default(size=26), ImageFont.load_default(size=18)
    for j, key in enumerate(keys):
        x = 16 + j * (w + 16)
        draw.text((x, 18), f'{key}    {LABEL[key]}', font=big, fill='#202534')
        draw.text((x, 54), 'NEUTRAL    /    ORTHOGRAPHIC', font=small, fill='#646c7b')
        for i, (mode, number) in enumerate(cards):
            y = 84 + i * (h + 54)
            angle = '  /  '.join('%+d' % a for a in VIEWS[number])
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill='#e3e6ed')
            draw.text((x, y + h + 9), mode.upper() + '     ' + angle, font=small, fill='#333746')
            with Image.open(dest / key / f'{mode}-{number:02}.png') as frame:
                src = frame.convert('RGBA')
            src.thumbnail((w, h), Image.Resampling.LANCZOS)
            out.paste(src, (x + (w - src.width)//2, y + (h - src.height)//2), src)
    out.save(dest / (name + '.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('midolan', 'gentian', 'reen', 'rulers'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--glm', type=Path, help='Add GLM v002b using the matching Z record')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    spec = read(args.rulers)
    paths = dict(M=args.midolan, G=args.gentian, R=args.reen)
    if args.glm:
        paths['Z'] = args.glm
    editions = dict(M='Midolan-v016b', G='Gen-as-drawn', R='Yuji-Reen', Z='GLM-v002b')
    if spec.get('schema') != 'style-rulers/1' or any(
            spec.get(k, {}).get('id') != editions[k] for k in paths):
        parser.error('Use matching style_pair.py measurements for ' + '/'.join(paths))
    report = capture(paths, spec, args.out)
    board(args.out, 'face', [('face', 0), ('bare', 0)], (570, 570), paths)
    board(args.out, 'turn', [('face', 3), ('bare', 3), ('face', 8), ('bare', 8)], (465, 465), paths)
    board(args.out, 'stand', [('full', 0)], (660 if args.glm else 594, 990), paths)
    board(args.out, 'volume', [('full', i) for i in (4, 7, 9)], (445 if args.glm else 400, 667), paths)
    print('Views, ' + '/'.join(paths) + ':', [len(report[k]['shots']) for k in paths])


if __name__ == '__main__':
    main()
