"""Draw the portable calibration sheets. No GLB, private art or network required."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER, INK, GREY, RULE = '#faf9f6', '#192838', '#4b5d70', '#d6dcdf'
TEAL, RUST, BLUE = '#0c716b', '#ad4937', '#354e90'
EDITIONS = {
    'M': ('Midolan-v016b', 'Midolan   /   v016b'),
    'G': ('Gen-as-drawn', 'Gen   /   as drawn'),
    'R': ('Yuji-Reen', 'Yuji   /   Reen'),
    'Z': ('GLM-v002b', 'GLM   /   v002b'),
}
COLUMN = 556


def columns(table):
    """Append GLM at the same scale; never compress or re-label a legacy sheet."""
    keys = 'MGRZ' if 'Z' in table else 'MGR'
    for key in keys:
        expected, _ = EDITIONS[key]
        if table[key]['id'] != expected:
            raise ValueError(f'{key}: expected {expected}; check the measurement edition')
    return keys


def page(title, note, w, h):
    img = Image.new('RGB', (w, h), PAPER)
    d = ImageDraw.Draw(img)
    def text(x, y, s, size=17, color=INK, anchor='la'):
        d.text((x, y), s, font=ImageFont.load_default(size=size), fill=color, anchor=anchor)
    text(46, 28, title, 33)
    text(46, 82, note, 19, GREY)
    d.line((46, 125, w-46, 125), INK, 2)
    return img, d, text


def mark(d, xy, color, radius=4):
    x, y = xy
    d.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


def faces(table):
    keys = columns(table)
    # GLM's cheek row q=.30 includes a patch outside the temple lock.
    # Report connected width as measured, without inventing symmetric edges.
    readings = [(0, 'q', 'Station', INK), (102, 'bare_H', 'W bare / H', BLUE),
                (257, 'visible_H', 'W framed / H', TEAL), (408, 'visible_fraction', 'D / W frame', INK)]
    stations = (0., .3, .5, .7)
    if 'Z' in keys:
        readings = [(0, 'q', 'Station', INK), (88, 'bare_H', 'W bare / H', BLUE),
                    (192, 'visible_H', 'W frame / H', TEAL), (301, 'connected_H', 'W linked / H', TEAL),
                    (414, 'visible_fraction', 'D / W frame', INK)]
        stations = (-.3, *stations)
    img, draw, text = page('01     /     FACE   +   VISIBLE WINDOW',
        'H = eye line to chin. Blue: bare support. Teal: outermost visible face. Red: eye corner and iris chord centre. No optical refit.',
        72 + COLUMN*len(keys), 1080)
    for j, k in enumerate(keys):
        model = table[k]
        left = 46 + COLUMN*j
        center = left + 242
        eye = 326
        scale = 173
        h = model['lower_height_U']
        text(left, 154, k+'    '+EDITIONS[k][1], 24)
        text(left, 202, 'H = %.3f U     D / H = %.3f     %.3f bare heads' % (
            h, model['spacing_chord_U']/h, model['heads_bare']), 17, GREY)
        def xy(x, y):
            return center+x*scale/h, eye-y*scale/h
        for q in (-.30, 0., .3, .5, .7, 1.):
            y = eye+q*scale
            draw.line((left+2, y, left+480, y), RULE, 2 if q == 0. else 1)
            text(left+482, y, '%+.1f' % q, 14, GREY, 'lm')
        draw.line((center, eye-.45*scale, center, eye+scale), RULE, 2)
        for side, index in [('R', 0), ('L', 1)]:
            for field, pen in [('bare_U', BLUE), ('framed_U', TEAL)]:
                p = [xy(v[field][index], -v['q']*h) for v in model['rows']]
                draw.line(p, pen, 3, joint='curve')
                for at in p:
                    mark(draw, at, pen, 2.6)
            for name in ('inner_U', 'chord_center_U', 'outer_U'):
                p = model['eyes'][side][name]
                mark(draw, xy(p[0], p[1]), RUST, 5 if name == 'chord_center_U' else 3.5)
        for x, _, title, _ in readings:
            text(left+x, 544, title, 16, GREY)
        for i, row in enumerate(r for r in model['rows'] if r['q'] in stations):
            for x, field, _, tint in readings:
                value = row[field]
                text(left+x, 582+i*31, '%.3f' % value if value is not None else '-', 18, tint)
        text(left, 740, 'EXPOSED GLOBE   /   FAR : NEAR', 20)
        for n, angle in enumerate((30, 45, 60, 90)):
            y = 792 + n*44
            text(left, y, '±%d°' % angle, 16, INK, 'lm')
            for sign, tint, dy, tx in ((-1, BLUE, -6, 335), (1, RUST, 6, 417)):
                key = '%+d,+0,+0' % (angle*sign)
                ratio = model['projections'][key]['first_hit']['far_near_globe']
                x = left+62
                draw.line((x, y+dy, x+234, y+dy), RULE, 1)
                draw.line((x, y+dy, x+234*ratio/.5, y+dy), tint, 5)
                text(left+tx, y, '%.3f' % ratio, 17, tint, 'lm')
    text(46, 990, 'Negative yaw in blue, positive in red. Spans from 640 px / D triangle ownership, not the eyelid drawing. Zero: far globe hidden.', 18, GREY)
    note = ('Frame: outermost visible face. Linked: stop at the first break outward from each eye column. A dash is unobserved. D is the iris chord-centre spacing.'
            if 'Z' in keys else
            'Upper visible widths include hair occlusion. Compare with rows[].connected_H when a lock splits the facial field. D is not a catchlight ruler.')
    text(46, 1022, note, 18, GREY)
    return img


def figures(table):
    keys = columns(table)
    img, draw, text = page('02     /     CLOTH   +   BODY STATIONS',
        '1,000 = ground to main hair cap, excluding ornaments. Character left and right are not screen labels. All bars are spans, not fitted anatomy.',
        72 + COLUMN*len(keys), 1170)
    for j, k in enumerate(keys):
        left = 46 + COLUMN*j
        data = table[k]['standing']
        text(left, 151, k+'    '+EDITIONS[k][1], 24)
        text(left, 198, 'Main cap    %.2f U      %.2f heads' % (
            table[k]['cap_to_sole_U'], table[k]['heads_with_cap']), 18, GREY)
        # Centre bars on an abstract ruler: widths and depths may be asymmetric
        # about the character's real centreline and may span several intervals.
        x = left+181
        y = lambda h: 892-.625*h
        for v in range(0, 1001, 100):
            draw.line((x-152, y(v), x+152, y(v)), RULE, 1)
            text(left, y(v), str(v), 14, GREY, 'lm')
        draw.line((x, y(0), x, y(1000)), GREY, 1)
        for height, width, depth, *_ in data['common']:
            for delta, value, color in [(-3, width, BLUE), (4, depth, TEAL)]:
                u = .625*value*.5
                draw.line((x-u, y(height)+delta, x+u, y(height)+delta), color, 4)
        for tag, key in [('Sleeve top', 'sleeve_cap_height'), ('Sleeve end', 'sleeve_low'),
                         ('Skirt low', 'skirt_low'), ('Coat low', 'coat_low'), ('Join', 'belt_or_join')]:
            val = data['named'][key][0] if key == 'belt_or_join' else data[key]
            if val is None:
                continue
            draw.line((x+138, y(val), x+159, y(val)), RUST, 2)
            text(x+165, y(val), '%s  %.1f' % (tag, val), 15, RUST, 'lm')
        for i, field in enumerate(('shoulder_panel','chest_panel','belt_or_join','hip_cloth')):
            h, w, z = data['named'][field][:3]
            text(left, 928+31*i, field.replace('_', ' '), 17, GREY)
            text(left+188, 928+31*i, 'at %5.1f' % h)
            text(left+307, 928+31*i, 'W %5.1f' % w, 17, BLUE)
            text(left+415, 928+31*i, 'Z %5.1f' % z, 17, TEAL)
        if 'Z' in keys:
            distal = data['L']
            visible = distal['hand_front']
            text(left, 1052, 'L hand, visible Y', 17, GREY)
            text(left+188, 1052, '%.1f' % visible if visible is not None else '-')
            text(left+307, 1052, 'L foot AP', 17, GREY)
            text(left+415, 1052, '%.2f' % distal['length'])
    text(46, 1088, 'Blue: full horizontal width, teal: full depth, shifted vertically by 3 / 4 px for reading. Values below each chart isolate the named part.', 18, GREY)
    note = ('L = wearer left. Hand: visible vertical union from the front, not wrist to fingertip. Foot: heel to toe in socks or shoes. Ear tips excluded from cap height.'
            if 'Z' in keys else
            'A sleeve does not locate a wrist, a boot is not a bare foot, and the visible coat may hide the skirt. Unknown stations stay empty.')
    text(46, 1120, note, 18, GREY)
    return img


def foot(data):
    img, draw, text = page('03     /     SOLE   +   FRONT RETURN',
        'M, wearer left. Same scale, +Z to the right. One stocking envelope. Sections every 2.5% of AP plus end probes. No split digits inferred.',
        1560, 1100)
    v = data['L']
    length = v['ap_length_U']
    rear = v['heel_XYZ_U'][2]
    scale = 10.
    at = lambda u: 68+scale*length*u
    def plan(point):
        return at((point[2]-rear)/length), 142+scale*point[0]
    def side(height):
        return 940-height*scale
    for z in np.arange(0., 1.01, .1):
        x = at(z)
        draw.line((x, 140, x, 947), RULE, 1)
        text(x, 960, '%d' % round(z*100), 15, GREY, 'ma')
    for height in (0, 10, 20, 30, 40):
        draw.line((at(0), side(height), at(1), side(height)), RULE if height else INK, 1)
        text(at(0)-8, side(height), str(height), 15, GREY, 'rm')
    for t, a, b, lo, hi, cut in v['transverse']:
        x = at(t)
        draw.line((x, 142+a*scale, x, 142+b*scale), '#cbd4df', 3)
        top = 40 if cut else min(hi, 40)
        draw.line((x, side(lo), x, side(top)), '#cbd4df', 3)
        mark(draw, (x, side(lo)), TEAL, 3)
        if not cut and hi <= 40:
            mark(draw, (x, side(hi)), BLUE, 3)
    for t, heights in zip(v['transverse'], v['plantar']['y_U']):
        for frac, height in zip(v['plantar']['medial_to_lateral'], heights):
            point = at(t[0]), 142+scale*(t[1]+frac*(t[2]-t[1]))
            weight = min(1., height/10.)
            tint = tuple(round(a+w*weight) for a, w in zip((7, 105, 101), (203, 116, 118)))
            mark(draw, point, tint, 3.7)
    stations = sorted(v['transverse'] + v['end_sections'])
    for k in (1, 2):
        line = [plan(v['heel_XYZ_U'])]+[(at(t[0]), 142+t[k]*scale) for t in stations]+[plan(v['toe_XYZ_U'])]
        draw.line(line, BLUE, 3)
    for i, p in enumerate(v['toe']['mark_XYZ_U']):
        mark(draw, plan(p), RUST if i%2 else TEAL, 4.5)
    for key, tint in [('ball', BLUE), ('low_heel', TEAL)]:
        a, b = [plan(p) for p in v[key]['span_XYZ_U']]
        draw.line((a, b), tint, 4)
    for p in (v['arch']['lowest_XYZ_U'], v['instep']['dorsal_XYZ_U']):
        mark(draw, (at((p[2]-rear)/length), side(p[1])), RUST, 5)
    x = 994
    text(x, 168, 'ENVELOPE   /   U', 23)
    for j, (key, value) in enumerate([('Heel to toe', length), ('Ball width', v['ball']['width_U']),
                                     ('Low heel', v['low_heel']['width_U']), ('Arch min peak', v['arch']['clearance_U']),
                                     ('Dorsal at 50%', v['instep']['height_above_ground_U']),
                                     ('Minimum ankle loop', v['ankle']['perimeter_U'])]):
        text(x, 218+j*39, key, 18, GREY)
        text(x+236, 218+j*39, '%6.3f' % value, 18, BLUE)
        text(x+358, 218+j*39, '%.4f L' % (value/length), 18, TEAL)
    text(x, 510, 'CROWN   /   TUCK', 23)
    for offset, title in zip((0, 145, 278, 397), ('Station q', 'Reach / L', 'Dip U', 'Paint U')):
        text(x+offset, 554, title, 17, GREY)
    for i, (q, p) in enumerate(zip(v['toe']['mark_q'], v['toe']['mark_XYZ_U'])):
        y = 596+i*38
        text(x, y, '%+.3f' % q, 18, RUST if i%2 else TEAL)
        text(x+145, y, '%.4f' % ((p[2]-rear)/length), 18)
        if i%2:
            text(x+278, y, '%.3f' % v['toe']['recess_Z_U'][i//2], 18, RUST)
            ink = data['pigment']['projected_pigment_FWHM']['L'][i//2]
            text(x+397, y, '%.3f' % ink['width_U'] if ink else '-', 18, GREY)
    text(46, 1010, 'Dots inside the plan: plantar Y, teal 0 to pale 10+ U, not pressure. Below: Y range clipped to 40 U. Red landmarks are not joints.', 18, GREY)
    text(46, 1048, 'Dip is a Z shortfall from the adjacent crown chord. Paint is front FWHM at Y = 6 U, a separate optical measurement, not toe spacing.', 18, GREY)
    return img


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--table', type=Path, default=Path(__file__).with_name('style-rulers.json'),
                     help='Merged style-rulers/1 table (M/G/R or M/G/R/Z); defaults to the bundled edition.')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    table = json.loads(args.table.read_text('utf-8-sig'))
    sheets = [('faces', faces(table)), ('figures', figures(table)), ('foot', foot(table['M']['stocking']))]
    args.out.mkdir(exist_ok=False, parents=True)
    for name, img in sheets:
        img.save(args.out/(name+'.png'))
