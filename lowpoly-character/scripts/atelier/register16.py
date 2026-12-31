"""Read the actual sheet, fit_plate14.VIEWS PNGs or their unscaled turnaround.

python -B register16.py plates --sheet input/sheet-midolan.jpg --before midolan_v015_views.png --out register.json

This is an image-space ruler, not a mesh measurement or a likeness score.
The photography is fixed. Do not fit each silhouette separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


VIEWS = ('anter', 'left', 'rear', 'right')
AXES = (272, 628, 1087, 1532)


class View:
    """Sheet-grid pixel centres, x increasing to the rear for either profile."""

    def __init__(self, pixels, index, axis=None):
        self.k = k = 1 if axis is not None else 2
        self.ink = pixels.shape[:2] == (1920,960)
        if index == 3:
            pixels = pixels[:, ::-1]
        h, w = pixels.shape[:2]
        self.rgb = pixels[:, :, :3]
        self.L = self.rgb @ np.array([.299, .587, .114], dtype=np.float32)
        if axis is not None:
            x0 = w - axis if index == 3 else axis
            # Near-white hair is close to JPEG paper. Use the ink boundaries.
            edge = self.L < 175
            self.visible = (np.maximum.accumulate(edge, axis=1)
                            & np.maximum.accumulate(edge[:, ::-1], axis=1)[:, ::-1])
        else:
            x0 = w / 2 - k * ((53 if self.ink else 56) if index in (1, 3) else 0)
            if pixels.shape[2] == 4:
                self.visible = edge = pixels[:, :, 3] >= 128
            else:
                # Published RGB: contour threshold calibrated against v014
                # RGBA, plus a lower paper threshold inside pale colours.
                delta = np.max(np.abs(self.rgb.astype(np.int16) - self.rgb[0, 0]), axis=2)
                edge = delta >= 60
                self.visible = delta >= 3
        self.x = (np.arange(w) + .5 - x0) / k
        self.z = (862 if axis is not None else (914 if self.ink else 866)) - (np.arange(h) + .5) / k
        self.edge = edge
        self.dark = self.visible & (self.L < 112)
        self.light = self.visible & (self.L > 150)

    def rows(self, lo, hi):
        return np.flatnonzero((self.z >= lo) & (self.z <= hi))

    def extent(self, mask, lo, hi, a=-200, b=250):
        """Inclusive projected limits x0, x1, z0, z1, snapped to pixel edges."""
        cols = (self.x >= a) & (self.x <= b)
        r = self.rows(lo, hi)
        j, i = np.nonzero(mask[r] & cols)
        if not len(i):
            raise ValueError(f'Empty landmark at x={a}..{b}, z={lo}..{hi}')
        e = .5 / self.k
        return (self.x[i.min()] - e, self.x[i.max()] + e,
                self.z[r[j.max()]] - e, self.z[r[j.min()]] + e)

    def band(self, lo, hi):
        left, right, *_ = self.extent(self.edge, lo, hi)
        return right - left

    def sample(self, a, b, lo, hi):
        # Fixed interior windows. A paper-colour mask would discard the
        # brightest strands and white stockings on the published RGB page.
        roi = ((self.z >= lo) & (self.z <= hi))[:, None] & ((self.x >= a) & (self.x <= b))
        rgb = np.rint(np.median(self.rgb[roi], axis=0)).astype(int)
        p10, p90 = np.rint(np.percentile(self.L[roi], [10, 90])).astype(int)
        return ['#%02x%02x%02x' % tuple(rgb), int(p10), int(p90)]


def load(source, sheet=False):
    cuts = []
    if source.is_dir():
        for i, name in enumerate(VIEWS):
            with Image.open(source / (name + '.png')) as im:
                if im.mode != 'RGBA' or im.size not in ((768, 1792),(960,1920)):
                    raise ValueError(f'{name}: need a 768 x 1792 or 960 x 1920 RGBA cut')
                cuts.append(View(np.asarray(im), i))
    else:
        with Image.open(source) as im:
            expected = ((1774,887),) if sheet else ((3160,2038),(3928,2166))
            if im.size not in expected:
                raise ValueError(f'{source}: expected {expected}')
            pixels = np.asarray(im.convert('RGB'))
        if sheet:
            for i, (a, b) in enumerate(((90, 450), (455, 860), (880, 1280), (1300, 1700))):
                cuts.append(View(pixels[:, a:b], i, AXES[i] - a))
        else:
            w,h=(pixels.shape[1]-88)//4,pixels.shape[0]-246
            for i in range(4):
                start = 44 + i * w
                cuts.append(View(pixels[126:126+h, start:start+w], i))
    return cuts


def runs(row, minimum, gap=0):
    """Merge narrow seams and reject isolated ink or edge antialiasing."""
    a, b = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2).T
    if len(a) and gap:
        breaks = a[1:] - b[:-1] > gap
        a, b = a[np.r_[True, breaks]], b[np.r_[breaks, True]]
    good = b - a >= minimum
    return a[good], b[good]


def sleeves(f, z):
    """Substantial dark runs, not the outline of a pale lock or its shadow."""
    samples = []
    for row in f.dark[f.rows(z - 2, z + 2)]:
        a, b = runs(row, 8 * f.k, 2 * f.k)
        if len(a):
            outer = (b[-1] - a[0]) / f.k
            opening = (a[-1] - b[0]) / f.k if len(a) > 1 else 0
            samples.append((outer, opening))
    if not samples:
        raise ValueError(f'No dark sleeve spans at {z}')
    return np.median(samples, axis=0)


def waist(f):
    x = (np.abs(f.x) >= 20) & (np.abs(f.x) <= 26)
    line = np.median(f.L[:, x], axis=1)
    upper = f.rows(565, 598)
    top = f.z[upper[line[upper] < 110][0]]
    r = f.rows(529, 551)
    # If the piping is not visible, do not infer a seam from a shading ramp.
    step = 3 * f.k
    contrast = line[r] - np.maximum(line[r - step], line[r + step])
    seam = f.z[r[contrast.argmax()]] if contrast.max() >= 14 else None
    gap = f.light[f.rows(567, 573)][:, (np.abs(f.x) >= 28) & (np.abs(f.x) <= 62)]
    return top, seam, np.median(gap.sum(axis=1)) / (2 * f.k)


def profile(p):
    """Read white cuff and free fingertips separately over the dark skirt."""
    wrist = p.rows(333, 442)
    light = p.light[wrist] & (p.x > -110) & (p.x < 14)
    spans = []
    for z, row in zip(p.z[wrist], light):
        a, b = runs(row, 2.5 * p.k)
        if len(a):
            spans.append((z, (b[-1] - a[0]) / p.k, (p.x[a[0]] + p.x[b[-1] - 1]) / 2))
    zs, widths, centres = np.array(spans).T
    widest = widths.max()
    # Broad cuff -> narrow glove: a projected proxy, not a wrist crease.
    release = zs[widths >= widest * .58].min()
    tip = zs.min()
    finger = (zs > 372) & (zs < 382)
    foot = p.extent(p.edge, -8, 45)
    return dict(chest_front_Y=p.extent(p.edge, 603, 623)[0],
                cuff_W=widest, glove_Y=np.median(centres[finger]),
                glove_W=np.median(widths[finger]), tip_Z=tip,
                free_glove_H=release - tip,
                rear_reach_Y=p.extent(p.edge, 350, 540)[1],
                foot_depth=foot[1] - foot[0])


def measure(views):
    f, l, back, r = views
    eye = f.dark[f.rows(725,740) if f.ink else f.rows(722,729)]
    eye_centres = [f.x[np.nonzero(eye & (s*f.x > 13) & (s*f.x < 31))[1]].mean()
                   for s in (-1, 1)]
    belt, seam, gap = waist(f)
    centre = f.dark[:, np.abs(f.x) < 25].sum(axis=1) >= 12*f.k
    hem = f.z[centre & (f.z > 223)].min()
    turn = np.mean([f.extent(f.dark, 230, 300, *side)[2]
                    for side in ((-111, -106), (106, 111))])
    outer, opening = sleeves(f, 612)
    result = dict(
        crown_Z=f.extent(f.edge, 783, 880, -22, 22)[3],
        horn_Z=f.extent(f.edge, 790, 908)[3],
        horn_W=f.band(786, 890), eye_dark_spacing=eye_centres[1] - eye_centres[0],
        sleeve_W612=outer, white_opening_W612=opening,
        sleeve_W570=sleeves(f, 570)[0], sleeve_W465=sleeves(f, 465)[0],
        light_gap_per_side_570=gap, belt_top_Z=belt, belt_piping_Z=seam,
        skirt_W310=f.band(307, 313), hem_Z=hem, hem_corner_lift=turn - hem,
        rear_hair_low_Z=back.extent(back.light, 266, 339, -56, 56)[2])
    for name, v in [('front', f), ('rear', back)]:
        for lo, hi in [(607, 645), (545, 601), (415, 472), (365, 405)]:
            result[f'{name}_hair_W{lo}_{hi}'] = v.band(lo, hi)
    for key, side in [('left', l), ('right', r)]:
        result.update({key + '_' + name: value for name, value in profile(side).items()})
    palette = dict(horn=f.sample(42, 52, 790, 805), jaw=f.sample(-7, 7, 699, 709),
                   shirt=f.sample(19, 26, 600, 623), sleeve=f.sample(46, 55, 602, 621),
                   skirt=f.sample(-74, 74, 292, 356), stocking=f.sample(18, 32, 110, 184),
                   rear_hair=back.sample(-52, 52, 390, 719),
                   side_hair=l.sample(92, 122, 426, 523))
    return {key: None if v is None else round(float(v), 1)
            for key, v in result.items()}, palette


def silhouette(plate, source, bands):
    """Actual alpha in source coordinates. No registration, stretch or edge fit."""
    with Image.open(source) as ref:
        a=np.asarray(ref.getchannel('A'))>127
    h,w=a.shape
    with Image.open(plate) as image:
        if image.size!=(3*w,3*h):
            raise ValueError(f'{plate}: expected three times the source size')
        b=np.asarray(image.getchannel('A')).reshape(h,3,w,3).mean((1,3))>127

    def box(mask):
        y,x=np.nonzero(mask)
        return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]

    def read(lo,hi):
        x,y=a[lo:hi],b[lo:hi]
        def contour(v):
            return np.stack((v.argmax(1),w-v[:,::-1].argmax(1)),axis=1)
        ix=x.any(1)&y.any(1)
        d=(contour(y)-contour(x))[ix]
        return dict(rows=[lo,hi],intersection_over_union=round(float((x&y).sum()/(x|y).sum()),4),
                    median_lr_px=np.median(d,axis=0).tolist(),mean_edge_px=round(float(np.abs(d).mean()),2))

    top,base=box(a)[1::2]
    cuts=(top,*bands,base)
    labels=('crown','chest','cuffs','skirt','shins')
    return dict(reference=box(a),actual=box(b),overall=read(0,h),
                bands={k:read(lo,hi) for k,lo,hi in zip(labels,cuts,cuts[1:])})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('current', type=Path)
    cli.add_argument('--sheet', type=Path, required=True, help='Original 1774 x 887 four-view drawing')
    cli.add_argument('--before', type=Path)
    cli.add_argument('--cels', nargs=2, type=Path, metavar=('I00','I04'),
                     help='Compare the tripled print cameras against the two original RGBA cels')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    files = [args.sheet] + ([args.before] if args.before else []) + [args.current]
    readings = [measure(load(path, i == 0)) for i, path in enumerate(files)]
    output = {
        'columns': [p.name for p in files],
        'units': 'Projected grids. Sheet X=u-272 (rear u-1087), Y=u-628 or 1532-u, Z=862-v. '
                 'Render: 2 px/grid. v014/15 Z418, profile Y56; v016 Z434, profile Y53. Pitch 4 deg, frame 1.',
        'limits': 'Allow 1-3 grids for drawing registration. Z*=Zc+(Z-Zc)cos(4)-q sin(4), '
                  'q is depth toward camera. Pitch alone can shift Z by 1.2+0.070|q| grids. '
                  'Widths are visible edges, not joints. Hair bands use maxima. White opening '
                  'reflects the corrected wrap. Free glove = below 58% of peak cuff width; '
                  'hem lift at |X|=106..111. No inference of hidden anatomy.',
        'grids': {k: [row[0][k] for row in readings] for k in readings[0][0]},
        'sRGB_median_Y10_Y90': {k: [row[1][k] for row in readings] for k in readings[0][1]},
    }
    if args.cels:
        output['silhouettes'] = {
            'units':'Native alpha > 127; compare the area-averaged 3x print without realignment. '
                    'Rows are half open; bands include all visible surfaces at their height. '
                    'IoU measures outline overlap, not style, anatomy or approval.',
            'I00':silhouette(args.current/'I00.png',args.cels[0],(408,513,663,835)),
            'I04':silhouette(args.current/'I04.png',args.cels[1],(341,518,741,1105))}
    args.out.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False) + '\n',
                        encoding='utf-8')


if __name__ == '__main__':
    main()
