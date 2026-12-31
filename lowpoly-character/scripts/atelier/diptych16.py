"""Two equal-scale leaves for the folded-sleeve poses, no image fitting.

python -B diptych16.py RAW_DIR spread.png
Supply hymme-I00.png and hymme-I04.png (1800 x 3600, transparent).
The optional -bust pair (1800 x 1560) makes spread_bust.png. With only
the bust pair, the close-up goes to spread.png. No reference art is read.
"""
from math import cos, hypot, pi, radians, sin, sqrt, tan
from pathlib import Path


def _target(yaw, pitch, across, high):
    """Place the world origin at the same paper height, even at opposite pitches."""
    a, b = radians(yaw), radians(pitch)
    return across/cos(a), 0., (high-across*tan(a)*sin(b))/cos(b)


# Pose key, yaw, pitch, target, field width, field height, vertical pixels.
# Only the lateral aim follows the different overhangs of the two hairstyles.
VIEWS = {'I00': (-4., 1.5, -18., -8.), 'I04': (-28., -4., 41., 17.)}
SHOTS = {}
for key, (yaw, pitch, body, head) in VIEWS.items():
    SHOTS['hymme-'+key] = (key, yaw, pitch, _target(yaw, pitch, body, 430.), 480., 960., 3600)
    SHOTS['hymme-'+key+'-bust'] = (key, yaw, pitch, _target(yaw, pitch, head, 731.), 360., 312., 1560)

FONTS = Path('C:/Windows/Fonts')
PAPER, SNOW, SILVER, INK, WINE = '#f7f5f1', '#fffefa', '#bdb9b5', '#181718', '#8d263f'


def _glint(page, x, y, a, b, ink):
    from PIL import Image, ImageDraw
    shape = Image.new('L', (4*a, 4*b))
    points = [(2*a*(1+cos(i*pi/48)**3), 2*b*(1+sin(i*pi/48)**3)) for i in range(96)]
    ImageDraw.Draw(shape).polygon(points, fill=255)
    mask = shape.resize((2*a, 2*b), Image.Resampling.LANCZOS)
    page.paste(ink, (x-a, y-b, x+a, y+b), mask)


def _leaves(close):
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    w, h, a, r, tilt, y = ((3960, 1560, 960, 1130, 22, 800) if close
                            else (4500, 3600, 1060, 1390, 74, 1790))
    x = w//2
    # Two slightly staggered orbits meet above and below the typeset name.
    # Supersample the unprinted stock only. The two renders are pasted at 1:1.
    stock = Image.new('L', (2*w, 2*h), 220)
    pen = ImageDraw.Draw(stock)
    centres = [(x+s*a, y+s*tilt) for s in (-1, 1)]
    for u, v in centres:
        pen.ellipse((2*(u-r), 2*(v-r), 2*(u+r), 2*(v+r)), fill=255)
    for (u, v), start in zip(centres, (221, 230)):
        pen.ellipse((2*(u-r), 2*(v-r), 2*(u+r), 2*(v+r)), outline=0, width=6)
        rr = r+19
        pen.arc((2*(u-rr), 2*(v-rr), 2*(u+rr), 2*(v+rr)), start, start+89, fill=0, width=5)
    page = ImageOps.colorize(stock.resize((w, h), Image.Resampling.LANCZOS),
                             black=SILVER, mid=PAPER, white=SNOW, midpoint=220)
    d = hypot(a, tilt)
    q = sqrt(r*r-d*d)/d
    for s, rx, ry, colour in [(-1, 44, 77, WINE), (1, 28, 45, INK)]:
        scale = .6 if close else 1.
        _glint(page, round(x-s*tilt*q), round(y+s*a*q), round(rx*scale), round(ry*scale), colour)

    def serif(pt):
        face = ImageFont.truetype(str(FONTS/'NotoSerifSC-VF.ttf'), pt)
        face.set_variation_by_axes([465])
        return face

    pen = ImageDraw.Draw(page)
    if not close:
        small = serif(39)
        for j, ch in enumerate('狱乐地铁'):
            pen.text((x+(j-1.5)*59, y-552), ch, font=small, fill=INK, anchor='mm')
    dy, step, pt = (240, 158, 125) if close else (340, 255, 211)
    face = serif(pt)
    for j, ch in enumerate('米多岚'):
        pen.text((x, y-dy+j*step), ch, font=face, fill=INK, anchor='mm')
    latin = ImageFont.truetype(str(FONTS/'georgiai.ttf'), round(pt*.46))
    pen.text((x, y-dy+2*step+round(pt*.92)), 'Midolan', font=latin, fill=WINE, anchor='mm')
    return page


def compose(raw_dir, out):
    """Each pair has its own leaf; no resizing, clipping, overlays or image filters."""
    from PIL import Image
    folder, out = Path(raw_dir), Path(out)
    spreads = []
    for close, suffix in ((False, ''), (True, '-bust')):
        pair = [folder/f'hymme-{key}{suffix}.png' for key in VIEWS]
        if not any(src.exists() for src in pair):
            continue
        for src in pair:
            with Image.open(src) as raw:
                if raw.mode != 'RGBA' or raw.size != (1800, 1560 if close else 3600):
                    raise ValueError(f'{src}: expected the untouched transparent camera frame')
                box = raw.getchannel('A').getbbox()
                if not box or not box[1]:
                    raise ValueError(f'{src}: missing figure or clipped crown')
                if not close and (not box[0] or box[2] == raw.width or box[3] == raw.height):
                    raise ValueError(f'{src}: full silhouette touches the camera edge')
        target = out.with_name(out.stem+'_bust'+out.suffix) if spreads else out
        spreads.append((close, pair, target))
    if not spreads:
        raise FileNotFoundError(f'{folder}: expected the I00 and I04 camera pair')
    for close, pair, target in spreads:
        page = _leaves(close)
        margin = 0 if close else 180
        for src, x in zip(pair, (margin, page.width-1800-margin)):
            with Image.open(src) as raw:
                page.paste(raw, (x, 0), raw)
        page.save(target, dpi=(300, 300))
    return [target for _, _, target in spreads]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compose(args.raw_dir, args.out)
