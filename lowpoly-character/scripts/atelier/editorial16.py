"""Midolan • three natural camera cuts on a single printed leaf.

SHOTS can be read directly in Blender; compose() runs under desktop Python.
There is no character retouch, per-axis fitting, or fabricated contact shadow.

python -B editorial16.py RAW_DIR cover.png
"""
from math import cos, pi, sin
from pathlib import Path


# Scene frame, yaw, pitch, centre, field width / height, and vertical pixels.
# The gesture is seen from 33 degrees to isolate the hand without hiding hair.
SHOTS = {
    'folio-portrait': (58, -5.5, -1., (-23., -10., 734.), 344., 344., 3168),
    'folio-step': (418, 34., 1., (-36., 61., 438.), 520., 960., 2880),
    'folio-sign': (303, 33., 5., (80., -126., 731.), 99., 99., 880),
}

PAGE = (3600, 2400)
APERTURE = (443, 1907, 303)
PAPER, INK, SILVER, WINE = '#f7f5f1', '#191820', '#b7b3b7', '#8d263f'
FONTS = Path('C:/Windows/Fonts')


def _star(g, x, y, a, b, fill):
    # An astroid echoes the four tapered arms of the iris light.
    g.polygon([(x+a*cos(i*pi/48)**3, y+b*sin(i*pi/48)**3) for i in range(96)], fill=fill)


def _paper():
    from PIL import Image, ImageDraw
    # Proof the silver rules at twice print resolution, before laying in the cuts.
    page = Image.new('RGB', (2*PAGE[0], 2*PAGE[1]), PAPER)
    g = ImageDraw.Draw(page)
    x, y, r = 2*2470, 2*1180, 2*1090
    g.ellipse((x-r, y-r, x+r, y+r), fill='#fffefb', outline=SILVER, width=6)
    g.arc((x-r-42, y-r-42, x+r+42, y+r+42), 194, 335, fill=SILVER, width=4)
    t = -2.41
    _star(g, x+r*cos(t), y+r*sin(t), 86, 138, WINE)
    x, y, r = (2*v for v in APERTURE)
    r += 48
    g.ellipse((x-r, y-r, x+r, y+r), outline=SILVER, width=6)
    _star(g, x+r*cos(.65), y+r*sin(.65), 47, 72, INK)
    g.line((600, 2404, 600, 2864), fill=SILVER, width=4)
    _star(g, 600, 2864, 34, 68, INK)
    return page.resize(PAGE, Image.Resampling.LANCZOS)


def _imprint(page):
    from PIL import ImageDraw, ImageFont
    g = ImageDraw.Draw(page)
    x = 300
    serif = FONTS/'NotoSerifSC-VF.ttf'
    name = ImageFont.truetype(str(serif), 204)
    name.set_variation_by_axes([480])
    series = ImageFont.truetype(str(serif), 40)
    series.set_variation_by_axes([510])
    latin = ImageFont.truetype(str(FONTS/'georgiai.ttf'), 82)
    for i, ch in enumerate('狱乐地铁'):
        g.text((x+(i-1.5)*64, 164), ch, font=series, fill=INK, anchor='mm')
    g.line((x-120, 229, x+120, 229), fill=SILVER, width=2)
    for i, ch in enumerate('米多岚'):
        g.text((x, 386+i*246), ch, font=name, fill=INK, anchor='mm')
    g.text((x, 1096), 'Midolan', font=latin, fill=WINE, anchor='mm')


def _window(page, image):
    from PIL import Image, ImageDraw
    # The circular aperture is part of the paper, not a mask painted on the model.
    x, y, r = APERTURE
    sheet = Image.new('RGB', image.size, '#eeecee')
    sheet.paste(image, (0, 0), image)
    mask = Image.new('L', (6*r, 6*r))
    ImageDraw.Draw(mask).ellipse((0, 0, 6*r-1, 6*r-1), fill=255)
    size = (2*r, 2*r)
    page.paste(sheet.resize(size, Image.Resampling.LANCZOS), (x-r, y-r),
               mask.resize(size, Image.Resampling.LANCZOS))


def _raw(folder, name):
    from PIL import Image
    *_, w, h, height = SHOTS[name]
    with Image.open(folder/(name+'.png')) as source:
        if source.mode != 'RGBA' or source.size != (round(height*w/h), height):
            raise ValueError(f'{name}: expected the original RGBA camera frame')
        bounds = source.getchannel('A').getbbox()
        if name == 'folio-sign':
            # The circular inset cuts the cuff and a peripheral wisp. The
            # fingertips in the middle, unlike those edges, must be whole.
            w=source.width
            fingers=source.getchannel('A').crop((w//4,0,3*w//4,w//2)).getbbox()
            if not fingers or fingers[1]<w//20:
                raise ValueError('Clipped fingers in the sign aperture')
        elif not bounds or not bounds[0] or not bounds[1]:
            raise ValueError(f'{name}: missing top or left clearance')
        if name == 'folio-step' and (bounds[2] == source.width or bounds[3] == source.height):
            raise ValueError(f'{name}: clipped full figure')
        return source.copy()


def compose(raw_dir, out):
    from PIL import Image
    folder = Path(raw_dir)
    page = _paper()
    for name, x in [('folio-portrait', 1200), ('folio-step', 450)]:
        src = _raw(folder, name)
        size = (round(src.width*PAGE[1]/src.height), PAGE[1])
        cut = src.resize(size, Image.Resampling.LANCZOS)
        page.paste(cut, (x, 0), cut)
    _window(page, _raw(folder, 'folio-sign'))
    _imprint(page)
    page.save(out, dpi=(300, 300))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compose(args.raw_dir, args.out)
