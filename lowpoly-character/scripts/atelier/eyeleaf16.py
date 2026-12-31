"""Matched eye, hair and front/back spreads from Idle and Peace exposures.

python -B eyeleaf16.py RAW_DIR eyeleaf.png
No retouching, mirroring, or frame-dependent tracking. Artwork is set at 1:1.
"""
from pathlib import Path
from math import sqrt


from diptych16 import FONTS, INK, PAPER, SILVER, SNOW, WINE, _glint


SIZE = (3200, 1800)
FOLD = 1184
BEATS = (302, 305, 306, 310, 312)


SHOTS = {
    # The user's two angles: standing paper and the last frame of the wink descent.
    'locks':(1,0.,3.5,(0.,23.,574.),574.,629.,1887),
    'curl':(306,3.,-4.,(0.,23.,574.),574.,629.,1887),
    'layers':(58,-5.5,-1.,(0.,58.,574.),574.,629.,1887),
    'cascade':(58,180.,0.,(0.,94.,574.),574.,629.,1887),
    'bfull':(31,0.,2.,(0.,-12.,755.),238.,222.,1273),
    'winkhead':(306,3.,-4.,(0.,-16.,745.),252.,204.,1239),
    **{f'lid-{f}-at0':(f,0.,0.,(0.,-43.,733.),116.,52.,416) for f in BEATS},
}


def title(page):
    from PIL import Image, ImageChops, ImageDraw, ImageFont
    # Two intersecting circles form the central paper aperture and the two stars.
    r, a = 765, 556
    dx, dy = 310, FOLD//2
    size = (2*dx, FOLD)
    large = tuple(2*v for v in size)
    stock = Image.new('RGB', large, SNOW)
    pen = ImageDraw.Draw(stock)
    cut = Image.new('L', large, 255)
    for side in (-1, 1):
        x = dx + side*a
        edge = tuple(2*v for v in (x-r, dy-r, x+r, dy+r))
        disc = Image.new('L', large)
        ImageDraw.Draw(disc).ellipse(edge, fill=255)
        cut = ImageChops.darker(cut, disc)
        pen.ellipse(edge, outline=SILVER, width=6)
    def smooth(im):
        return im.resize(size, Image.Resampling.LANCZOS)
    centre = SIZE[0]//2
    page.paste(smooth(stock), (centre-dx, 0), smooth(cut))
    d = round(sqrt(r*r-a*a))
    _glint(page, centre, dy-d, 22, 38, WINE)
    _glint(page, centre, dy+d, 14, 24, INK)
    def serif(pt):
        style = ImageFont.truetype(str(FONTS/'NotoSerifSC-VF.ttf'), pt)
        style.set_variation_by_axes([465])
        return style
    g = ImageDraw.Draw(page)
    for i, ch in enumerate('米多岚'):
        g.text((centre+50*(i-1), 338), ch, fill=INK, font=serif(35), anchor='mm')
    for i, ch in enumerate('眨眼'):
        g.text((centre, 490+i*174), ch, font=serif(144), fill=INK, anchor='mm')
    latin = ImageFont.truetype(str(FONTS/'georgiai.ttf'), 57)
    g.text((centre, 842), 'Midolan', font=latin, fill=WINE, anchor='mm')


def compose(master, out):
    from PIL import Image, ImageDraw
    master = Path(master)
    page = Image.new('RGB', SIZE, PAPER)
    spread = Image.new('RGB', (SIZE[0], FOLD), PAPER)
    for file, size, offset in [('bfull', (1365, 1273), (126, -89)),
                               ('winkhead', (1531, 1239), (1720, -55))]:
        with Image.open(master/(file+'.png')) as im:
            if im.mode != 'RGBA' or im.size != size:
                raise ValueError(f'Check the {file} portrait camera')
            spread.paste(im, offset, im)
    page.paste(spread)
    title(page)

    # The orbit bows with the lid. Only the paper is supersampled.
    u = SIZE[0]//2
    def level(x):
        return 1544 - 104*((x-u)/1240)**2
    centres = [u+(j-2)*620 for j in range(len(BEATS))]
    band = Image.new('RGB', (3*SIZE[0], 3*(SIZE[1]-FOLD)), PAPER)
    g = ImageDraw.Draw(band)
    g.line([(3*x, round(3*(level(x)-FOLD))) for x in range(360, 2841, 5)], fill=SILVER, width=9)
    for x in centres:
        v = round(level(x))-FOLD
        g.ellipse((3*(x-260),3*(v-196),3*(x+260),3*(v+196)), fill=PAPER, outline=SILVER, width=9)
    page.paste(band.resize((SIZE[0], SIZE[1]-FOLD), Image.Resampling.LANCZOS), (0, FOLD))

    # The same 496 x 368 print window for every instant. The eyelid moves, not the lens.
    w, h = 496, 368
    mask = Image.new('L', (3*w, 3*h))
    ImageDraw.Draw(mask).ellipse((0, 0, 3*w-1, 3*h-1), fill=255)
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    for x, frame in zip(centres, BEATS):
        v = round(level(x))
        with Image.open(master/f'lid-{frame}-at0.png') as eye:
            if eye.size != (928, 416) or eye.mode != 'RGBA':
                raise ValueError(f'Check the near-eye camera at {frame}')
            page.paste(eye.crop((424, 43, 920, 411)), (x-w//2, v-h//2), mask)
        if x != centres[0]:
            _glint(page, x-310, round(level(x-310)), 15, 25, WINE)
    page.save(out, dpi=(300, 300))


def hair(raw, out, shots=('locks','curl')):
    """Keep the two silhouette readings at equal physical scale and full alpha."""
    from PIL import Image, ImageDraw, ImageFont
    page = Image.new('RGB', (3600,1887), PAPER)
    # Two low-contrast arches start behind the shoulders. No mask cuts the tufts.
    g = ImageDraw.Draw(page)
    for at in (910,2690):
        g.ellipse((at-844,327,at+844,2015),fill=SNOW,outline='#dbd7d7',width=3)
    for name, x in zip(shots,(80,1810)):
        with Image.open(Path(raw)/(name+'.png')) as plate:
            if plate.mode!='RGBA' or plate.size!=(1722,1887):
                raise ValueError(f'Check {name} camera')
            left,top,right,_=plate.getchannel('A').getbbox()
            if not top or not left or right==plate.width:
                raise ValueError(f'The {name} silhouette meets the paper edge')
            page.paste(plate,(x,0),plate)
    face = ImageFont.truetype(str(FONTS/'NotoSerifSC-VF.ttf'),96)
    face.set_variation_by_axes([480])
    label = ImageFont.truetype(str(FONTS/'georgiai.ttf'),42)
    g.line((1800,228,1800,459),fill=SILVER,width=3)
    _glint(page,1800,215,19,34,WINE)
    for i,ch in enumerate('米多岚'):
        g.text((1800,559+128*i),ch,font=face,fill=INK,anchor='mm')
    g.text((1800,928),'Midolan',font=label,fill=WINE,anchor='mm')
    page.save(out,dpi=(300,300))


if __name__ == '__main__':
    import sys
    output=Path(sys.argv[2])
    compose(sys.argv[1], output)
    stem=output.stem.removesuffix('_eyes')
    hair(sys.argv[1], output.with_name(stem+'_hair.png'))
    hair(sys.argv[1], output.with_name(stem+'_layers.png'), ('layers','cascade'))
