"""Printed stationery for the two live apertures; v016 framing, original 60 Hz cues.

Recompose the two original PNGs and foot records under desktop Python with:
python -B motion_reel.py compose16 KEY_DIR
"""
from functools import partial
from math import cos, sin

from editorial16 import FONTS, INK, PAPER, SILVER, WINE, _star
from light15 import H, W
from glass16 import shot
import theatre15
from theatre15 import overlay as _overlay

VERBS = ('静候', '挥手', '比耶', '致意', '漫步', '奔跑', '转身', '拢手', '侧首')

# Two three-second photographic orbits. The seven original 120-frame
# actions still play at one-to-one speed; no repeated frame at their joins.
RATE,FACTOR=theatre15.RATE,theatre15.FACTOR
COVER=3*RATE*FACTOR
ORDER=(7,8,*theatre15.ORDER)
COUNT=theatre15.COUNT+2*COVER


def cue(j):
    if j<2*COVER:
        return 7+j//COVER,(j%COVER)/FACTOR
    return theatre15.cue(j-2*COVER)


# Preserve the real stride marks, contact shadows and bounds checks.
overlay = partial(_overlay, take=shot, clock=cue, chapters=False, inlay=((151, 147, 154), (236, 235, 234)))


def stationery(i):
    from PIL import Image, ImageDraw, ImageFont

    # A fixed arc passes through the gutter, not through the left silhouette.
    page = Image.new('RGB', (2*W, 2*H), PAPER)
    g = ImageDraw.Draw(page)
    x, y, r = 2*1516, 2*645, 2*764
    g.ellipse((x-r, y-r, x+r, y+r), fill='#fffefa', outline='#cecbd1', width=3)
    g.arc((x-r-26, y-r-26, x+r+26, y+r+26), 158, 252, fill='#cecbd1', width=2)
    # Clear of the raised palm and of the swept hair in the lower-body cut.
    t = 3.335
    _star(g, x+r*cos(t), y+r*sin(t), 32, 54, WINE)

    def serif(weight):
        f = ImageFont.truetype(str(FONTS/'NotoSerifSC-VF.ttf'), 88)
        f.set_variation_by_axes([weight])
        return f

    g.text((206, 104), '米多岚', font=serif(515), anchor='mm', fill=INK)
    latin = ImageFont.truetype(str(FONTS/'georgiai.ttf'), 54)
    g.text((206, 198), 'Midolan', font=latin, anchor='mm', fill=WINE)
    title = serif(475)
    _star(g, 1368, 294, 14, 26, INK)
    for row, ch in enumerate(VERBS[i]):
        g.text((1368, 410+108*row), ch, font=title, anchor='mm', fill=INK)
    g.line((1368, 624, 1368, 858), fill=SILVER, width=2)
    return page.resize((W, H), Image.Resampling.LANCZOS)
