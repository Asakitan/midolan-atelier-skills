"""Registration plate for the actual Midolan rest armature, outside Blender.

python -B rig_plate.py --rig skeleton.json --render DIR --out binding.png

JSON: {version, bones:[{name,parent,head,tail}]}; world XYZ in 2 mm grids.
Inputs: neutral lens.full at 0, -90 and -180 degrees, plus Hands only at
yaw -64, 60 by 100 grids, centred at the release-specific station.
"""
import argparse
import json
from math import cos, dist, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw

from plates import INK, MUTE, PAPER, RED, font, heading


TEAL, VIOLET, GOLD = '#166f75', '#6a5299', '#a36035'
RULE, LIGHT = '#d9d3db', '#fffdfa'
DIGITS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
HAIR = ('HairNape', 'HairUpper', 'HairMiddle', 'HairTail')
TIERS = ('SkirtUpper', 'SkirtMid', 'SkirtHem')


class View:
    """A single orthographic transform for Blender pixels and rig coordinates."""

    def __init__(self, page, source, yaw, box, z, scale, opacity=.82, origin=None):
        self.page, self.box = page, box
        _, _, w, h = box
        hand = yaw == -64
        self.origin = (origin or (104, -3, 397)) if hand else (0, 34, 416)
        self.z, self.scale = z, scale
        self.right = cos(radians(yaw)), -sin(radians(yaw))
        with Image.open(source) as im:
            cel=not hand and im.size==(1040,1900)
            if cel:
                self.origin=(0,34,438)
            if im.mode != 'RGBA' or not cel and im.size != ((720, 1200) if hand else (971, 1800)):
                raise ValueError(f'Unexpected rig camera frame: {source} {im.mode} {im.size}')
            pixels = im.height / (100 if hand else 950 if cel else 890)
            step = pixels / scale
            x0 = (im.width - w * step) / 2
            y0 = (im.height - h * step) / 2 + (self.origin[2] - z) * pixels
            self.tile = im.transform((w, h), Image.Transform.AFFINE,
                                     (step, 0, x0, 0, step, y0), Image.Resampling.BICUBIC)
        self.tile.putalpha(self.tile.getchannel('A').point(lambda a: a * opacity))
        self.ink = Image.new('RGBA', (2*w, 2*h))
        self.g = ImageDraw.Draw(self.ink)

    def point(self, xyz):
        x, y, z = xyz
        a, b = self.right
        u = a*(x - self.origin[0]) + b*(y - self.origin[1])
        return round(self.box[2]+2*self.scale*u), round(self.box[3]+2*self.scale*(self.z-z))

    def draw(self, bones, colour, width=5):
        # Never join independent bones just because their projections are close.
        links = [(self.point(b['head']), self.point(b['tail'])) for b in bones]
        for tone, weight in ((LIGHT, width+4), (colour, width)):
            for a, b in links:
                self.g.line((a, b), fill=tone, width=2*weight)
        for p in {pt for link in links for pt in link}:
            self.g.circle(p, width*3+3, fill=LIGHT)
            self.g.circle(p, width*3, fill=colour)
            self.g.circle(p, width, fill=LIGHT)

    def callout(self, xyz, label, side, colour):
        x, y = self.point(xyz)
        end = 78 if side < 0 else self.ink.width-78
        a, b = (x+side*21, y), (end, y)
        self.g.line((a, b), fill=LIGHT, width=6)
        self.g.line((a, b), fill=colour, width=2)
        self.g.text((end+side*14, y), label, font=font(43), fill=colour,
                    anchor='rm' if side < 0 else 'lm', stroke_width=4, stroke_fill=PAPER)

    def finish(self):
        origin = self.box[:2]
        self.page.paste(self.tile, origin, self.tile)
        axes = self.ink.resize(self.tile.size, Image.Resampling.LANCZOS)
        self.page.paste(axes, origin, axes)


def caption(g, x, y, number, label):
    g.text((x, y), number, fill=RED, font=font(30, 'number'), anchor='lm')
    g.text((x+59, y), label, fill=INK, font=font(30, 'title'), anchor='lm')


def body(page, folder, bones):
    g = ImageDraw.Draw(page)
    for side, key, yaw, x in [('正面', 'front', 0, 44), ('左侧', 'side', -90, 675)]:
        caption(g, x, 155, '01' if yaw == 0 else '02', side)
        framing=(437,1.344) if (folder/'folio-portrait.png').is_file() else (418,1.50)
        v = View(page, folder/f'full-{key}.png', yaw, (x, 192, 590, 1312), *framing)
        if yaw == 0:
            # Keep the face clear in front; profile shows the head axis.
            v.draw([bones[k] for k in ('Pelvis', 'Spine', 'Chest', 'Neck')], RED)
            v.draw([bones['Clavicle.'+s] for s in 'LR'], TEAL)
        else:
            v.draw([bones['Neck'], bones['Head']], RED)
            v.draw([bones[k] for k in HAIR], VIOLET)
        for s in (('L',) if yaw else ('L', 'R')):
            v.draw([bones[k+'.'+s] for k in ('Hip', 'Thigh', 'Shin', 'Foot', 'Toe')], GOLD)
            v.draw([bones[k+'.'+s] for k in ('UpperArm', 'Forearm', 'Hand')], TEAL)
        if yaw == 0:
            for name, text in [('UpperArm.R', '肩'), ('Forearm.R', '肘'), ('Hand.R', '腕')]:
                v.callout(bones[name]['head'], text, -1, TEAL)
            v.callout(bones['Neck']['tail'], '颈', 1, RED)
            for name, text in [('Chest', '胸'), ('Spine', '腰')]:
                v.callout(bones[name]['head'], text, 1, RED)
            for name, text in [('Thigh.L', '髋'), ('Shin.L', '膝'), ('Foot.L', '踝')]:
                v.callout(bones[name]['head'], text, 1, GOLD)
        v.finish()
    g.line((44, 1504, 1265, 1504), fill=RULE, width=2)
    for x, tone, label in zip((65, 364, 675, 980), (RED, TEAL, GOLD, VIOLET),
                              ('躯干与头颈', '锁骨与手臂', '腿与足趾', '后发')):
        g.line((x, 1554, x+40, 1554), fill=tone, width=5)
        g.circle((x+20, 1554), 7, fill=LIGHT, outline=tone, width=4)
        g.text((x+55, 1554), label, font=font(24), fill=INK, anchor='lm')


def fingers(page, folder, bones, fitted=False):
    g = ImageDraw.Draw(page)
    caption(g, 1340, 155, '03', '左手　／　五指分节')
    center = (107, -26, 399) if 'CuffEdge.00.L' in bones else (104, -3, 397)
    if fitted:
        center = tuple(x+d for x,d in zip(bones['Hand.L']['tail'],(-1.,1.,-3.)))
    v = View(page, folder/'rig-hand.png', -64, (1340, 211, 414, 601), center[2]-1, 6.0, 1.,center)
    v.draw([bones['Hand.L']], TEAL)
    columns = (2060, 2202, 2344, 2486)
    for x, title in zip((1850, *columns), ('指链', '第 1 节', '第 2 节', '第 3 节', '合计')):
        g.text((x, 278), title, font=font(23), fill=MUTE, anchor='rm')
    g.line((1770, 311, 2516, 311), fill=RULE, width=2)
    for i, (digit, title) in enumerate(zip(DIGITS, ('拇', '食', '中', '无名', '小'))):
        for side in ('L', 'R'):
            names = ['Hand.'+side, *(f'{digit}.{k:02}.{side}' for k in (1, 2, 3))]
            if any(bones[b]['parent'] != a for a, b in zip(names, names[1:])):
                raise ValueError(f'Unexpected parent chain: {digit}.{side}')
        chain = [bones[f'{digit}.{k:02}.L'] for k in (1, 2, 3)]
        v.draw(chain, RED, 4)
        x, y = v.point(chain[-1]['tail'])
        label_x = 100 + 154*i
        v.g.line(((x, y+21), (label_x, 1102)), fill=MUTE, width=2)
        v.g.text((label_x, 1146), title, font=font(44), fill=RED, anchor='mm')
        row = 354 + 78*i
        g.text((1850, row), title+'指', fill=INK, font=font(25), anchor='rm')
        mm = [2*dist(b['head'], b['tail']) for b in chain]
        for x, value in zip(columns, (*mm, sum(mm))):
            g.text((x, row), f'{value:.1f}', font=font(28, 'number'), anchor='rm',
                   fill=RED if x == columns[-1] else INK)
        g.line((1770, row+38, 2516, row+38), fill=RULE)
    v.finish()
    g.text((2516, 155), '双手独立绑定　·　左手骨段长度（毫米）', font=font(22), fill=MUTE, anchor='rm')
    g.text((1770, 755), '三段控制骨从掌侧排至指尖，空间长度先求和再保留一位小数。', font=font(22), fill=MUTE)


def secondary(page, folder, bones):
    g = ImageDraw.Draw(page)
    caption(g, 1340, 897, '04', '裙摆　／　八区三层')
    skirt = View(page, folder/'full-front.png', 0, (1340, 976, 356, 459), 392, 1.28)
    # Show one spoke per tier in front, plus all endpoints in plan. Each
    # spoke starts at its own hinge; no fabricated continuous vertical chain.
    tones = ('#317778', '#a85e31', '#a23f62')
    for i, (tier, sector, tone) in enumerate(zip(TIERS, ('Front.R', 'Front', 'Front.L'), tones)):
        group = [b for name, b in bones.items() if name.startswith(tier+'.')]
        if len(group) != 8 or any(b['parent'] != 'Pelvis' for b in group):
            raise ValueError(f'{tier} must have eight independent Pelvis children')
        skirt.draw([bones[tier+'.'+sector]], tone)
        for b in group:
            x, y, _ = b['tail']
            g.circle((1808+x*.81, 1080-y*.81), 4.5, fill=tone)
        y = 1273+51*i
        g.circle((1739, y), 6, fill=tone)
        g.text((1765, y), ('裙上段', '裙中段', '裙下摆')[i], font=font(23), fill=INK, anchor='lm')
    skirt.finish()
    g.text((1808, 949), '后', font=font(19), fill=MUTE, anchor='mm')
    g.text((1808, 1204), '前', font=font(19), fill=MUTE, anchor='mm')
    g.text((1340, 1481), '三层均直接挂在骨盆上，正面各选一根。', font=font(23), fill=INK)
    g.text((1340, 1531), '俯视点阵标出全部 24 根裙骨的末端。', font=font(21), fill=MUTE)

    caption(g, 1975, 897, '05', '后发　／　四段相连')
    hair = View(page, folder/'full-back.png', -180, (1975, 935, 515, 527), 533, .84)
    chain = [bones[k] for k in HAIR]
    if [b['parent'] for b in chain] != ['Head', *HAIR[:-1]]:
        raise ValueError('Expected four successive hair bones under Head')
    hair.draw(chain, VIOLET)
    for bone, label in zip(chain, ('根', '上', '中', '梢')):
        mid = [(a+b)/2 for a, b in zip(bone['head'], bone['tail'])]
        hair.callout(mid, label, 1, VIOLET)
    hair.finish()
    g.text((1975, 1481), '发根挂在头部，后续各段依次继承。', font=font(23), fill=INK)
    g.text((1975, 1531), '背面看分段，左侧看前后弧度。', font=font(21), fill=MUTE)


def plate(rig, render, out):
    data = json.loads(Path(rig).read_text(encoding='utf-8'))
    bones = {b['name']: b for b in data['bones']}
    page = Image.new('RGB', (2560, 1620), PAPER)
    heading(page, '米多岚　／　骨骼绑定',
            f"{data['version']}　·　共 {len(bones)} 根骨骼　·　静止位主链正交投影　·　左手 L 位于正面图右侧")
    g = ImageDraw.Draw(page)
    g.line((655, 139, 655, 1476), fill=RULE)
    g.line((1300, 139, 1300, 1576), fill=RULE, width=2)
    g.line((1340, 848, 2516, 848), fill=RULE, width=2)
    g.line((1934, 875, 1934, 1576), fill=RULE)
    body(page, render, bones)
    fingers(page, render, bones, fitted=(render/'folio-portrait.png').is_file())
    secondary(page, render, bones)
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rig', type=Path, required=True)
    parser.add_argument('--render', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plate(args.rig, args.render, args.out)
