"""Draw the Midolan study from the common head space and record the actual pens."""
import argparse
from pathlib import Path

import numpy as np

from construction import guides
from master import M, frame
from familiar import horn_rings
from paper import Paper, png
from profile_ink import profile
from stages import PHASES
from tresses import hair
from visage import visage


def paint(pose, gaze):
    band = M.band(*pose)
    # One fixed portrait lens unless a horn would genuinely leave the sheet.
    # Use symmetric breathing room around the cranium pivot; never resize eyes.
    horns = np.vstack([M.local(horn_rings(s)[1].reshape(-1,3)) for s in (-1,1)]) @ frame(band).T
    zoom = min(1.55, 604./np.max(abs(horns[:,0])), 537./max(1.,-horns[:,1].min()))
    p = Paper(PHASES,zoom=zoom,pivot=(640.,586.))
    for item in guides(band, M.distance):
        p.ink(item['phase'], 49, item['points'], item['color'], item['width'],
              item['pressure'], dash=item.get('dash'), alpha=item['opacity'],
              until=27, fade=((7,.63),(9,.29),(14,.42),(18,.23),(23,.12)))
    profile(p,band)
    skin = visage(p,band,gaze)
    hair(p,band,skin)
    bg = p.wash((-84,-10),(589,708,-.2),[(0.,'#e3e5f3'),(.34,'#d8d8eb'),
                (.61,'#bac6db'),(.84,'#8799ba'),(1.,'#7685aa')],True)
    p.fill(29,-1000,[(-940,-940),(940,-940),(940,940),(-940,940)],bg,swatch='#b9c4d8')
    return p


def title(pose):
    yaw, pitch, roll = pose
    name = ('左转' if yaw<0 else '右转')+f'{abs(yaw):g}°' if yaw else '正面'
    if pitch:
        name += (' · 抬头' if pitch<0 else ' · 低头')+f'{abs(pitch):g}°'
    if roll:
        name += f' · 侧倾 {roll:g}°'
    return name


def write(p, pose, gaze, out, stem, scale, replay):
    band = M.band(*pose)
    eyes = [M.painted(s,frame(band),**gaze) for s in (-1,1)]
    anchors = p.xy([e[1] for e in eyes])
    center = anchors.mean(axis=0)
    width = np.ptp(anchors[:,0])+220
    focus = [center[0]-width*.5,center[1]-width*.245,width,width*.49]
    book = p.log('米多岚',title(pose),focus)
    book.update(poseDegrees=list(pose), scale=vars(M), eyeSpace='view XYZ: right, down, forward',
                gaze=gaze, eyes=[dict(zip(('C','P','N','U','V'),np.array(e).round(8).tolist())) for e in eyes])
    p.export(out,stem,book,scale=scale,replay=replay)
    if not any(pose):
        # Render the corner inspection directly from the vectors, with the
        # same margins on both sides. Do not enlarge a preview bitmap.
        png(p.svg(),out/(stem+'-eyes.png'),p.size,2.,bounds=(329,597,622,174))
    ink = sum(m['kind']=='stroke' for m in book['marks'])
    print(f'{stem}: {len(PHASES)} stages, {ink} strokes + {len(book["marks"])-ink} fills, {round(p.size*scale)} px')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--pose', nargs=3, type=float, default=(-22.,-9.,0.), metavar=('YAW','PITCH','ROLL'))
    parser.add_argument('--stem', default='midolan')
    parser.add_argument('--scale', type=float, default=2.)
    parser.add_argument('--still', action='store_true')
    parser.add_argument('--phases', nargs='+', type=int, choices=range(1,51))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--target', nargs=3, type=float)
    group.add_argument('--shift', nargs=2, type=float)
    group.add_argument('--ahead', action='store_true', help='exact parallel head-forward axes')
    group.add_argument('--rest', action='store_true', help='resting eyes painted on full globes')
    group.add_argument('--follow', action='store_true', help='painted globes looking toward the lens')
    args = parser.parse_args()
    if args.scale<=0 or args.scale>5:
        parser.error('--scale must be in (0,5]')
    gaze = dict(target=args.target,shift=args.shift,ahead=args.ahead,rest=args.rest,follow=args.follow)
    paper = paint(args.pose,gaze)
    write(paper,args.pose,gaze,args.out,args.stem,args.scale,not args.still)
    for which in args.phases or ():
        png(paper.svg(stage=which-1),args.out / f'{args.stem}-{which:02d}.png',paper.size,1.)
