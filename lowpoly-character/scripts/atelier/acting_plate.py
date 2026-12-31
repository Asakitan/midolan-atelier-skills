"""Arrange the real full-body and detail renders without retouching.

python -B acting_plate.py --render FOLDER --out actions.png
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from plates import INK, MUTE, PAPER, RED, font, heading, panel


TAKES = (('Idle','自然待机'), ('Wave','挥手问好'), ('Peace','手指比耶'), ('Step','提步致意'))
PAD, WIDTH, GAP = 44, 600, 24
TOP, DETAIL = 192, 1276


def full_frame(path):
    with Image.open(path) as src:
        image = src.convert('RGBA')
    bounds = image.getchannel('A').getbbox()
    if not bounds:
        raise ValueError(f'{path}: empty full-body render')
    x0,y0,x1,y1 = bounds
    if x0==0 or y0==0 or x1==image.width or y1==image.height:
        raise ValueError(f'{path}: silhouette touches frame; leave transparent clearance')
    return image,bounds


def compose(columns,title,caption):
    # Use one union window across the poses. Per-frame thumbnail fitting would
    # shrink the character when a hand goes up or hide the height of a step.
    frames,boxes = zip(*(full_frame(full) for _,_,full,_ in columns))
    if len({frame.size for frame in frames})!=1:
        raise ValueError('Full-body frames must share a canvas and camera scale')
    left,top,right,bottom = zip(*boxes)
    window = min(left),min(top),max(right),max(bottom)
    w,h = window[2]-window[0],window[3]-window[1]
    scale = min((WIDTH-32)/w,(DETAIL-TOP-44)/h)
    size = round(w*scale),round(h*scale)
    dx = (WIDTH-size[0])//2
    y = TOP+(DETAIL-TOP-20-size[1])//2

    page = Image.new('RGB',(2*PAD+len(columns)*(WIDTH+GAP)-GAP,DETAIL+WIDTH+PAD),PAPER)
    heading(page,title,caption)
    g = ImageDraw.Draw(page)
    for i,((key,label,_,close),frame) in enumerate(zip(columns,frames)):
        x = PAD+i*(WIDTH+GAP)
        g.text((x,155),f'{i+1:02}',fill=RED,font=font(32,'number'),anchor='lm')
        g.text((x+60,154),label,fill=INK,font=font(30,'title'),anchor='lm')
        g.text((x+WIDTH,155),key,fill=MUTE,font=font(26,'number'),anchor='rm')
        if i:
            line = x-GAP//2
            g.line((line,139,line,DETAIL-25),fill='#ded9de',width=1)
        figure = frame.resize(size,Image.Resampling.LANCZOS,box=window)
        page.paste(figure,(x+dx,y),figure)
        page.paste(panel(close,WIDTH,WIDTH),(x,DETAIL))
    return page


def plate(render,out):
    render,out = Path(render),Path(out)
    takes=TAKES
    if (render/'Turn.png').exists():
        from fit_plate14 import turnaround
        takes=TAKES+(('Walk','走路'),('Run','跑步'),('Turn','转身'))
        leaf=out.stem.removesuffix('_actions')
        edition='v016' if (render/'folio-portrait.png').is_file() else 'v015'
        turnaround(render,out.with_name(leaf+'_views.png'),edition)
    columns = [(key,name,render/f'{key}.png',render/f'{key}-detail.png') for key,name in takes]
    page = compose(columns,'米多岚　／　动作一览','上排同尺度全身　·　下排独立近景')
    out.parent.mkdir(parents=True,exist_ok=True)
    page.save(out,quality=97,subsampling=0)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    plate(args.render,args.out)
