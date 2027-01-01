"""Matched Aster report. Makes charts; never feeds images back into geometry."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from cheek_board import outline
from ridgeplates import gates,read
from reproject import Study,save
from charfit.marks import _serial


INK='#272634'
MUTED='#5e6377'
PRE='#b55643'
NOW='#00706b'
PAPER='#fcfbf8'
RULE='#d3d5db'


def canvas(size):
    im=Image.new('RGB',size,PAPER)
    pen=ImageDraw.Draw(im)
    def label(x,y,value,size=18,color=INK,anchor='la'):
        pen.text((x,y),value,font=ImageFont.load_default(size=size),fill=color,anchor=anchor)
    def paste(path,box,xy,scale=1.):
        with Image.open(path) as src:
            if box and (box[2]>src.width or box[3]>src.height):
                raise ValueError('Clip window outside the source')
            tile=src.convert('RGBA')
            if box:
                tile=tile.crop(box)
        if scale!=1.:
            tile=tile.resize(tuple(round(t*scale) for t in tile.size),Image.Resampling.LANCZOS)
        im.paste(tile,xy,tile)
    return im,pen,label,paste


def proofs(root,out,grade):
    img,g,text,paste=canvas((2076,1250))
    text(52,33,'ASTER     /     Face proportions',38)
    text(2020,40,'01      SINGLE RIG     /     FIXED CAMERA',19,MUTED,'ra')
    g.line((52,100,2024,100),fill=RULE,width=2)
    for i,k in enumerate(('parent','A','B','C')):
        x=52+506*i
        text(x,127,'Previous' if not i else k+('     selected' if k==grade else ''),25,NOW if k==grade else INK)
        paste(root/(k+'-front.png'),(145,70,775,700),(x,166),.72)
        paste(root/(k+'-front-bare.png'),(145,70,775,700),(x,657),.72)
    text(52,1135,'Top     /     final shading and true hair occlusion       +       Base     /     exposed Face without ears, hair or clothing. Baked shadow retained.',21)
    text(52,1182,'The eye geometry, gaze, cheek depth, mouth and chin height share one registration. Different amounts are alternatives, not new characters.',19,MUTED)
    img.save(out/'options.png')


def spread(a,b,stats,out,grade):
    im,g,text,paste=canvas((1716,1235))
    text(48,34,'ASTER    /    Side locks and cheek',38)
    text(1668,43,'02      NEUTRAL   /   FRONT',19,MUTED,'ra')
    g.line((48,102,1668,102),fill=RULE,width=2)
    for i,(k,tag,label,color) in enumerate(((a,'original','BEFORE',PRE),(b,'edited','AFTER   /   '+grade,NOW))):
        x=48+833*i
        text(x,126,label,21,color)
        data=stats[tag]
        visible=data['samples'][2]['visible_H']
        text(x+777,126,'visible width   %.3f H'%visible,20,MUTED,'ra')
        paste(k/'web/front.png',(69,18,849,736),(x,166))
        paste(k/'web/face.png',(26,114,1066,412),(x,887),.75)
    text(48,1141,'H = eye line to chin, measured on the mesh.    Iris spacing and eyelid geometry held.    Real GLB windows at identical scales.',20)
    text(48,1184,'Study score, not a holdout:   13-station visible-width RMS relative to the portrait     %.4f H   to   %.4f H'%(
        stats['original']['facial_width_rms_H'],stats['edited']['facial_width_rms_H']),18,MUTED)
    im.save(out/'before-after.png')


def supports(a,b,out,grade):
    table=gates(a)
    if table!=gates(b):
        raise ValueError('Different camera schedules')
    models=[Study(read(folder/'plan.json'),folder/'Kite.glb')for folder in (a,b)]
    result={}
    selected=['front','y-30','y+30','y-45','y+45','y-60','y+60','y-90','y+90','p-24','p+24','mixed+45']
    im,g,text,paste=canvas((1820,1570))
    text(43,27,'ASTER    /    Projected skin supports',36)
    text(1770,36,'03     BARE FACE   /   ORTHOGRAPHIC',18,MUTED,'ra')
    text(43,88,'Previous',19,PRE)
    text(160,88,'Selected '+grade,19,NOW)
    text(365,88,'No ear, hair, neck or camera fitting. One scale throughout. Values in native render pixels, not residuals against a drawing.',18,MUTED)
    for name,v in table.items():
        ax,bx=[outline(st,v)for st in models]
        good=np.isfinite(ax).all(1)&np.isfinite(bx).all(1)
        diff=(bx[good]-ax[good])*[1,-1]
        result[name]=dict(n=int(good.sum()),max_abs_px=np.max(abs(diff),0),inward_peak_px=np.max(diff,0),
                          width_loss_px=np.max(np.sum(diff,1)))
        if name not in selected:
            continue
        j=selected.index(name)
        u=43+442*(j%4)
        w=145+466*(j//4)
        text(u,w,name.upper(),20)
        text(u+401,w,'peak  %.2f px'%np.max(abs(diff)),17,MUTED,'ra')
        g.line((u,w+40,u+402,w+40),fill=RULE)
        for arc,ink in [(ax,PRE),(bx,NOW)]:
            # Intersect the *actual GLB*, independent of the raster AA.
            y=np.flatnonzero(np.isfinite(arc).all(1))
            x=np.r_[arc[y,0],arc[y[::-1],1],arc[y[0],0]]
            levels=np.r_[y,y[::-1],y[0]]
            if (np.diff(y)!=1).any() or y.min()<110 or y.max()>818:
                raise ValueError('Expected a connected head entirely inside this gate')
            xy=np.c_[u+201+(x-530.)*.546,w+61+(levels-110)*.546]
            g.line(list(map(tuple,xy)),ink,3)
    im.save(out/'supports.png')
    save(out/'delta.json',_serial(result))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('chosen',type=Path)
    cli.add_argument('preview',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    guard=read(args.chosen/'guard.json')
    if not guard['ok'] or not all(read(args.chosen/f)['ok'] for f in ('check/audit.json','contacts.json')):
        cli.error('Reject before preparing a release comparison')
    grades=[c for c in 'ABC' if (args.chosen/f'changes-{c}.json').is_file()]
    if len(grades)!=1:
        cli.error('Expected a single saved grade, not the multi-grade preview')
    grade=grades[0]
    if read(args.chosen/f'changes-{grade}.json')!=read(args.preview/f'changes-{grade}.json'):
        cli.error('Preview changes and exported grade disagree')
    args.out.mkdir(parents=True,exist_ok=False)
    proofs(args.preview,args.out,grade)
    spread(args.source,args.chosen,guard,args.out,grade)
    supports(args.source,args.chosen,args.out,grade)


if __name__=='__main__':
    main()
