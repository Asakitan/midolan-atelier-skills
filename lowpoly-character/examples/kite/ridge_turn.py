"""Continuous signed yaw on two fixed Blender exports. No artwork inference.

The 50% alpha displacement is between two clay exposures. Its normalization
uses projected neutral D, NOT the pupil distance after turning the head.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reproject import read, save
from ridge_plan import windows
from ridgeplates import edge, INK, GRAY, TEAL, RED


def sequence():
    ref=next(windows())
    return [dict(ref,name=('front' if not a else f'y{a:+d}'),yaw=a) for a in range(-90,91)]


def open_frame(root,v,stage):
    with Image.open(root/(v['name']+'-'+stage+'.png')) as p:
        if (p.mode!='RGBA' or list(p.size)!=v['size'] or p.format!='PNG'
                or int(p.info.get('Frame',-1))!=1):
            raise ValueError('Require original F1 gate: '+v['name'])
        return p.copy()


def profiles(planes,widths,gates,chin,keys):
    wa,wb=map(read,widths)
    marker=['D_U','origin_U','samples_per_D','meters_per_U','pitch','yaw_step']
    if any(wa[k]!=wb[k] for k in marker) or gates!=sequence():
        raise ValueError('Camera or normalized source mismatched')
    if wa['rows']!=wb['rows']:
        raise ValueError('Eye visibility changed: inspect occluders, do not pool the two files')
    looks={r['yaw']:r for r in wa['rows'] if r['pitch']==0}
    v=gates[0]
    n=max(v['size'])
    D=wa['D_U']*wa['meters_per_U']*n/v['span']
    eye=(n-1)/2.+(v['anchor'][1]-wa['origin_U'][1]*wa['meters_per_U'])*n/v['span']
    y=np.arange(n)
    station=(y-eye)/(D*chin)
    band=(station>=keys[0])&(station<=keys[1])
    samples=[]
    rows=[]
    for view in gates:
        a=view['yaw']
        pair=[]
        for folder in planes:
            alpha=np.asarray(open_frame(folder,view,'clay').getchannel('A'))
            pair.append(np.c_[edge(alpha),n-1-edge(alpha[:,::-1])][band])
        left,right=pair
        if not np.isfinite(pair).all():
            raise ValueError('Cropped or unsupported row; revise both fixed gates')
        samples.append(np.asarray(pair)/D)
        delta=(right-left)*[-1.,1.]
        value=looks[a]
        rows.append(dict(yaw=a,ruler_px=D,n_rows=int(band.sum()),
                    outward_L_D=float(delta[:,0].min()/D),outward_R_D=float(delta[:,1].min()/D),
                    max_expansion_px=max(0.,float(delta.max())),peak_px=float(abs(delta).max()),
                    rms_D=float(np.sqrt(np.mean(delta**2))/D),p95_D=float(np.percentile(abs(delta),95)/D),
                    bare_R_D=value['bare_R_width_D'],bare_L_D=value['bare_L_width_D'],
                    visible_R_D=value['hair_R_width_D'],visible_L_D=value['hair_L_width_D'],
                    far_near=value['hair_far_over_near'] if a else None,
                    columns=len(left)*2))
    tracks=np.asarray(samples)
    # Difference of neighboring steps, not a stepped image interpolation.
    d2=np.sqrt(np.mean(np.diff(tracks,2,axis=0)**2,axis=(2,3)))
    changes={}
    for j,k in enumerate(('A','B')):
        i=int(d2[:,j].argmax())
        changes[k]=dict(peak_second_difference_D=float(d2[i,j]),yaw=gates[i+1]['yaw'])
    return dict(rows=rows,scope='A/B rendered clay boundary change, not observed artwork error',
                q_band=keys,continuous=changes,frames_per_pass=len(gates),
                peak=max(rows,key=lambda x:x['peak_px']))


@lru_cache(maxsize=16)
def font(size):
    return ImageFont.load_default(size)


def board(pair,stage,rows,i):
    """Draw two outputs at the same scale, with an unretouched common window."""
    sheet=Image.new('RGB',(1920,1080),'#F8F7F3')
    d=ImageDraw.Draw(sheet)
    def text(x,y,msg,size=23,color=INK,anchor='la'):
        d.text((x,y),msg,font=font(size),fill=color,anchor=anchor)
    label={'clay':'01    /    BARE CLAY','ink':'02    /    INK','beauty':'03    /    CEL'}[stage]
    text(65,30,'KITE     /     ASTER',30)
    text(960,32,label,27,INK,'ma')
    r=rows[i]
    text(1855,32,'YAW   %+d deg'%r['yaw'],27,INK,'ra')
    d.line((65,86,1855,86),INK,2)
    for pos,im,caption,color in zip((47,999),pair,('A    /    BASE','B    /    SPLIT RAILS'),(RED,TEAL)):
        size=850
        chip=im.resize((size,size),Image.Resampling.LANCZOS)
        d.ellipse((pos+82,176,pos+size-82,862),fill='#E9E7EA')
        sheet.paste(chip,(pos,100),chip)
        text(pos+22,126,caption,24,color)
    d.line((65,950,1855,950),INK,2)
    text(66,971,'CLAY    /    A-B SHIFT',18,GRAY)
    text(66,1006,'%.2f px   peak     %.5f D   RMS'%(r['peak_px'],r['rms_D']),26)
    text(1856,971,'VISIBLE EYE WIDTH    /    BOTH EXPORTS',18,GRAY,'ra')
    ratio='0 deg   /   equal depth' if r['yaw']==0 else 'far / near      %.3f'%r['far_near']
    text(1856,1006,ratio,26,TEAL,'ra')
    scale=max(q['peak_px'] for q in rows)
    points=[(615+j*690/(len(rows)-1),1034-q['peak_px']*50/max(1.,scale)) for j,q in enumerate(rows)]
    d.line(points,fill=TEAL,width=4)
    x,y=points[i]
    d.line((x,974,x,1044),RED,2)
    d.ellipse((x-6,y-6,x+6,y+6),fill=RED)
    text(588,1019,'-90',18,GRAY,'ra')
    text(1330,1019,'+90',18,GRAY)
    return sheet


def movie(planes,gates,rows,out):
    command=['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1920x1080','-framerate','24','-i','pipe:0','-an',
             '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
             '-c:v','libx264','-preset','medium','-crf','15','-colorspace','bt709',
             '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',
             str(out/'Kite-Rails.mp4')]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
        for mode,indices in (('clay',range(181)),('ink',range(180,-1,-1)),('beauty',range(181))):
            for i in indices:
                pair=[open_frame(root,gates[i],mode) for root in planes]
                page=board(pair,mode,rows,i)
                ff.stdin.write(page.tobytes())
                if i==45:
                    page.save(out/(mode+'.png'))
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError('The silent film was not completed')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='task',required=True)
    arc=sub.add_parser('gates')
    arc.add_argument('json',type=Path)
    diff=sub.add_parser('compare')
    for label in ('plan','gates','frames_a','frames_b','widths_a','widths_b'):
        diff.add_argument(label,type=Path)
    diff.add_argument('--out',type=Path,required=True)
    diff.add_argument('--film',action='store_true')
    args=cli.parse_args()
    if args.task=='gates':
        save(args.json,sequence())
        return
    planes=[args.frames_a,args.frames_b]
    gates=read(args.gates)
    h=read(args.plan)['design']['calibration']['keys']['chin_drop']
    result=profiles(planes,[args.widths_a,args.widths_b],gates,h,[.05,1.])
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    save(out/'turn.json',result)
    with (out/'turn.csv').open('x',encoding='utf8',newline='') as fp:
        writer=csv.DictWriter(fp,list(result['rows'][0]))
        writer.writeheader()
        writer.writerows(result['rows'])
    print('Highest A/B shift:',result['peak'])
    print('Second differences:',result['continuous'])
    if args.film:
        movie(planes,gates,result['rows'],out)


if __name__=='__main__':
    main()
