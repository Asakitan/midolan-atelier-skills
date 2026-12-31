"""Build local review plates. Private source maps and images stay outside the skill."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER='#F6F4EF'
INK='#19243A'
GRAY='#687084'
TEAL='#00797B'
RED='#CB4733'
BLUE='#365491'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def label(d,x,y,s,n=22,tint=INK,align='la'):
    d.text((x,y),s,fill=tint,font=ImageFont.load_default(size=n),anchor=align)


def flat(image):
    out=Image.new('RGB',image.size,'#ECEAEB')
    rgba=image.convert('RGBA')
    out.paste(rgba,(0,0),rgba)
    return out


def source_panel(item,window,ruler,center,span):
    """One fixed scale and pixel-centre translation. No trace/feature warps."""
    if abs(ruler-item['px_per_reference_d'])>1.e-4:
        raise ValueError('Wrong native ruler: check source registration')
    with Image.open(item['path']) as source:
        if tuple(item['size'])!=source.size:
            raise ValueError('Do not silently register a resized or cropped derivative')
        size=tuple(window['size'])
        target=np.asarray(item['origin_px'])+np.asarray(center)*ruler
        # PIL EXTENT uses pixel edges. The native first pixel centre is (0,0).
        middle=target+.5
        rad=.5*np.asarray(size)*ruler*span/max(size)
        return flat(source.convert('RGBA').transform(size,Image.Transform.EXTENT,
                    tuple(np.r_[middle-rad,middle+rad]),Image.Resampling.BICUBIC))


def annotate(image,crop,view,measured):
    result=image.copy()
    w,h=result.size
    d=ImageDraw.Draw(result)
    def pix(p):
        q=(np.asarray(p)-crop['center'])*max(w,h)/crop['span']
        return np.rint(q+.5*np.array([w-1,h-1])).astype(int)
    for key,ref in view['traces'].items():
        if ref['kind']!='skin':
            continue
        curve=measured['traces'][key]['curve']
        d.line([tuple(x) for x in pix(curve)],fill=RED,width=3)
        d.line([tuple(x) for x in pix(ref['xy'])],fill=TEAL,width=3)
        for i in measured.get('guide_indices',{}).get(key,[]):
            pt=pix(ref['xy'][i])
            d.rectangle((*tuple(pt-5),*tuple(pt+5)),fill=PAPER,outline=BLUE,width=3)
        for i in measured.get('held',{}).get('samples',{}).get(key,[]):
            pt=pix(ref['xy'][i])
            d.ellipse((*tuple(pt-3),*tuple(pt+3)),fill=TEAL)
    for k,record in measured['marks'].items():
        a=pix(view['marks'][k][0])
        b=pix(record['xy'])
        x,y=b
        # Height/width-only terms are 1-D; don't invent a residual on the other axis.
        if record['role'] in ('neck_width','disk_extent'):
            y=a[1]
        if record['role'] in ('height','hair_limit'):
            x=a[0]
        d.line([tuple(a),(x,y)],fill=GRAY,width=2)
        d.ellipse((*tuple(a-5),*tuple(a+5)),fill=PAPER,
                  outline=BLUE if record['pose_anchor'] else TEAL,width=3)
        d.line([(x-4,y-4),(x+4,y+4)],fill=RED,width=2)
        d.line([(x-4,y+4),(x+4,y-4)],fill=RED,width=2)
    return result


def plate(items,title,tag,lines,out):
    a=items[0][1]
    if any(x.size!=a.size for _,x in items):
        raise ValueError('Gate mismatch')
    w,h=a.size
    width=len(items)*(w+16)+40
    result=Image.new('RGB',(width,h+244),PAPER)
    d=ImageDraw.Draw(result)
    label(d,29,17,title,38)
    label(d,width-28,21,tag,26,TEAL,'ra')
    d.line((28,70,width-29,70),fill=INK,width=2)
    for i,(name,pic) in enumerate(items):
        x=28+(16+w)*i
        label(d,x,86,name,23)
        result.paste(pic,(x,134))
    for j,(s,c) in enumerate(lines):
        label(d,29,h+155+j*35,s,24,c)
    result.save(out)


def comparison(root,out,measurements,views,*,sources=None,old=None,only=None,drawings=None):
    report=read(root/'report.json')
    mesh=report['mesh']
    source=read(sources) if sources else {}
    guides=read(drawings/'gates.json') if drawings else {}
    params={v['id']:v for v in measurements['views']}
    items={v['name']:v for v in mesh['windows']}
    if only and not set(only)<=items.keys():
        raise ValueError('Unknown view name')
    out.mkdir(parents=True,exist_ok=False)
    for k in only or items:
        window=items[k]
        face=k in params
        panels=[]
        if face:
            ref=params[k]
            m=mesh['views'][k]
            crop=mesh['crops'][k]
        if sources:
            img=source_panel(source[k],window,ref['ruler_px'] if face else 1.,
                       crop['center'] if face else [0.,0.],crop['span'] if face else 900.)
            panels.append(('Original artwork   /   local only',img))
        if face:
            panels.append(('Visible arcs   /   registered points',annotate(
                img if sources else Image.new('RGB',tuple(window['size']),'#FDFBF6'),crop,ref,m)))
            if guides:
                gate=guides[k]
                blink=1. if ref.get('closed') else ref.get('closure',0.)
                if (not np.allclose(gate['pose'],ref['pose'],atol=1.e-8,rtol=0.) or
                    not np.isclose(gate['closure'],blink) or
                    not np.allclose(gate['look_deg'],ref.get('look_deg',[0.,0.])) or
                    not np.allclose(gate['center'],crop['center'],atol=1.e-8,rtol=0.) or
                    not np.isclose(gate['span'],crop['span'],atol=1.e-8,rtol=0.)):
                    raise ValueError('Mismatched analytic camera or expression: '+k)
                with Image.open(drawings/(k+'.png')) as pic:
                    panels.append(('2D curves   /   isolated',flat(pic)))
            if old:
                with Image.open(old/(k+'-beauty.png')) as control:
                    title=('A   /   same pose' if report.get('schema')=='frozen-ridge/1'
                           else report.get('control_caption','Before   /   synthetic control'))
                    if control.size!=tuple(window['size']):
                        raise ValueError('Control canvas size differs: '+k)
                    panels.append((title,flat(control)))
            header=f"KITE    /    {k.upper()}"
            ruler='inferred ruler' if ref['role']=='conditional' else 'source ruler'
            tag=f"{ref['role'].upper()}    /    {ruler} {ref['ruler_px']:.2f} px"
            s=(f"{m['n_free']} free marks RMS {m['rms_px']:.2f} px    |    skin P95 {m['p95_px']:.2f} px"
               f"    |    mean arc-band IoU {m['mean_arc_iou']:.3f}    |    geometric outline without hair or ink")
            t='Teal = observed    /    blue = camera anchor    /    red = delivered geometry or UV ink    /    projected iris chord is a proxy'
            if report.get('sample') in ('guided','disputed'):
                held=m['held']
                tag='GUIDED    /    '+ruler+'    /    '+f"{ref['ruler_px']:.2f} px"
                def px(a):
                    return '-' if a is None else f"{a*ref['ruler_px']:.2f} px"
                s=(f"{held['n_marks']} lid stations RMS {px(held['rms_D'])}    |    "
                   f"{held['n_samples']} held skin samples P95 {px(held['p95_D'])}    |    "
                   f"whole arc-band IoU {m['mean_arc_iou']:.3f}    |    "
                   f"iris edges RMS {px(m['colour']['matched_edge_rms_D'])} "
                   f"({len(m['colour']['missing'])} missing rows)")
                t='Blue = pose hints, squares = cheek hints. Teal dots = withheld skin. Red = delivered mesh. One head; camera and gaze only.'
                if report['sample']=='disputed':
                    tag='POST-STUDY    /    TWO ANCHORS OMITTED'
                    t='Sensitivity only. Mouth and chin excluded from pose. Identical masking distance. Not an independent test.'
                    s=s.replace('held skin','matched skin')
            elif ref['role']=='aligned':
                s=s.replace('free marks','non-gauge registration marks')
                t=('Post-study diagnostic. Blue = initial controls. Horizontal ink supplied; vertical cuts are regression data.' if report.get('uses_horizontal') else
                   'Post-study pose registration. Blue = initial controls. Additional lid and paint cuts were not used to set the pose.')
            elif ref['role']=='enrolled':
                s=s.replace('free marks','non-gauge fit marks')
                t='Supervised calibration (including camera). Blue = original registration points. No independent score claimed.'
            elif report.get('sample')=='five_point':
                tag='CONDITIONED   /   5 ANCHORS   /   '+tag
                t='Separate camera diagnostic. The chin, mouth and chin neighborhood do not qualify as held observations.'
        else:
            header='KITE    /    '+k.upper()
            tag='STANDING    /    1.8 pixels per B'
            s='Standing sheet    /    eye row 135    /    floor 861    /    identical orthographic window'
            t='Compare visible seams, not hidden joints. The short bob, jacket, gloves and shoes are a different design.'
        for stage,title in [('clay','Clay   /   structure'),('ink','Ink   /   edges'),('beauty','Cel   /   measured design')]:
            with Image.open(views/(k+'-'+stage+'.png')) as im:
                if im.size!=tuple(window['size']):
                    raise ValueError('Stale gate for '+k)
                panels.append((title,flat(im)))
        plate(panels,header,tag,[(s,INK),(t,TEAL)],out/(k+'.png'))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('report_dir',type=Path)
    cli.add_argument('plates',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--external',type=Path,help='Additional measured source set used at registration')
    cli.add_argument('--sources',type=Path,help='Optional private map. Its images will appear on LOCAL sheets.')
    cli.add_argument('--control-plates',type=Path)
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--drawings',type=Path,help='Pre-mesh analytic curves with gates.json')
    args=cli.parse_args()
    ref=Path(__file__).resolve().parents[3]/'anime-character-drawing/examples/atelier_measurements.json'
    comparison(args.report_dir,args.out,read(args.external or ref),args.plates,sources=args.sources,
               old=args.control_plates,only=args.only,drawings=args.drawings)


if __name__=='__main__':
    main()
