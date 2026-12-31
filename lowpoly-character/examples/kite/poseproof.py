"""Check and display discrete GLB postures at a fixed standing scale."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

from proof import read, pixels, image_pair, compare_masks
from folio import flat, plate, source_panel, INK, TEAL


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,help='Output of snapshots.py, with planes and web shots')
    cli.add_argument('--sources',type=Path,help='Optional private registration map for local boards')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    out,d=args.out,args.folder
    src=read(args.sources) if args.sources else {}
    out.mkdir(parents=True,exist_ok=False)
    result={}
    problems=[]
    for code in (('I00','I04','L061') if (d/'L061-web.json').exists() else ('I00','I04')):
        views=read(d/(code+'-web.json'))
        geometry=read(d/(code+'-cut')/'geometry.json')
        s=geometry['metres_per_B']
        report={}
        for v in views:
            name=v['name']
            a=pixels(d/'planes',name+'-beauty')
            b=pixels(d/(code+'-web'),name)
            q=image_pair(a,b,v['size'])
            px=max(v['size'])*s/v['span']
            q['edge']=compare_masks(a[:,:,3]>=128,b[:,:,3]>=128,ruler_px=44.93*px)
            q['worst_p95_px']=max(q['edge'][k]['p95_px'] for k in
                                   ('candidate_to_reference','reference_to_candidate'))
            if q['mean_byte']>5 or q['worst_p95_px']>2:
                problems.append(name)
            report[name]=q
            hand=name.endswith(('-hands','-hand-L','-hand-R'))
            if name!=code and not hand:
                continue
            items=[]
            if src:
                # Input origin is the observed neck midpoint. Scale registers
                # neck to the two-foot datum only; no component may rescale.
                item=src[code]
                neck=178. if code=='L061' else 173.75
                ax,ay,az=(q/s for q in v['anchor'])
                yaw=math.radians(v['yaw'])
                center=[ax*math.cos(yaw)+(az-11.)*math.sin(yaw),135.-ay-neck]
                items.append(('Original   /   local only',
                    source_panel(item,v,item['px_per_reference_d'],center,v['span']/s)))
            for style,title in [('clay','Body volumes'),('ink','Edges'),('beauty','Full material')]:
                with Image.open(d/'planes'/(name+'-'+style+'.png')) as pic:
                    items.append((title,flat(pic)))
            items.append(('Actual GLB   /   offline',flat(Image.fromarray(b))))
            notes=[('No registration on hands. Crop follows projected sleeve anchors on the full-frame scale.',INK),
                   ('Compare exposed fingertips, cuff width and overlap. Fabric covers the wrist; no hidden targets.',TEAL)] if hand else [
                ('Fixed neck and foot datum. Independent head orientation; no separate head magnification.',INK),
                ('Compare sleeve lip, wrist order and skirt depth. Ankle proxies and skirt span are controls, not tests.',TEAL)]
            plate(items,'KITE    /    '+name,'DISCRETE POSE    /    BODY YAW %+.2f'%v['yaw'],notes,
                  out/(name+'.png'))
        result[code]=report
    with (out/'pose-proof.json').open('x',encoding='utf8') as f:
        json.dump(dict(paired=result,findings=problems),f,indent=2,allow_nan=False)
    print(sum(map(len,result.values())),'matched cameras;',len(problems),'findings')
    if problems:
        raise ValueError(problems)


if __name__=='__main__':
    main()
