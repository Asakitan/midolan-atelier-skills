"""Match the viewer's actual browser frames to the exported Kite study.

Usage: python proof.py PLAN.json KITE_DIR --out FRESH_DIR
KITE_DIR contains Blender windows, web/ and eye-views/ from film.py, and
check/ including audit.py --labels. No new render, crop or registration.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'lowpoly-character/scripts'),str(PAIR/'anime-character-drawing/scripts')]
sys.path.insert(0,str(PAIR/'anime-character-drawing/examples'))
from charfit.outline import compare_masks
from charfit.camera import Camera,rotation
from charfit.eyes import pigment_samples,painted_basis
from charfit.marks import unpack
from kite_paint import iris_colors
from plates import text, PAPER, INK, TEAL, RED


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def pixels(folder,key):
    with Image.open(folder/(key+'.png')) as frame:
        return np.array(frame.convert('RGBA'))


def image_pair(a,b,dimensions):
    if a.shape!=b.shape or list(a.shape[1::-1])!=dimensions:
        raise ValueError('Camera windows do not correspond')
    # 8-bit sRGB over the common opaque interior only. Antialiased borders
    # are assessed as contours instead of comparing premultiplied RGB.
    mask=(a[:,:,3]>=253)&(b[:,:,3]>=253)
    if not mask.any():
        raise ValueError('Missing common opaque support')
    err=np.abs(a[mask,:3].astype(float)-b[mask,:3].astype(float))
    return dict(mean_byte=float(np.mean(err)),p95_byte=float(np.percentile(err,95)))


def registration(folder,record,result,*,native=None):
    source=folder if native is None else native
    views=read(source/'views.json')
    if native is not None:
        web=read(folder/'web/film.json')
        if (web['requests'] or web['errors'] or not web['closed']
                or [v['name'] for v in views]!=list(web['states'])):
            raise ValueError('Expected a matching, closed set of offline gates')
        for v in views:
            if v.get('eyes_neutral') or any(k not in v or not np.allclose(v[k],value,atol=1.e-6,rtol=0.)
                    for k,value in web['states'][v['name']].items()):
                raise ValueError('Mismatched camera or pose: '+v['name'])
    scale=record['meters_per_unit']
    width=record['geometry']['L']['face_width']*scale
    for v in views:
        key=v['name']
        a=pixels(source,key)
        b=pixels(folder/'web',key)
        row=image_pair(a,b,v['size'])
        if row['mean_byte']>5.:
            result['findings'].append(key+': inspect colour management or pose')
        if v['name']=='face':
            for side,brow in record['brow'].items():
                p=np.array(brow['xy'])*scale-v['anchor'][:2]
                w,h=v['size']
                uv=p*[1.,-1.]*max(w,h)/v['span']+[(w-1)/2.,(h-1)/2.]
                x,y=np.rint(uv).astype(int).T
                skin=np.asarray(brow['on_skin'])
                inside=binary_erosion(skin)
                hidden=binary_erosion(~skin)
                # One station on either side of a boundary is mixed edge ink.
                # 128 lies between THIS brow's dark pigment and the pale hair.
                for engine,im in (('blender',a),('web',b)):
                    wrong=(im[y,x,:3].mean(1)<128)!=skin
                    bad=wrong&(inside|hidden)
                    result['brows'][side+'-'+engine]=dict(dark_skin=int(inside.sum()),
                        pale_hair=int(hidden.sum()),edge_samples=int((~(inside|hidden)).sum()),
                        edge_mixed=int((wrong & ~bad).sum()),wrong_stable=int(bad.sum()))
                    if bad.any() or not inside.any() or not hidden.any():
                        result['findings'].append(side+'-'+engine+': inspect brow ownership and UV')
        # Tight crops can be entirely opaque. Compare full bust silhouettes only.
        if v['name']!='face' and abs(v['t']-1./24)<1.e-7:
            ref=width*max(v['size'])/v['span']
            row['edge']=compare_masks(a[:,:,3]>=128,b[:,:,3]>=128,ruler_px=ref)
            peak=max(row['edge'][k]['p95_px'] for k in ('candidate_to_reference','reference_to_candidate'))
            if peak>2.:
                result['findings'].append(key+': silhouette disagreement exceeds two raster samples')
        result['paired'][key]=row


def expected_pupil(record,row,core,eye_data):
    """Predict the painted glints from the study, independent of the screenshot.

    A bright stroke belongs to the pupil geometrically. Do not reject it for
    being bright, or use the observed colour to decide which pixels to omit.
    """
    eye,_,ri,rp=eye_data
    h,w=core.shape
    scale=record['visibility']['px_per_unit']
    p,q,s=row['yaw'],row['pitch'],row['roll']
    stop=next(a for a in record['stops'] if a['frame']==row['frame'] and a['eye']==row['eye'])
    z=np.mean([a['center'][2] for a in record['geometry'].values()])
    centre=np.array([(w-1)*.5,(h-1)*.5])
    principal=centre-np.array([scale,-scale])*(rotation(p,q,s)@np.array([0.,0.,z]))[:2]
    cam=Camera(scale,principal,p,q,s)
    basis=painted_basis(eye,stop['aim'])
    j,i=np.nonzero(core)
    labels,local=pigment_samples(eye,cam,np.column_stack((i,j)),basis[:,2],ri,rp,up=basis[:,1])
    if np.any(labels!=3):
        raise ValueError(f"Check projected pupil against coded faces, F{row['frame']} {row['eye']}")
    expected=iris_colors(*(local[:,:2]/ri).T,rp/ri)*255.
    return expected.mean(1)<105.


def eyes(folder,record,result,plan):
    """Sample the predicted body labels against actual colour. Not a photometric model."""
    views=read(folder/'check/eye-views.json')
    counts=record['visibility']['rows']
    if len(counts)!=2*len(views) or not len(views):
        raise ValueError('Evidence does not describe one pair per view')
    models={name:unpack(spec) for name,spec in plan['eyes'].items()}
    for view_idx,v in enumerate(views):
        pair=2*view_idx
        k=v['name']
        frame=pixels(folder/'eye-views',k)
        with Image.open(folder/'check/labels'/(k+'.png')) as im:
            ids=np.asarray(im)
        if ids.shape!=frame.shape[:2]:
            raise ValueError('ID grid and film gate differ')
        lum=frame[:,:,:3].mean(2)
        for tag,j in ((10,0),(20,1)):
            row=counts[pair+j]
            if row['frame']!=round(v['t']*24) or row['eye']!=('R','L')[j]:
                raise ValueError('Stale eye registration: '+k)
            item=dict(name=k,side=row['eye'])
            # Only test features with a usable interior. One pixel to erode
            # both sides of the boundary for MSAA and a narrow iris rim.
            for part,weight,match in (('white',(ids==tag)|(ids==tag+1),lum>180.),
                                      ('pupil',ids==tag+3,lum<105.)):
                core=binary_erosion(weight,structure=np.ones((3,3),bool))
                count=int(core.sum())
                score=float(match[core].mean()) if count>=16 else None
                item[part]=dict(core_px=count,raw_fraction=score)
                if part=='pupil' and count>=16:
                    ink=expected_pupil(record,row,core,models[row['eye']])
                    agree=(match[core]==ink)
                    score=float(agree.mean())
                    item[part].update(expected_glints=int((~ink).sum()),raw_ink_px=int(match[core].sum()),
                        matched_glints=int((agree&~ink).sum()),matched_ink=int((agree&ink).sum()))
                item[part]['agreement']=score
                if score is not None and score<(.72 if part=='white' else .53):
                    result['findings'].append(f"{k} {row['eye']} {part}: inspect ink/pose alignment")
            result['eyes'].append(item)


def boards(folder,record,out):
    poses=record['visibility']['frames']
    cols=4
    w,h=465,176
    views=record['visibility']['views']
    if views!=12:
        raise ValueError("Expected the Kite view schedule")
    for f in poses:
        page=Image.new('RGB',(w*cols+68,3*(h+48)+148),PAPER)
        g=ImageDraw.Draw(page)
        text(g,34,27,'KITE   /   HEAD-LOCKED EYE DETAILS',33)
        text(g,page.width-34,35,f'GLB     /     F{f:02d}    AT    24 FPS',21,RED,'ra')
        g.line((34,86,page.width-34,86),fill=INK,width=2)
        samples=[x for x in record['visibility']['rows'] if x['frame']==f and x['eye']=='R']
        for i,s in enumerate(samples):
            x=34+w*(i%cols)
            y=110+(h+48)*(i//cols)
            with Image.open(folder/'eye-views'/f'eye-{f:02d}-{i:02d}.png') as src:
                tile=src.convert('RGBA')
                tile.thumbnail((w-6,h),Image.Resampling.LANCZOS)
            page.paste(tile,(x+(w-tile.width)//2,y+(h-tile.height)//2),tile)
            text(g,x+w/2,y+h+9,'Y %+d    P %+d    R %+d'%(s['yaw'],s['pitch'],s['roll']),18,TEAL,'ma')
        page.save(out/f'F{f:02d}.png')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--native',type=Path,help='Matching colour-only gates from a cold-opened Blender file')
    args=cli.parse_args()
    check=read(args.folder/'check/audit.json')
    if not check['ok']:
        cli.error("Resolve structural findings first")
    args.out.mkdir(exist_ok=False,parents=True)
    r=dict(paired={},brows={},eyes=[],findings=[])
    registration(args.folder,check,r,native=args.native)
    eyes(args.folder,check,r,read(args.plan))
    boards(args.folder,check,args.out)
    r['ok']=not r['findings']
    (args.out/'film-check.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(len(r['paired']),'paired windows;',len(r['eyes']),'eye tests;',len(r['findings']),'findings')
    print(*r['findings'][:10],sep='\n')
    raise SystemExit(int(not r['ok']))


if __name__=='__main__':
    main()
