"""Locked-art reprojection, from the actual exported Kite triangles, not the paper plan.

The automatic labels below are specific to this mesh, texture and topology.
The head is measured without hair. Report foreground occlusion separately.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'lowpoly-character/scripts'),str(PAIR/'anime-character-drawing/scripts')]
from audit import Study
from charbuild.observables import aperture_circle, intercept, lift_uv
from charbuild.visibility import section, head_window, front_map
from charfit.evidence import outline_edges, support_arc, evidence, stages, frozen_views
from charfit.inverse import camera
from charfit.camera import rotation
from charfit.traces import project


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p,data):
    with p.open('x',encoding='utf8',newline='\n') as fp:
        json.dump(data,fp,ensure_ascii=False,allow_nan=False,indent=2,
                  default=lambda x:x.tolist())
        fp.write('\n')


def lip(study, xyz):
    """Measure the actual ink endpoints and middle through glTF UVs.

    The portrait primitive uses a single external-free base texture. Use
    the local mouth ROI of this chart only, never a global ink threshold.
    """
    src=study.scene.source
    mesh=src.doc['meshes'][study.scene.nodes[study.face_id][0]['mesh']]
    prim=mesh['primitives'][0]
    mat=src.doc['materials'][prim['material']]['pbrMetallicRoughness']
    tex=src.doc['textures'][mat['baseColorTexture']['index']]
    img=src.doc['images'][tex['source']]
    with Image.open(io.BytesIO(src.view(img['bufferView']))) as im:
        rgb=np.asarray(im.convert('RGB'))
    h,w=rgb.shape[:2]
    r,c=np.nonzero((rgb[:,:,0]<110)&(np.arange(h)[:,None]>.79*h)&
                   (np.abs(np.arange(w)[None,:]/w-.5)<.05))
    if not len(c) or np.diff(np.unique(c)).max()>1:
        raise ValueError('Recheck ink ROI and mouth chart')
    keys=np.array([[u,np.mean(r[c==u])] for u in (min(c),(min(c)+max(c))//2,max(c))])
    uv=src.array(prim['attributes']['TEXCOORD_0'])
    tri=src.array(prim['indices']).reshape(-1,3)
    q=lift_uv((keys+.5)/[w,h],uv,xyz[:len(uv)],tri,tolerance=study.eps)
    return dict(zip(('mouth.R','mouth','mouth.L'),q[np.argsort(q[:,0])]))


def iris(study,parts,name):
    p,f=parts[study.ids['Cornea.'+name]]
    return aperture_circle(p,f,snap=study.eps/4,tolerance=study.eps)


def neutral(study):
    """Use the measured iris chord ruler. Never rescale individual landmarks."""
    _,_,part=study.get(1)
    x=np.array([iris(study,part,k)[0] for k in ('R','L')])
    delta=x[1]-x[0]
    # The ruler is explicitly projected frontal spacing. Do not yaw away
    # a genuine near/far asymmetry of the old design.
    if abs(delta[1])>study.eps or delta[0]<=0:
        raise ValueError('Kite assumes a frontal neutral eye pair; register a new local frame')
    return x.mean(0),float(delta[0])


def geometry(study,part,origin,D,cam,closed):
    xyz,f=part[study.face_id]
    def norm(v):
        return (v-origin)/D
    def pixels(v):
        return cam.project(norm(v))
    raw=lip(study,xyz)
    face=norm(xyz)
    # Centre of the lowest supporting vertices, not the outer ink hull.
    chin=xyz[xyz[:,1]<xyz[:,1].min()+study.eps]
    raw['chin']=chin.mean(0)
    tri=f[~study.wall]
    # The bridge and nose are central contour extrema, not color thresholds.
    profile,_=section(face,tri,[1,0,0],0.)
    line=profile.reshape(-1,3)
    blade=line[(line[:,2]>0.)&(line[:,1]>-.37)&(line[:,1]<-.08)]
    raw['nose']=blade[np.argmax(blade[:,2])]*D+origin
    brow,_=section(face,tri,[0,1,0],0.)
    front=brow.reshape(-1,3)
    raw['root']=front[np.argmax(front[:,2])]*D+origin
    neck,index=part[study.ids['Neck']]
    for height,loc in ((-.855,'neck'),(-.873,'neck_front')):
        segments,_=section(norm(neck),index,[0,1,0],height)
        if len(segments):
            x=segments.reshape(-1,3)
            if loc=='neck':
                raw['neck.R']=x[np.argmin(x[:,0])]*D+origin
                raw['neck.L']=x[np.argmax(x[:,0])]*D+origin
            else:
                raw[loc]=x[np.argmax(x[:,2])]*D+origin
    crossed={}
    a=np.deg2rad(cam.roll)
    along=np.array([np.cos(a),np.sin(a)])
    pts={}
    for k,sgn in [('L',1),('R',-1)]:
        pair=xyz[study.aperture[k]]
        raw['in.'+k],raw['out.'+k]=pair[0,[0,-1]]
        if closed:
            continue
        center,axis,rim_r,ring=iris(study,part,k)
        raw['pupil.'+k]=center
        raw['disk_inner.'+k]=ring[np.argmin(sgn*ring[:,0])]
        raw['disk_outer.'+k]=ring[np.argmax(sgn*ring[:,0])]
        for label,line in zip(('up.'+k,'low.'+k),pixels(pair)):
            pts[label],crossed[label]=intercept(line,pixels(center),along)
    for k,v in raw.items():
        pts[k]=pixels(v)
    return pts,crossed,face


def support_visibility(study,groups,origin,D,cam,view,curves,*,density=384):
    """Which expected skin arcs actually read through the new hairstyle?

    Test one grid cell *inward*, never a projected vertex just outside the
    half-open raster. Do not remove any point from geometric error scores.
    """
    n=4*density
    center=cam.project([0.,.35,-.75])
    def cast(group):
        v,f,tag=group
        return front_map(((v-origin)/D)@cam.R.T,f,tag,(n,n),density*cam.scale,
                         (n-1)/2+density*(np.asarray(cam.principal)-center))
    _,db=cast(groups[0])
    _,dg=cast(groups[2])
    out={}
    for name,curve in curves.items():
        line=view['traces'][name]
        feet=project(line['xy'],curve).point
        delta=center-feet
        unit=delta/np.linalg.norm(delta,axis=1)[:,None]
        x,y=np.rint((feet-center)*density+(n-1)/2+2.*unit).astype(int).T
        if min(x.min(),y.min())<0 or max(x.max(),y.max())>=n:
            raise ValueError('Move occlusion window to include the observed arcs')
        base=db[y,x]
        visible=np.isfinite(base)&(base>=dg[y,x])
        out[name]=dict(samples=len(x),seen=int(visible.sum()),miss=int((~np.isfinite(base)).sum()),
                       foreground=int((np.isfinite(base)&~visible).sum()))
    return out


def indexed_frame(view,design=None):
    """Known expressive keys only. Both renderers sample the same time."""
    blink=view.get('closure',0.)
    closed=view.get('closed',False)
    if (design and design.get('settle') and blink==design['settle'] and
            view.get('glb_frame')==49 and not closed and 'look_deg' not in view):
        return 49
    if blink not in (0.,.5) or (blink and closed):
        raise ValueError('Kite supports open, half or fully closed study windows')
    if view.get('role')=='aligned':
        frame=view['glb_frame']
        if closed or blink or frame not in range(107,198,10) or 'look_deg' not in view:
            raise ValueError('Unexpected gaze study key')
        return frame
    if 'look_deg' in view:
        from windows import targets
        frame=view['glb_frame']
        diagonals=design and design.get('diagonals')
        sample=(55<=frame<=67) or (diagonals and frame in (52,70))
        if blink or closed or not sample or not np.allclose(targets(frame,diagonals),view['look_deg']):
            raise ValueError('Unknown edition eye action or an incompatible blink')
        return frame
    return 31 if closed else (29 if blink else 1)


def expression_parts(study,frame,reset_eyes=False):
    """Optional declared mix of two delivered channels: lids and gaze.

    F29 is the half-shut knot during a turn. For a half-shut drawing with
    neutral gaze, retain those morphs and replace only the four rigid eye
    parts in *head* space. No mesh or image is deformed in screen space.
    """
    _,h,part=study.get(frame)
    if reset_eyes:
        _,_,rest=study.get(1)
        for name in ('Globe.R','Globe.L','Cornea.R','Cornea.L'):
            index=study.ids[name]
            part[index]=rest[index]
    return h,part


def inspect(study,spec,solution,band):
    O,D=neutral(study)
    windows=[]
    crops={}
    data={}
    poses={}
    for v in spec['views']:
        k=v['id']
        cam=camera(solution['stages']['joint']['scores'][k]['pose'])
        if cam.distance:
            raise ValueError('Kite comparison requires orthographic artwork')
        closed=v.get('closed',False)
        blink=v.get('closure',0.)
        frame=indexed_frame(v,study.plan['design'])
        if frame not in poses:
            h,part=expression_parts(study,frame,blink==.5)
            poses[frame]=(h,part,study.panels(part))
        h,part,groups=poses[frame]
        pts,crossed,face=geometry(study,part,O,D,cam,closed)
        edges=outline_edges(cam.project(face[study.ordered]),study.bind[study.tri])
        interior=cam.project([0.,.25,-.71])
        curves={key:support_arc(edges,row['xy'],interior,step=.002,pad=.18)
                for key,row in v['traces'].items() if row['kind']=='skin'}
        data[k]=evidence(v,pts,curves,band=band)
        data[k]['rim_intercept']=crossed
        data[k]['foreground']=support_visibility(study,groups,O,D,cam,v,curves)
        # One physical window per head, same scale in model D for all angles.
        a=np.array([0.,.52,-.72])
        span=3.70
        focus=cam.project(a)
        anchor,angles=head_window(h,(O+a*D)*study.unit,cam.R)
        if not np.allclose(rotation(*angles)@h[:3,:3],cam.R,atol=1.e-6):
            raise ValueError('Camera transfer drift')
        windows.append(dict(name=k,clip=0,t=frame/24,yaw=angles[0],pitch=angles[1],roll=angles[2],
                            anchor=anchor.tolist(),span=span*D*study.unit,size=[800,800]))
        if blink==.5:
            windows[-1]['eyes_neutral']=True
        crops[k]=dict(center=focus.tolist(),span=span*cam.scale)
    if study.errors:
        raise ValueError(study.errors)
    return dict(origin_U=O.tolist(),D_U=D,views=data,windows=windows,crops=crops)

def figure_windows(plan):
    """All four orthographic windows in the same standing-grid units."""
    c=plan['design']['calibration']
    unit=plan['meters_per_unit']*c['unit_per_grid']
    eye=plan['design']['figure']['frame']['eye']
    for name,yaw in [('paper-front',0),('paper-side',-90),('paper-back',180),('paper-return',90)]:
        yield dict(name=name,clip=0,t=1/24,yaw=yaw,pitch=0,roll=0,
                   anchor=[0.,(eye-444.)*unit,0.],span=900.*unit,size=[612,1620])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--external',type=Path,help='New source marks for camera-only registration')
    cli.add_argument('--control',type=Path,nargs=2,metavar=('OLD_PLAN','OLD_GLB'))
    args=cli.parse_args()
    solution=read(args.solution)
    spec=read(PAIR/'anime-character-drawing/examples/atelier_measurements.json')
    plan=read(args.plan)
    if plan.get('design',{}).get('calibration',{}).get('keys')!=solution['stages']['joint']['params']:
        cli.error('Kite must use this solution. Do not compare stale paper or synthetic data as measured.')
    # Constant width defined BEFORE checking overlap. Isolate sensitivity
    # to line scale by also retaining the continuous directed P95 errors.
    band=.020
    if args.external:
        spec,solution=frozen_views(spec,solution,read(args.external))
    stages_data=stages(spec,solution,band=band)
    report=dict(schema='portrait-evidence/1',stages=stages_data,band=band,
                roles={v['id']:v['role'] for v in spec['views']},
                notes=['Art coordinates use the ruler of each source image.',
                       'The pose is copied exactly from the joint solution on the measured case.',
                       'Only shared skin landmarks on Kite are tested; twin locks and costume differ.',
                       'Observed arc to uninked head. Foreground counted separately, not masked in scoring.',
                       'Line-band IoU is a mean over exposed arcs. It is NOT whole-mask IoU.',
                       'A test or mirror inspection is not optimizer input or a fresh blind study.'])
    if args.control:
        prev,asset=args.control
        report['control']=inspect(Study(read(prev),asset),spec,solution,band)
    report['mesh']=inspect(Study(plan,args.glb),spec,solution,band)
    if not args.external:
        report['mesh']['windows']+=list(figure_windows(plan))
    else:
        report['external_poses']={k:q['pose'] for k,q in solution['stages']['joint']['scores'].items()}
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'registered.json',report['mesh']['windows'])
    save(args.out/'report.json',report)
    groups=dict(stages_data)
    if args.control:
        save(args.out/'control.json',report['control']['windows'])
        groups['control']=report['control']['views']
    groups['mesh']=report['mesh']['views']
    with (args.out/'scores.csv').open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['stage','view','role','n_free','rms_px','rms_local_ruler','rms_sigma',
                    'arc_p95_px','arc_p95_local_ruler','mean_arc_iou','not_comparable'])
        for a,b in groups.items():
            for k,r in b.items():
                w.writerow([a,k,report['roles'][k],r['n_free'],r['rms_px'],r['rms'],r['rms_sigma'],
                            r['p95_px'],r['p95'],r['mean_arc_iou'],' '.join(r['ignored'])])
    for k,r in groups['mesh'].items():
        print(f"{k:12s} {r['n_free']:2d} free  {r['rms_px']:5.2f} px  "
              f"arc P95 {r['p95_px']:5.2f} px  band IoU {r['mean_arc_iou']:.3f}")


if __name__=='__main__':
    main()
