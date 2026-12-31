"""Compare held columns of lash ink and visible iris rows to a delivered GLB.

This is a local within-portrait test. The contour and lid points were not used
by the inverse solver. Pupil spacing, central height and diameter WERE used.
"""
import argparse
from pathlib import Path

import numpy as np

from reproject import Study, neutral, camera, read, save, PAIR
from audit import EYE
from charbuild.visibility import front_map


def summary(data):
    q=np.array(data,float)
    if not len(q):
        return None
    return dict(n=len(q),mean=float(np.mean(q)),mae=float(np.mean(abs(q))),
                rms=float(np.sqrt(np.mean(q*q))),p95=float(np.percentile(abs(q),95)))


def check(study,pose,data,*,frame=1):
    O,D=neutral(study)
    _,_,parts=study.get(frame)
    cam=camera(pose)
    if cam.distance or abs(cam.yaw)>1. or abs(cam.pitch)>1.:
        raise ValueError('The selected samples need frontal orthography')
    ruler=data['ruler_px']
    units=6
    sx=ruler*units
    # Choose the first test row as an exact raster centre. All subsequent
    # observed y differences are integer multiples of a source pixel.
    ys=[y for v in data['eyes'].values() for y,*_ in v['disk']]
    row0=min(ys)-1./ruler
    m=int(np.ceil(sx))
    shape=(2*m+1,int(np.ceil((max(ys)-row0)*sx))+2)
    def stamp(group):
        v,f,labels=group
        return front_map(((v-O)/D)@cam.R.T,f,labels,shape,sx*cam.scale,
                         [m,sx*(-row0)]+sx*np.asarray(cam.principal))
    body,_,front,*_=study.panels(parts)
    tags,depth=stamp(body)
    _,fg=stamp(front)
    tags[depth<fg]=0
    out=dict(upper=[],disk=[],absent=[],frame=frame,grid_px=1./units)
    a,b=[],[]
    for k,info in data['eyes'].items():
        rim=parts[study.face_id][0][study.aperture[k][0]]
        xy=cam.project((rim-O)/D)
        if xy[-1,0]<xy[0,0]:
            xy=xy[::-1]
        if np.any(np.diff(xy[:,0])<=0):
            raise ValueError('Upper edge is not single valued in the requested view')
        for x,y in info['upper']:
            if x<xy[0,0] or x>xy[-1,0]:
                out['absent'].append([k,'upper',x])
                continue
            y1=np.interp(x,xy[:,0],xy[:,1])
            delta=(y1-y)*ruler
            a.append(delta)
            out['upper'].append(dict(side=k,observed=[x,y],rim_y=float(y1),delta_px=float(delta)))
        for y,u,v in info['disk']:
            j=round((y-row0)*sx)
            if abs(j-(y-row0)*sx)>.001:
                raise ValueError('Provide registered integer rows or change the sampling gate')
            pixels=np.flatnonzero((tags[j]==EYE[k]+2)|(tags[j]==EYE[k]+3))
            if not len(pixels):
                out['absent'].append([k,'disk',y])
                continue
            uv=(pixels[[0,-1]]+np.array([-.5,.5])-m)/sx
            delta=(uv-[u,v])*ruler
            b.extend(delta.tolist())
            out['disk'].append(dict(side=k,observed=[y,u,v],edges=uv.tolist(),delta_px=delta.tolist()))
    out['upper_px']=summary(a)
    out['disk_px']=summary(b)
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('solution',type=Path)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--control',type=Path,nargs=2,metavar=('PLAN','GLB'))
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    obs=read(PAIR/'anime-character-drawing/examples/eye_samples.json')
    stage=read(args.solution)['stages']['joint']
    plan=read(args.plan)
    if stage['params']!=plan['design']['calibration']['keys']:
        cli.error('Not the calibrated plan')
    pose=stage['scores'][obs['source']]['pose']
    report=dict(samples=obs['source'],ruler_px=obs['ruler_px'],reading_px=obs['uncertainty_px'],
        scope=['White-to-ink vs geometric aperture edge, not the same optical boundary.',
               'Dark disc vs projected pigment footprint before the outline hull, after hair.',
               'Independent columns/rows on a fit image, NOT another view or a second subject.',
               'Missing intersections are reported separately, never counted as zero.'])
    pairs={'mesh':(args.plan,args.glb)}
    if args.control:
        pairs['control']=args.control
    for name,(source,path) in pairs.items():
        subject=Study(read(source),path)
        frame=49 if subject.plan['design'].get('settle') else 1
        row=check(subject,pose,obs,frame=frame)
        if frame!=1:
            report[name+'_open']=check(subject,pose,obs,frame=1)
        report[name]=row
        print(name,'upper / pigment RMS (native px):',
              *[round(row[q]['rms'],3) if row[q] else 'missing' for q in ('upper_px','disk_px')],
              'absent:',len(row['absent']))
    save(args.out,report)


if __name__=='__main__':
    main()
