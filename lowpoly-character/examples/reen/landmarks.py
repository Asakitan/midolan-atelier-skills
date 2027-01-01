"""Blind gates on the existing Reen; no writes to the model or camera sweep."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(PAIR/'anime-character-drawing/scripts'),str(PAIR/'lowpoly-character/scripts')]
from charbuild.observatory import Edition,read,save
from charbuild.gauge import neutral,observed,eye_line,evaluate,similarity,rms
from charbuild.visibility import section
from charfit.corrective import registered_pose


def faces(ed,records):
    subject=neutral(ed)
    results={}
    for key in ('Rf','Ra','Rb'):
        obs=records[key]
        s=obs['yaw_sign']
        _,D,_=eye_line(obs)
        pose=[]
        sensitivity=None
        if s:
            pose=[k for k in ('chin','out.L','out.R') if obs['marks'].get(k)]
            inputs=[(subject.markers[k],observed(obs,k),max(obs['marks'][k][1],.020*D)) for k in pose]
            points=[observed(obs,'pupil.'+i)for i in 'RL']
            ends=sorted((s*10.,s*60.))
            cam,sensitivity=registered_pose(subject.eyes(),points,inputs,
                bounds=([ends[0],-20.],[ends[1],20.]),prior=([s*30.,0.],[12.,8.]),angle_window=12.)
        else:
            cam=similarity(obs,subject.eyes())
        score=evaluate(subject,obs,cam,D,anchors=pose,exclude_chin=bool(s))
        score.update(sensitivity=sensitivity,controls=['pupil.R','pupil.L']+pose)
        # Report the central coloured chord as well as aperture height. Do not
        # infer pigment behind a lock or a whole new eye from an outer tip.
        sizes={}
        for side in 'RL':
            j=score['rows'][side][2]
            u,v=obs['iris'][side][2]
            sizes[side]=dict(observed=np.linalg.norm(np.subtract(v,u)),
                predicted=np.linalg.norm(np.subtract(*j['pixels'])) if j else None)
        if s and all(x['predicted']for x in sizes.values()):
            near,far='RL' if s>0 else 'LR'
            score['far_over_near']={k:sizes[far][k]/sizes[near][k] for k in ('observed','predicted')}
        score['widths']=sizes
        results[key]=score
    return results


def rear(ed,record):
    # Standing sheet, rear +180; the centre of both foot support runs
    # determines translation. Neither scale nor vertical proportions are fit.
    p=ed.frame(1)
    floor=ed.plan['design']['axes']['v0']-ed.plan['design']['floor']
    height=ed.plan['design']['floor']-ed.plan['design']['cap']
    mid=[]
    for side in 'LR':
        foot=p['Leg.'+side][0]
        xb=foot[abs(foot[:,1]-floor)<=ed.epsilon,0]
        mid.append((xb.max()+xb.min())*.5)
    offset=np.mean([observed(record,'sole.'+s) for s in 'LR'],0)+[np.mean(mid),floor]
    heights={}
    def read_y(name,val):
        mark=observed(record,name)
        heights[name]=dict(y=val,error=val-mark[1])
    for s in 'LR':
        arm=p['Sleeve.Bell.'+s][0]
        leg=p['Leg.'+s][0]
        read_y('shoulder.'+s,offset[1]-arm[:,1].max())
        read_y('sleeve_low.'+s,offset[1]-arm[:,1].min())
        # Follow the furthest shank S-turn below the coat, above the ankle.
        y=offset[1]-leg[:,1]
        select=leg[(y>offset[1]-p['Wrap.OpenBack'][0][:,1].min())&(y<offset[1]-floor-.1*height)]
        high=select[np.argmax(abs(select[:,0])),1]
        read_y('shin.'+s,offset[1]-high)
        read_y('sole.'+s,offset[1]-leg[:,1].min())
    read_y('coat_low',offset[1]-p['Wrap.OpenBack'][0][:,1].min())
    by_body={k:q for k,q in p.items() if not k.startswith(('Stroke.','Globe.','Cornea.'))
             and ed.carrier(k)=='Base'}
    table=[]
    errors=[]
    extra=[]
    for row in record['fixed']:
        pts=[]
        for key,(v,t) in by_body.items():
            edge,_=section(v,t,[0.,1.,0.],offset[1]-row['v'])
            if len(edge):
                x=offset[0]-edge[:,:,0]
                pts.extend([(x.min(),key),(x.max(),key)])
        obs=row.get('observed',row['outer'])
        a,b=min(pts),max(pts)
        dx=[v-k if k is not None else None for v,k in zip((a[0],b[0]),obs)]
        errors.extend(x for x in dx if x is not None)
        if 'supplemental_left' in row:
            extra.append(a[0]-row['supplemental_left'])
        table.append(dict(v=row['v'],left=a,right=b,expected=obs,residual=dx))
    major=[v['error'] for k,v in heights.items()if not k.startswith('sole')]
    sole=max(abs(v['error']) for k,v in heights.items()if k.startswith('sole'))
    assess=lambda e:dict(rms_H=rms(e)/height,p95_H=np.percentile(abs(np.array(e)),95)/height,n=len(e))
    local=assess(errors)
    issues=[]
    for label,value,test in [('edge',local['rms_H'],.012),('tail',local['p95_H'],.025),
            ('major',rms(major)/height,.018),('ground',sole,1.5)]:
        if value>test:
            issues.append(label)
    return dict(axes=offset,anchors=heights,rows=table,height=height,primary=local,
                extra_U=extra,including_supplement=assess(errors+extra),sole_registration_U=sole,
                major_rms_H=rms(major)/height,failures=issues)


def run(ed,book):
    measured=faces(ed,book)
    for k,row in measured.items():
        scale=row['D_px']
        print(k,'yaw',round(row['pose']['yaw'],2),'marks/P95/iris in D',
              np.round(np.array([row['marks_rms_px'],row['skin']['P95_px'],row['iris_rms_px']])/scale,4),
              row['failures'],row['missing'])
    body=rear(ed,book['Rr'])
    print('Rr edge',body['primary'],'major',body['major_rms_H'],body['failures'])
    return dict(results=measured,standing=body,ok=not body['failures'] and not any(
                r['failures'] for r in measured.values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    obj=Edition(read(args.folder/'plan.json'),args.folder/'Reen.glb')
    report=run(obj,read(HERE/'verification.json'))
    save(args.out,report)
    raise SystemExit(int(not report['ok']))
