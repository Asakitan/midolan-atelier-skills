"""Read back the Aster correction without relaxing the earlier ridge isolation test."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from ridge_guard import Guard,rig,blocks,POS,SCALAR,UV
from reproject import Study,neutral,lip,read,save
from charbuild.delivery import tracks,pose
from charbuild.surfaces import closest_point
from charfit.frontal import frontal
from charfit.marks import _serial
from front_field import anchors
from style_pair import profile


def neck_sweep(study):
    """Direct closest triangle per half tick. Do not treat neck/head seating as a free pass."""
    scene=study.scene
    ch=tracks(scene.source,scene.source.doc['animations'][0],scene.nodes,scene.defaults)
    neck,f=study.rest[study.ids['Neck']]
    time=np.arange(1.,97.01,.5)
    paths=[]
    for fr in time:
        state,_=pose(scene.nodes,scene.defaults,{},{},ch,fr/24.)
        def motion(tag):
            key=study.ids[tag]
            return state[key]@np.linalg.inv(study.neutral[key])
        r=np.linalg.inv(motion('Base'))@motion('Head')
        paths.extend([r[:3,:3]@study.eyes[s].center+r[:3,3]/study.unit for s in 'RL'])
    _,dist,_,_=closest_point(np.array(paths),neck/study.unit,f)
    result={}
    for j,s in enumerate('RL'):
        eye=study.eyes[s]
        g=dist[j::2]-eye.radius
        result[s]=dict(samples=len(g),minimum_U=g.min(),at=time[np.argmin(g)],
                       outside_seat_U=g.min()-eye.margin)
    return result


def body(st,g,target):
    origin,D=neutral(st)
    v,f=st.rest[st.face_id]
    v=v/st.unit
    height=origin[1]-np.min(v[:,1])
    face=[]
    surround=[]
    for key,i in st.ids.items():
        if i not in st.rest or key.startswith(('Stroke.','Cornea.')):
            continue
        p,tri=st.rest[i]
        p=p/st.unit-origin
        if key.startswith(('Face','Globe.')):
            face.append((p,tri,1))
        elif p[:,1].max()>-height:
            surround.append((p,tri,10))
    rows=profile((v-origin,f),face,surround,height,D)
    # Observations are used to judge a correction, not as unseen validation.
    obs=target['rows']
    for r,o in zip(rows,obs,strict=True):
        if r['q']!=o['q']:
            raise ValueError('Match the original stations before scoring')
        r['framing_error_H']=r['visible_H']-o['width_H']
        r['type']='framing' if o['censored'] else 'exposed'
    g.test('Incomplete orbital contours',all(v['framed_U'][0]<0<v['framed_U'][1] for v in rows))
    result=dict(samples=rows,D_U=D,H_U=height,
                facial_width_rms_H=np.mean([v['framing_error_H']**2 for v in rows])**.5,
                neck=neck_sweep(st))
    return result


def compare(a,b,marks):
    g=Guard()
    rig(g,a,b)
    allowable={'Face','Neck'}|{key+'.'+s for key in ('Hook','Temple','Tuck','Under','Ear')for s in 'LR'}
    regions={}
    for key,i in a.ids.items():
        if i not in a.rest:
            continue
        before,ja,ia,ka,wa=blocks(a,key)
        after,jb,ib,kb,wb=blocks(b,key)
        if before.keys()!=after.keys() or ja!=jb or ka!=kb:
            raise ValueError('Primitive, bone or morph identity changed: '+key)
        g.delta('inverse_bind',ia,ib,key)
        g.delta('morph_weights',wa,wb,key)
        allow=key.removeprefix('Stroke.') in allowable
        for tag,(off,t,old) in before.items():
            loc,f,new=after[tag]
            if not np.array_equal(t,f) or off!=loc or new.keys()!=old.keys():
                raise ValueError('Unexpected triangulation or attributes: '+key+' / '+tag)
            strict=not allow or (key=='Face' and tag!='Brows and blush')
            for k,value in old.items():
                if k.endswith('NORMAL') and allow:
                    continue
                if k=='POSITION' and not strict:
                    continue
                tol=UV if k.startswith('TEXCOORD') else SCALAR
                g.delta(k,value,new[k],key+' / '+tag,tol)
        p,q=a.rest[i][0]/a.unit,b.rest[b.ids[key]][0]/b.unit
        if key in allowable:
            # The sparse relaxations index editable vertices, not split GLB
            # corners. Remap only after applying them on the unsplit cage.
            source=a.xyz[a.ordered] if key=='Face' else p
            expected=anchors(key,source,b.plan['design']['front_fit'])
            if key=='Face':
                g.test('Same split correspondence',np.array_equal(a.bind,b.bind))
                expected=expected[b.bind]
            g.delta('chart_transport_U',q,expected,key,POS)
            regions[key]=np.max(abs(q-p),axis=0)
    before,after=a.xyz[a.ordered],b.xyz[b.ordered]
    g.delta('fixed_YZ_U',before[:,1:],after[:,1:],tol=POS)
    g.delta('axis_U',before[abs(before[:,0])<.1],after[abs(before[:,0])<.1],tol=POS)
    for name in 'RL':
        g.delta('aperture_U',a.xyz[a.aperture[name]],b.xyz[b.aperture[name]],name,POS)
    last=lip(b,b.xyz)
    for k,v in lip(a,a.xyz).items():
        g.delta('lip_U',v,last[k],k,POS)
    result=g.report
    result['schema']='frontal-revision/1'
    result['peak_U']=regions
    result['original'],result['edited']=[body(st,g,marks)for st in (a,b)]
    g.test('Eye / throat contact',all(q['outside_seat_U']>POS for q in result['edited']['neck'].values()))
    g.test('Ruler consistency',abs(result['original']['D_U']-result['edited']['D_U'])<POS)
    g.test('No measured improvement',result['edited']['facial_width_rms_H']<result['original']['facial_width_rms_H'])
    result['ok']=not g.errors
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('chosen',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    target=frontal(read(HERE.parents[2]/'anime-character-drawing/examples/front-judgement.json')['records']['f1'])
    a,b=[Study(read(k/'plan.json'),k/'Kite.glb')for k in (args.source,args.chosen)]
    summary=compare(a,b,target)
    save(args.out,_serial(summary))
    for key in ('original','edited'):
        row=summary[key]
        print(key,'width RMS (H)',row['facial_width_rms_H'],'neck gaps (U)',row['neck'])
    print('Findings:',summary['errors'][:8])
    raise SystemExit(int(not summary['ok']))
