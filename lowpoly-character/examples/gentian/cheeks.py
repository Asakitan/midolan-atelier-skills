"""Read back two actual exports, not two analytic or hand-resized faces."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'anime-character-drawing/scripts'),str(ROOT/'lowpoly-character/scripts')]
from charbuild.observatory import Edition,draw,EYE,read,save

PAPER='#FAF9F6'
INK='#282536'
COLD='#136D78'
WARM='#C65443'
LINE='#D8D7D9'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def controls(a,b):
    change={}
    require(a.meshes==b.meshes and np.array_equal(a.bind,b.bind),'Different cut or vertex order')
    for name in sorted(a.meshes):
        v,f=a.rest[name]
        p,t=b.rest[name]
        require(np.array_equal(f,t),'Re-triangulated: '+name)
        peak=np.max(np.abs(v-p))
        if peak:
            change[name]=peak
    require(set(change)=={'Face','Stroke.Face'},'Expected face and its pen only')
    pts=a.p[a.back]
    delta=b.p[b.back]-pts
    keep=np.r_[a.book.keys['L'][0],a.book.keys['R'][0]]
    require(np.all(delta[:,1:]==0.) and np.all(delta[keep]==0.),'Aperture or YZ shift')
    field=b.plan['design']['cheek']
    h=field['eye_y']-field['chin_y']
    core=(abs(pts[:,0])<=field['core']) | (pts[:,1]>=b.plan['design']['cut']['levels'][0] + b.epsilon)
    require(np.all(delta[core]==0),'Moving core')
    move=abs(delta[:,0])>1.e-5*a.D
    where=pts[move]
    table=[]
    for j,y in enumerate(np.asarray(b.plan['design']['skull'])[:,0]):
        if not field['chin_y']+b.epsilon<y<0:
            continue
        l,r=a.latitude(y)
        x,z=b.latitude(y)
        table.append(dict(y=y,q=-y/h,width_A=r-l,width_B=z-x,
                    left=x-l,right=r-z,reduction=1.-(z-x)/(r-l)))
    return dict(registered_instances=len(a.meshes),changed_U=change,
                peak_ratio=max(row['reduction'] for row in table),
                span_Y=[where[:,1].min(),where[:,1].max()],shifted=int(move.sum()),
                unchanged_mobile_vertices=len(keep),height=h,stations=table)


def check_eye_pose(a,b,frame):
    before=a.frame(frame)
    after=b.frame(frame)
    for name in EYE:
        for mesh in ('Globe.'+name,'Cornea.'+name):
            require(np.array_equal(before[mesh][0],after[mesh][0]),'Eye rotation: '+name)
        require(np.array_equal(before['Face'][0][a.rims[name]],after['Face'][0][b.rims[name]]),
                'Moving corners or lid path: '+name)
    return a.panel(before),b.panel(after)


def maps(key,study,v,raw,zoom):
    ref=v['name']
    n,m=v['size']
    anchor=np.array(v['anchor'])/study.u
    scale=max(n,m)/v['span']*study.u
    at=np.array([(n-1.)*.5,(m-1.)*.5])-anchor[:2]*scale*[1.,-1.]
    angles=(v['yaw'],v['pitch'],v['roll'])
    ids=draw(raw,angles,scale,(n,m),at)[0]
    bare=study.skin_lines(angles,(n,m),scale,at)
    # Report the human skin outline, not the full silhouette with hair.
    z=study.plan['design']['cheek']['chin_y'] if key=='B' else study.plan['design']['skull'][0][0]
    y0=max(0,int(at[1]-scale*study.D*.35))
    y1=min(m,int(at[1]+scale*(-z+study.D*.4)))
    left=np.argmax(bare,axis=1)
    right=n-1-np.argmax(bare[:,::-1],axis=1)
    valid=bare.any(axis=1)&(np.arange(m)>=y0)&(np.arange(m)<y1)
    if not valid.any():
        raise ValueError('Missing face in '+ref)
    return dict(raw=ids,spans=np.c_[left,right],valid=valid,scale=scale,at=at,zoom=zoom)


def expose(a,b,views):
    rows=[]
    masks={}
    cache={}
    for v in views:
        name=v['name']
        if name.startswith('stand'):
            continue
        f=round(v['t']*24.)
        if f not in cache:
            cache[f]=check_eye_pose(a,b,f)
        before,after=cache[f]
        x=maps('A',a,v,before,1)
        y=maps('B',b,v,after,1)
        k=x['valid']&y['valid']
        diff=(x['spans']-y['spans'])[k]
        visible=(x['raw']>=10)|(y['raw']>=10)
        lost=int(np.sum(visible & (x['raw']!=y['raw'])))
        require(lost==0,'Visible pixels changed on '+name)
        counts={s:int(((y['raw']>=level)&(y['raw']<=level+2)).sum()) for s,level in EYE.items()}
        rows.append(dict(view=name,frame=f,max_edge_px=int(abs(diff).max()),
                  rms_D=np.sqrt(np.mean(diff**2))/(x['scale']*b.D),eye_samples=counts,
                  changed_eye_samples=lost))
        masks[name]=(x,y)
    return rows,masks


def board(roots,report,masks,names,dest,*,size,span):
    W,H=size
    gap=18
    tile=3*W+gap*2+80
    page=Image.new('RGB',(tile,186+(H+53)*len(names)+64),PAPER)
    pen=ImageDraw.Draw(page)
    def text(x,y,s,n,tone=INK):
        pen.text((x,y),s,fill=tone,font=ImageFont.load_default(n))
    def rule(y):
        pen.line([(40,y),(tile-40,y)],LINE,width=2)
    text(40,23,'GENTIAN    /    CHEEK STUDY',36)
    text(40,82,'One gate per row     +     original / width edit / skin silhouette     +     fixed eye pose and hair',22,COLD)
    rule(124)
    for j,(header,tone) in enumerate([('A     /     APPROVED STUDY',WARM),('B     /     CHEEK BAND',COLD),('A   +   B     /     SKIN ONLY',INK)]):
        text(40+j*(gap+W),144,header,22,tone)
    for i,name in enumerate(names):
        x,y=masks[name]
        top=186+i*(H+53)
        at=x['at']
        mx,my=at
        delta=x['scale']
        w=int(round(span*delta))
        h=int(round(w*H/W))
        # Same native crop before any presentation scaling, even for tilted views.
        l=int(round(mx-.5*w))
        t=int(round(my-.5*h+.054*w))
        canvas=Image.new('RGB',(W,H),'#EFEDF1')
        for j,root in enumerate(roots):
            path=root/'cel'/(name+'.png')
            with Image.open(path) as pic:
                cut=pic.crop((l,t,l+w,t+h)).resize((W,H),Image.Resampling.LANCZOS)
            canvas.paste(cut,(0,0),cut)
            page.paste(canvas,(40+j*(gap+W),top))
            canvas=Image.new('RGB',(W,H),'#EFEDF1')
        graph=Image.new('RGB',(W*2,H*2),'#F0EFF2')
        g=ImageDraw.Draw(graph)
        for pivot in (mx,):
            px=(pivot-l)*2*W/w
            g.line([(px,0),(px,2*H)],LINE,width=2)
        py=(my-t)*2*H/h
        g.line([(0,py),(W*2,py)],LINE,width=2)
        for label,mask,color in [('A',x,WARM),('B',y,COLD)]:
            positions=np.flatnonzero(mask['valid'])
            paths=[]
            for ix in range(2):
                paths.append([((mask['spans'][j,ix]-l+.5)*2*W/w,(j-t+.5)*2*H/h) for j in positions])
            if label=='A':
                g.polygon(paths[0]+paths[1][::-1],fill='#FEFDFC')
            for path in paths:
                g.line(path,fill=color,width=7 if label=='A' else 4,joint='curve')
        for lo,hi in ((10,13),(20,23)):
            for level,paint in ((lo,'#B9C8D8'),(lo+2,'#437BA6')):
                area=(x['raw']>=level)&(x['raw']<hi)
                bit=Image.fromarray((area*255).astype('uint8')).crop((l,t,l+w,t+h))
                graph.paste(paint,(0,0,2*W,2*H),bit.resize((2*W,2*H)))
        page.paste(graph.resize((W,H),Image.Resampling.LANCZOS),(40+2*(gap+W),top))
        text(40,top+H+8,name,22)
        text(40+W+gap,top+H+8,'EYE PIXEL LABEL CHANGES     /     0',17,COLD)
        off=40+2*(W+gap)
        text(off,top+H+8,'A   original',18,WARM)
        text(off+160,top+H+8,'B   revised',18,COLD)
    end=page.height-54
    rule(end-8)
    text(40,end+5,'Local width    -%.2f%% max       |       outer stroke follows the skin       |       Y, Z, sockets and central ink fixed'%(100.*report['peak_ratio']),20)
    page.save(dest)


def compare(a,b,out):
    original,latest=[read(x/'views.json') for x in (a,b)]
    require(original==latest,'Camera keys differ')
    x,y=[Edition(read(r/'plan.json'),r/'Gentian.glb') for r in [a,b]]
    report=controls(x,y)
    for mat in ('Complexion','Iris.R','Iris.L'):
        name='maps/'+mat+'.png'
        require((a/name).read_bytes()==(b/name).read_bytes(),'Different texture: '+mat)
    rows,masks=expose(x,y,original)
    report.update(views=rows,scope='Matched head and expressions; per-pixel first hits exclude pen hulls and clear resin.')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'measurements.json',report)
    board((a,b),report,masks,['detail','yaw-45','yaw+45'],out/'cheek.png',size=(644,508),span=x.D*2.56)
    board((a,b),report,masks,['yaw-90','yaw+90','pitch-1','pitch+1'],out/'side.png',size=(550,380),span=x.D*2.96)
    board((a,b),report,masks,['eyes-12','eyes-15','eyes-32','eyes-52','eyes-69','eyes-81'],
          out/'blink.png',size=(560,260),span=x.D*2.18)
    print('Ratio',report['peak_ratio'],'max',report['changed_U'],'matched gates',len(rows))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('a',type=Path)
    cli.add_argument('b',type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    compare(args.a,args.b,args.out)
