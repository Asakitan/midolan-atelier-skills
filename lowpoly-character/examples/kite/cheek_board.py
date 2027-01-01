"""Present the same-scale Aster parent and cheek revision, including the hidden skin."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ridgeplates import gates,read
from reproject import Study,rotation,outline_edges,save

PAPER='#F8F6F2'
COOL='#117374'
WARM='#C35440'
NAVY='#242336'


def outline(study,v):
    """Exact horizontal supports of the projected Face mesh, no ears or neck."""
    W,H=v['size']
    m=rotation(v['yaw'],v['pitch'],v['roll'])
    pixels=((study.xyz*study.unit-v['anchor'])@m.T)[:,:2]*[1,-1]*max(W,H)/v['span']
    pixels+=[(W-1.)/2,(H-1.)/2]
    arcs=outline_edges(pixels,study.tri)
    start,end=arcs[:,0],arcs[:,1]
    order=np.flatnonzero(abs(start[:,1]-end[:,1])>1.e-10)
    a,b=start[order],end[order]
    result=np.full((H,2),np.nan)
    # The active support may swap triangles at the nose. Take extrema,
    # not an extrapolated line joining the jaw, eye corners or hair.
    for j in range(H):
        gate=(np.minimum(a[:,1],b[:,1])<=j)&(np.maximum(a[:,1],b[:,1])>=j)
        if not gate.any():
            continue
        z=a[gate]
        u=b[gate]-z
        x=z[:,0]+(j-z[:,1])*u[:,0]/u[:,1]
        result[j]=[x.min(),x.max()]
    return result


def pages(source,candidate,out):
    table=gates(source)
    if table!=gates(candidate):
        raise ValueError('Camera gates differ')
    guard=read(candidate/'isolation.json')
    if not guard['ok'] or guard['face']['moving_socket_points']:
        raise ValueError('Fix isolation before reporting')
    recipe=read(candidate/'plan.json')['design']['cheek_revision']
    out.mkdir(parents=True,exist_ok=False)
    pair_studies=[Study(read(root/'plan.json'),root/'Kite.glb') for root in (source,candidate)]
    cards={}
    for name,v in table.items():
        films=[]
        for root,study in zip([source,candidate],pair_studies):
            with Image.open(root/'planes'/(name+'-beauty.png')) as beauty:
                c=beauty.convert('RGBA')
            if list(c.size)!=v['size']:
                raise ValueError('Native resolution mismatch')
            ext=outline(study,v)
            films.append((c,ext))
        d=abs(films[1][1]-films[0][1])
        cards[name]=films,float(np.nanmax(d))
    save(out/'edge.json',{key:dict(max_px=delta) for key,(_,delta) in cards.items()})
    for title,ids in [('front',['front','y-45','y+45']),('sides',['y-90','y+90','p-24','p+24']),
                      ('turn',['y-30','y+30','y-60','y+60'])]:
        W,H=566,430
        S=3*W+120
        board=Image.new('RGB',(S,205+len(ids)*(H+44)+70),PAPER)
        d=ImageDraw.Draw(board)
        def text(x,y,s,tone=NAVY,n=20):
            d.text((x,y),s,fill=tone,font=ImageFont.load_default(n))
        text(40,20,'ASTER   /   Cheek study',n=42)
        text(40,85,'Same head, same eyes and camera. Only the lower cheek and its pen move.',n=24)
        text(S-366,38,'MAX LOCAL WIDTH     -%.2f%%'%(recipe['ratio']*100),COOL,22)
        d.line((40,134,S-40,134),NAVY,2)
        text(40,154,'01     /     Original',WARM,24)
        text(60+W,154,'02     /     Refined',COOL,24)
        text(80+2*W,154,'03     /     Face mesh, 1 : 1',NAVY,24)
        for i,key in enumerate(ids):
            v=table[key]
            pair,delta=cards[key]
            cw,ch=v['size']
            R=rotation(v['yaw'],v['pitch'],v['roll'])
            center=R@np.array([0.,-.009,.037])
            x0=(cw-W)//2+round(center[0]*max(cw,ch)/v['span'])
            y0=(ch-H)//2-round(center[1]*max(cw,ch)/v['span'])
            y=205+i*(H+44)
            graph=Image.new('RGB',(W*3,H*3),'#EFECEF')
            g=ImageDraw.Draw(graph)
            for j,((image,ext),tone) in enumerate(zip(pair,[WARM,COOL])):
                box=(x0,y0,x0+W,y0+H)
                p=image.crop(box)
                tile=Image.new('RGB',(W,H),'#ECEAEE')
                tile.paste(p,(0,0),p)
                board.paste(tile,(40+j*(W+20),y))
                valid=np.flatnonzero(np.isfinite(ext).all(1)&(np.arange(ch)>=y0)&(np.arange(ch)<y0+H))
                draw=[(3*(ext[t,k]-x0+.5),3*(t-y0+.5)) for k in (0,1)
                     for t in (valid if k==0 else valid[::-1])]
                if not j:
                    g.polygon(draw,'#FFFCFA')
                    for h in (-30,0,30):
                        col=(W/2+h*max(cw,ch)*.001/v['span'])*3
                        g.line(((col,0),(col,H*3)),'#E3DFE0',3)
                    for t in range(5):
                        row=(H/2+t*14*max(cw,ch)*.001/v['span'])*3
                        g.line(((0,row),(W*3,row)),'#E3DFE0',3)
                g.line(draw,tone,8 if not j else 5,joint='curve')
            board.paste(graph.resize((W,H),Image.Resampling.LANCZOS),(80+2*W,y))
            text(40,y+H+7,'YAW  %+d     PITCH  %+d     ROLL  %+d'%(v['yaw'],v['pitch'],v['roll']))
            text(W+60,y+H+7,'F1    /    %d px native gate'%cw)
            text(2*W+80,y+H+7,'Original',WARM)
            text(2*W+217,y+H+7,'Refined',COOL)
            text(2*W+419,y+H+7,'max %.2f px'%delta)
        d.line((40,board.height-63,S-40,board.height-63),NAVY,2)
        text(40,board.height-47,'Approval edit     /     X only.  Height, nose, lip, chin and inner and outer canthi locked.  Edge deltas are between renders, not errors against the source.',n=19)
        board.save(out/(title+'.png'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('candidate',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    pages(a.source,a.candidate,a.out)
