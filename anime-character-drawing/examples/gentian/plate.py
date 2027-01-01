"""Same-ruler head, eye and outfit drawing plates. No source pixels required."""
from pathlib import Path

import numpy as np

from setting import HERE, read, plan, save
from charfit.camera import rotation
from charfit.sheetplate import draft,pencil,sheet,INK,BLUE,COOL,EM,FROST,GRID,CORAL


def garment(data,model,output):
    image,line,text,poly,dot=sheet((1536,1250),'02    /    '+model['id']+'     +     Standing chart',
        'Only visible clothes and support points.   Empty intervals = occlusion.   Blue and black are measured stations; accent shapes mark trim.')
    d=model['design']
    h=d['floor']-d['cap']
    text(1248,30,'H  =  %.2f sheet units'%h,18,EM)
    for col,title in enumerate(('FRONT','NOSE LEFT')):
        x0=277.225 if col==0 else 666.
        x=336+col*566
        def view(p):
            return (np.asarray(p)-[x0,0])*1.17+[x,143]
        text(x-218,121,title+'    /    1 U  per  px',19)
        for v in (d['cap'],d['axes']['v0'],182,301,334,427,488,539,631,697,780,d['floor']):
            line(view([[x0-217,v],[x0+217,v]]),GRID,1)
            text(x+263,135+v*1.17,'%d'%round(v),14,COOL)
        line(view([[x0,35],[x0,860]]),FROST)
        for name,rows in data['widths']['front' if col==0 else 'profile'].items():
            for j in range(1,5 if name=='boot_open' else 3):
                previous=None
                for y,*a in rows:
                    if a[j-1] is None:
                        previous=None
                        continue
                    xy=view([a[j-1],y])
                    if previous is not None:line([previous,xy],INK,2)
                    dot(xy,1.85,BLUE)
                    previous=xy
        # The garment proposal is intentionally distinct from its observed stations.
        for part in data['paper']['layers']:
            for path in part['left' if col else 'front']:
                line(view(path),BLUE if part['color']=='water' else INK,3)
                for p in view(path):dot(p,2,CORAL)
        for p in data['paper']['locks']['left' if col else 'front']:
            line(view(p),COOL,2)
        if col==0:
            for a,b,w,h0 in data['paper']['petals']:
                poly(view(np.c_[a+.5*w*np.cos(np.linspace(0,2*np.pi,24)),
                                b+.5*h0*np.sin(np.linspace(0,2*np.pi,24))]),BLUE)
        skull=draft(d)
        proj=skull@rotation(-90*col,0,0).T
        for sign in (-1,1):
            rail=np.c_[x0+sign*np.max(sign*proj[:,:,0],1),d['axes']['v0']-skull[:,0,1]]
            line(view(rail),INK)
    x=1228
    text(x,188,'Section evidence',22,INK)
    text(x,240,'Front width      /     depth',17,BLUE)
    for i,row in enumerate(data['paper']['checks']):
        pos=280+96*i
        y,w,z=row
        text(x,pos,f'v={y}    {w:g}    {z:g}',17)
        a=np.linspace(0.,2.*np.pi,64)
        line(np.c_[1335+w*.32*np.cos(a),pos+52+z*.11*np.sin(a)],BLUE)
    text(x,1018,'Separate projected axes;',16,COOL)
    text(x,1042,'not the naked body.',16,COOL)
    text(x,1074,'Red = layer proposal',16,CORAL)
    text(x,1101,'Muted blue = hair guides',16,COOL)
    line([[40,1180],[1496,1180]],INK)
    text(44,1195,'TRAINING ONLY     /     Rear, opposite profile and facial inset are not inputs.    Cap-to-sole excludes the feather and flyaways.',17)
    image.save(output/'costume-paper.png')


def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    edition=cli.add_mutually_exclusive_group()
    edition.add_argument('--as-drawn',dest='as_drawn',action='store_true',help='Original standing study (default)')
    edition.add_argument('--cheek-study',dest='as_drawn',action='store_false',help='Separate lower-cheek demonstration')
    cli.set_defaults(as_drawn=True)
    args=cli.parse_args()
    data=read(HERE/'setting.json')
    model,report=plan(data,as_drawn=args.as_drawn)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'plan.json',model)
    save(args.out/'fit.json',report)
    pencil(model,args.out)
    garment(data,model,args.out)
    print(model['id'], 'H',report['height'],'D',report['axes']['spacing'])


if __name__=='__main__':
    main()
