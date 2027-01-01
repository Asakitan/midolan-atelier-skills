"""Primary head master, registered standing turn, partial silhouette estimates."""
import argparse
from pathlib import Path
import numpy as np

from bound import HERE,read,study,save
from charfit.sheetplate import pencil,sheet,draft,INK,GRID,BLUE,EM,CORAL,COOL,FROST
from charfit.camera import rotation


def blueprint(d,model,report,out):
    image,line,text,poly,dot=sheet((1650,1280),'02    /    Reen     +     Three exposure drawing',
        'Visible garment supports, legs and anchor points only.    No mirrors or traced pixels in the mesh.    Dots are the measured joints of the drawing, not bones.')
    design=model['design']
    rings=draft(design)
    D=design['axes']['spacing']
    for j,name in enumerate(('front','oblique','side')):
        card=d['sheet'][name]
        body=card['body']
        center=sum(m[0][0] for k,m in card['marks'].items() if k.startswith('pupil.'))/(2 if j<2 else 1)
        yaw=[0.,report['yaw_estimate'],-90.][j]
        anchor=[292,858,1350][j]
        def convert(x,y):
            return np.array([anchor+1.024*(x-center),127+1.024*y])
        text(anchor-123,126,('FRONT','OBLIQUE','PROFILE')[j]+'     %+.2f'%yaw,19)
        for y in (91,193,331,378,535,635,763,991):
            line([convert(center-244,y),convert(center+244,y)],GRID)
        for name1,rows in body['sections'].items():
            tone=INK if name1!='dark_dress_sections' else BLUE
            for y,*x in rows:
                for a,b in zip(x[::2],x[1::2]):
                    line([convert(a,y),convert(b,y)],FROST,1)
                for a in x:dot(convert(a,y),2,tone)
            for pos in (0,-1):
                line([convert(x[pos],y)for y,*x in rows],tone)
            if name1=='leg_sections' and j==0:
                for pos in (1,2):
                    line([convert(x[pos],y)for y,*x in rows if len(x)==4],tone)
        for pos in body['anchors'].values():
            dot(convert(*pos),3,CORAL)
        R=rotation(yaw)
        free=rings@R.T
        offset=design['axes']['side_u0']-d['sheet']['side']['marks']['pupil.L'][0][0]
        for s in (-1.,1.):
            x=s*np.max(free[:,:,0]*s,1)-R[0,2]*offset
            arc=[convert(center+u,design['axes']['v0']-y)for u,y in zip(x,free[:,0,1])]
            line(arc,INK,2)
        for k,row in card['marks'].items():
            if k.startswith(('up.','out.','in.','low.','pupil.')) or k in ('chin','mouth'):
                dot(convert(*row[0]),2,EM)
    text(48,1185,'D   %.3f          H   %.1f          frontal cap to chin    %.2f heads (cap excludes curl)'%
        (D,report['height'],report['heads_with_cap']),23,EM)
    text(48,1232,'Analytic pigment edge RMS before real visibility     /     spherical pole %.3f px     /     measured seat %.3f px'%(
        report['iris']['sphere']['rms'],report['iris']['seat']['rms']),20,BLUE)
    image.save(out/'costume-paper.png')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    d=read(HERE/'setting.json')
    p,r=study(d)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'plan.json',p)
    save(args.out/'fit.json',r)
    pencil(p,args.out)
    blueprint(d,p,r,args.out)
    print('Projected yaw estimate',r['yaw_estimate'],'height',r['height'])
