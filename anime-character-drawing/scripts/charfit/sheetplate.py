"""Standard two-eye charts for registered orthographic turnarounds."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gates import surface
from .ridges import cheek_band
from .marks import unpack
from .camera import rotation
from .eyes import painted_basis

PAPER='#FAF8F4'
INK='#272336'
CORAL='#C75749'
BLUE='#296486'
FROST='#C8DFEA'
COOL='#648397'
GRID='#DFE5E5'
EM='#14665A'


def sheet(size,title,sub):
    image=Image.new('RGB',size,PAPER)
    d=ImageDraw.Draw(image)
    def line(s,color=INK,w=2):
        d.line([tuple(p) for p in s],fill=color,width=w,joint='curve')
    def text(x,y,s,n=16,c=INK):
        d.text((x,y),s,font=ImageFont.load_default(n),fill=c)
    def poly(s,color):
        d.polygon([tuple(p) for p in s],fill=color)
    def dot(p,r=3,color=CORAL):
        x,y=p
        d.ellipse((x-r,y-r,x+r,y+r),fill=color)
    text(38,20,title,32)
    text(40,68,sub,18,BLUE)
    line([(38,105),(size[0]-38,105)],INK)
    return image,line,text,poly,dot


def draft(d):
    rings=surface(d['skull'],256)
    if 'cheek' in d:
        rings=cheek_band(rings,profile=np.asarray(d['skull'])[:,:2],**d['cheek'])
    return rings


def pencil(model,output):
    des=model['design']
    image,line,text,poly,dot=sheet((1680,1010),'01    /    '+model['id']+'     +     Face and eye construction',
       'One neutral chart.   Navy: projected supports     Sky: aperture     Red: supervised eye centres     Green: closure     No locks or inferred hidden ink.')
    rings=draft(des)
    axes=des['axes']
    D=axes['spacing']
    text(1374,31,'D  =  %.2f chart units'%D,19,EM)
    scale=min(3.58,273./rings[:,:,1].max(),146./-rings[:,:,1].min())
    for index,yaw in enumerate([0,-35,-65,-90]):
        rot=rotation(yaw,0.,0.)
        def view(p):
            return (np.asarray(p)@rot.T)[...,:2]*[scale,-scale]+[216+index*416,452]
        col=216+416*index
        text(col-165,128,'%+d deg   /   orthographic'%yaw,20)
        line([[col-190,452],[col+190,452]],FROST)
        line([[col,163],[col,598]],GRID)
        family=view(rings)
        support=[]
        for sign in (-1,1):
            edge=family[np.arange(len(family)),np.argmax(sign*family[:,:,0],axis=1)]
            support.append(edge)
        poly(np.vstack((support[0],support[1][::-1])),'#FDF0EB')
        for row in family[1::4]:
            line(row[[*range(len(row)),0]],GRID,1)
        for j in (0,32,64,96,160,192,224):
            line(family[:,j],COOL if j==0 else FROST,1)
        for p in support:line(p,INK,3)
        for tag,record in model['eyes'].items():
            if yaw<=-65 and tag=='R':continue
            eye,lids,r,p=unpack(record)
            t=np.linspace(0.,1.,121)
            up,down=eye.lids(t,**lids)
            poly(view(np.vstack((up,down[::-1]))),'#FFFFFF')
            line(view(up),BLUE,4);line(view(down),COOL)
            line(view(eye.lids(t,**lids,blink=1)[0]),EM)
            axis=painted_basis(eye,(0.,0.,1.))[:,2]
            mark=eye.center+axis*np.sqrt(eye.radius**2-r*r)
            dot(view(mark+axis*des.get('iris_relief',0.)))
        text(col-168,602,'X ray guide   /   no visibility claim',15,COOL)
    line([(38,650),(1642,650)],INK)
    for i,(tag,record) in enumerate(model['eyes'].items()):
        eye,lids,r,p=unpack(record)
        x=270+i*552
        text(x-228,671,'Opening   /   '+tag,21)
        rscale=min(16,169./r)
        rscale=min(rscale,124./r,460./eye.width)
        convert=lambda a:(np.asarray(a)[...,:2]-[eye.side*.5*D,0])*[rscale,-rscale]+[x,822]
        t=np.linspace(0.,1.,165)
        up,down=eye.lids(t,**lids)
        axis=painted_basis(eye,(0.,0.,1.))
        mark=eye.center+axis[:,2]*np.sqrt(eye.radius**2-r*r)
        angle=t*2*np.pi
        limb=mark+r*np.c_[np.cos(angle),np.sin(angle)]@axis[:,:2].T
        poly(convert(limb),FROST)
        line(convert(limb),BLUE)
        dot(convert(mark+axis[:,2]*des.get('iris_relief',0.)),6)
        line(convert(up),INK,7)
        line(convert(down),COOL,2)
        line(convert(eye.lids(t,**lids,blink=1)[0]),EM,3)
        for pt in up[[0,-1]]:dot(convert(pt),5)
    text(1126,676,'Height  /  units',20,INK)
    for j,(y,w,z,f,b,h,s) in enumerate(np.asarray(des['skull'])[::6][:10]):
        width=np.ptp(rings[6*j,:,0])
        text(1126,716+j*25,'Y %6.2f      width %6.2f      front %6.2f      rear %6.2f'%(y,width,f+h,b),16,BLUE)
    image.save(output/'face-paper.png')
