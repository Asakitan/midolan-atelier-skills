"""Two fixed apertures on a travelling scene. Native 60 Hz, silent.

The close camera never alters the pose. Both apertures see the same NLA
instant. Ground inlays are projected in the same world coordinates as the
feet; the foot shadows read evaluated skin, not a guessed step phase.
"""
from functools import lru_cache
from io import BytesIO

import numpy as np

from light15 import W,H,LEFT,NAMES,glints,shot,xy
from motion_plan import PERIOD,RATE

ORDER=(4,5,6,0,1,2,3)
TITLES=('自然待机','挥手问好','手指比耶','提步致意','走路','跑步','转身')
FACTOR=2
COUNT=len(ORDER)*PERIOD*FACTOR


def cue(j):
    slot,local=divmod(j,PERIOD*FACTOR)
    return ORDER[slot],local/FACTOR


class Shadow:
    """The two lowest sliding support patches, in the actual sole vertex IDs."""
    def __init__(self,scene):
        ob=scene.objects['Legs']
        rest=np.asarray([v.co[:] for v in ob.data.vertices])
        below=rest[:,2]<=ob['stocking_cut_m']
        self.ids=[np.flatnonzero(below & (rest[:,0]*s>0.)) for s in (1.,-1.)]

    def read(self,scene,camera):
        import bpy
        graph=bpy.context.evaluated_depsgraph_get()
        legs=scene.objects['Legs'].evaluated_get(graph)
        mesh=legs.data
        v=np.empty(3*len(mesh.vertices),'f')
        mesh.vertices.foreach_get('co',v)
        m=np.asarray(legs.matrix_world)
        out=[]
        for ids in self.ids:
            p=(v.reshape(-1,3)[ids]@m[:3,:3].T+m[:3,3])/.002
            low=p[:,2].min()
            contact=np.average(p,axis=0,weights=np.exp(-(p[:,2]-low)/8.))
            contact[2]=0.
            out.append([*xy(contact,camera),max(0.,low)])
        return out


@lru_cache(maxsize=1)
def cyclorama():
    from PIL import Image
    y,x=np.ogrid[:H,:W]
    x=(x-.22*y).astype('f')/W
    y=y.astype('f')/H
    def fade(u,a,b):
        t=np.clip((u-a)/(b-a),0.,1.)
        return t*t*(3.-2.*t)
    def light(c,a):
        return a[...,None]*np.array(c,'f')
    # A single pale evening backdrop, crossed by the headlight of the train.
    bg=light([-43,-48,-34],fade(x,.14,.90))+np.array([175,171,197],'f')
    bg+=light([41,26,21],np.exp(-((x-.20)/.38)**2-((y-.52)/.68)**2))
    bg+=light([28,24,22],1.-fade(y,.12,.97))
    bg+=light([17,16,15],fade(x,.37,.43)*fade(x,.515,.48))
    bg+=light([13,10,9],fade(x,.536,.543)*fade(x,.587,.58))
    bg+=light([26,24,22],fade(y,.75,.93)*fade(x,.59,.27))
    return Image.fromarray(np.clip(bg,0,255).astype('uint8'))


CHERRY='#793955'
TYPE='#30283c'
WHITE='#fffaf4'


def stationery(i):
    from PIL import ImageDraw
    from plates import font
    page=cyclorama().copy()
    pen=ImageDraw.Draw(page,'RGBA')
    k=ORDER.index(i)
    pen.text((42,44),'米多岚',font=font(38,'title'),fill=TYPE,anchor='lm')
    pen.line((181,32,181,58),fill='#978094',width=1)
    pen.text((203,45),'Midolan',font=font(26,'number'),fill=CHERRY,anchor='lm')
    pen.text((43,H-42),f'{k+1:02}',font=font(26,'number'),fill=CHERRY,anchor='lm')
    pen.text((100,H-43),TITLES[i],font=font(28,'title'),fill=TYPE,anchor='lm')
    pen.text((LEFT-42,H-42),NAMES[i],font=font(25,'number'),fill=TYPE,anchor='rm')
    return page


INLAY=((128,92,138),(255,246,226))


def _floor(page,j,feet,inlay=INLAY,*,take=shot,clock=cue):
    rim,glint=inlay
    from PIL import Image,ImageDraw
    from gait15 import sample
    i,f=clock(j)
    camera=take(i,f)[0]
    pen=ImageDraw.Draw(page,'RGBA')
    if i in (4,5):
        distance=sample(NAMES[i],f)['distance']
        for shape in glints(camera,distance):
            u,v=np.mean(shape,axis=0)
            if not -110<u<LEFT+80 or not 840<v<1050:
                continue
            alpha=int(148*min(1.,max(0.,(u+70)/174.),max(0.,(LEFT-30-u)/140.)))
            pen.polygon([(x,y+2.) for x,y in shape],fill=(*rim,alpha//2))
            pen.polygon(shape,fill=(*glint,alpha))
    elif i==6:
        for s in (-1.,1.):
            u,v=xy((134.*s,0.,0.),camera)
            pen.polygon([(u-24,v),(u,v+3),(u+24,v),(u,v-3)],fill=(*glint,189))
    if i==3:
        # The lower-body inset also shows the floor. Reproject the support
        # centres from the first orthographic floor plane, never the ankle.
        from light15 import lens_basis
        r,d,_=lens_basis(camera[0])
        inv=np.linalg.inv(np.array([r[:2],d[:2]]))
        side=take(i,f)[1]
        y0,x0=812,LEFT
        edge=np.asarray(page.crop((x0,y0,W,H))).astype('f')
        y,x=np.ogrid[y0:H,:W-LEFT]
        for u,v,lift in feet:
            rel=(np.array([u,v])-[LEFT*.5,H*.5])*(camera[2]/H)
            rel[1]+=camera[1][2]*d[2]
            a,b=inv@rel+camera[1][:2]
            cx,cy=xy((a,b,0.),side,W-LEFT)
            fume=min(1.,lift/23.)
            span=103.+40.*fume
            opacity=(.58-.4*fume)*np.exp(-((x-cx)/span)**2-((y-cy)/(10.+7.*fume))**2)
            edge-=opacity[:,:,None]*np.array([52,47,53],dtype='f')
        page.paste(Image.fromarray(np.clip(edge,0,255).astype('uint8')),(x0,y0))
    # Shadows stay on z=0 and diffuse in flight.
    y0=H-205
    strip=np.asarray(page.crop((0,y0,LEFT,H))).astype('f')
    y,x=np.ogrid[y0:H,:LEFT]
    penumbra=np.zeros_like(x+y,dtype='f')
    for u,v,lift in feet:
        blur=min(1.,lift/21.)
        width=47.+17.*abs(np.sin(np.radians(camera[0][0])))+19.*blur
        penumbra+=np.exp(-((x-u)/width)**2-((y-v)/(6.+7.*blur))**2)*(.63-.52*blur)
        penumbra+=np.exp(-((x-u)/(width*1.62))**2-((y-v)/14.)**2)*.13
    strip-=penumbra[:,:,None]*np.array([62,62,49],dtype='f')
    page.paste(Image.fromarray(np.clip(strip,0,255).astype('uint8')),(0,y0))


def _chapters(j,page):
    from PIL import ImageDraw
    pen=ImageDraw.Draw(page,'RGBA')
    # A seven-part rule makes the first twelve seconds easy to locate.
    span=42
    active=j//(FACTOR*PERIOD)
    progress=cue(j)[1]/PERIOD
    for k in range(len(ORDER)):
        x=LEFT-40-7*span+k*span
        pen.line((x,46,x+32,46),fill=(247,240,241,178),width=3)
        if k<=active:
            pen.line((x,46,x+int(32*(progress if k==active else 1.)),46),fill=CHERRY,width=3)


def overlay(j,base,feet,left,right,*,chapters=True,inlay=INLAY,take=shot,clock=cue):
    from PIL import Image
    page=base.copy()
    _floor(page,j,feet,inlay,take=take,clock=clock)
    if chapters:
        _chapters(j,page)
    for raw,origin,w in ((left,0,LEFT),(right,LEFT,W-LEFT)):
        im=Image.open(BytesIO(raw)).convert('RGBA')
        if im.size!=(w,H):
            raise ValueError(f'Aperture mismatch at {j}: {im.size}')
        bounds=im.getchannel('A').getbbox()
        if not bounds:
            raise ValueError(f'Missing figure at {j}')
        x0,top,x1,bottom=bounds
        if not origin and (min(x0,w-x1)<4 or top<63 or bottom>H-62):
            raise ValueError(f'Full figure outside stage at {j}: {bounds}')
        if origin and x0==0:
            raise ValueError(f'Detail crosses continuous background at {j}')
        page.paste(im,(origin,0),im)
    return page
