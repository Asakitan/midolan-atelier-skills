"""Render the real NLA timeline twice at each instant: stance and detail.

blender -b character.blend -P motion_reel.py -- plates frames
blender -b character.blend -P motion_reel.py -- film tmp --python python --out reel.mp4
Only the compositor uses the system Python and FFmpeg; no scene copies or audio.
"""
import argparse
from io import BytesIO
from math import pi
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts/atelier'))
from motion_plan import CLIPS, RATE, PERIOD, POSES, window

W,H,LEFT=1920,1080,748
TITLES=('自然待机','挥手问好','手指比耶','提步致意')
COUNT=len(CLIPS)*PERIOD


def shot(i,f):
    """The stage remains life-size. Only the close-up changes magnification."""
    drift=.5-.5*np.cos(pi*f/PERIOD)
    a,b=((-18.,7.),(7.,-7.),(-7.,15.),(15.,-18.))[i]
    yaw=a+(b-a)*drift
    if i==3:
        yaw+=41.*window(f,2,46,78,117)
    wide=((yaw,2.,0.),(0.,0.,421.),1004.)
    if i==0:
        detail=((-24.+21.*drift,-4.,0.),(0.,-14.,694.),331.-44.*drift)
    elif i==1:
        reach=window(f,11,41,79,111)
        detail=((-10.+15.*drift,-2.,0.),(-50.-24.*reach,-48.,641.+23.*reach),426.-69.*reach)
    elif i==2:
        reach=window(f,12,43,81,110)
        detail=((14.-15.*drift,1.,0.),(38.-8.*reach,-51.,659.+55.*reach),377.-103.*reach)
    else:
        raise_=window(f,1,38,81,118)
        detail=((31.+26.*drift,5.,0.),(-6.,-5.,254.-78.*raise_),582.-139.*raise_)
    return wide,detail


def positions(scene):
    """Project the two original support centres for a floor shadow only."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    rig=scene.objects['ArmGuide']
    result=[]
    for side in ('R','L'):
        pb=rig.pose.bones['Foot.'+side]
        ankle=pb.head
        point=Vector((ankle.x,ankle.y-.046,0.))
        x,y,_=world_to_camera_view(scene,scene.camera,point)
        result.append([LEFT*x,H*(1.-y),max(0.,ankle.z/.002-31.5)])
    return result


def settings():
    import bpy
    import lens
    scene=bpy.context.scene
    lens.settings(final=True)
    scene.eevee.taa_render_samples=24
    scene.render.image_settings.compression=8
    return scene


def picture(scene,path,pose,centre,w,h,pixels):
    import bpy
    import lens
    lens.camera(pose,region=(centre,w,h),pixels=pixels)
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)


def plates(scene,folder):
    import lens
    scene.eevee.taa_render_samples=36
    rig=scene.objects['ArmGuide']
    ink = rig.get('atelier_edition')==16
    if ink:
        import bpy
        import cutout16
        for key,label in cutout16.NAMES.items():
            with cutout16.expose(scene,scene.objects[label]):
                scene.render.filepath=str(folder/(key+'.png'))
                bpy.ops.render.render(write_still=True)
        from editorial16 import SHOTS
        from eyeleaf16 import SHOTS as eyes
        for name,(f,y,p,c,w,h,pixels) in {**SHOTS,**eyes}.items():
            scene.frame_set(f)
            picture(scene,folder/(name+'.png'),(y,p,0.),c,w,h,pixels)
        from diptych16 import SHOTS as poses
        from cel16 import CELS,FRAMES
        for name,(key,y,p,c,w,h,pixels) in poses.items():
            scene.frame_set(FRAMES[CELS.index(key)])
            picture(scene,folder/(name+'.png'),(y,p,0.),c,w,h,pixels)
    scene.frame_set(1)
    for view,yaw in (('front',0),('side',-90),('back',-180)):
        if ink:
            lens.camera((yaw,0,0),region=((0.,34.,438.),520.,950.),pixels=1900)
        else:
            lens.camera((yaw,0,0),full=True,pixels=1800)
        scene.render.filepath=str(folder/('full-'+view+'.png'))
        import bpy
        bpy.ops.render.render(write_still=True)
    for ob in scene.objects:
        if ob.type=='MESH':
            ob.hide_render=ob.name!='Hands'
    origin=(107.,-26.,399.) if rig.get('tailor_cloth') else (104.,-3.,397.)
    if ink:
        origin=np.asarray(rig.data.bones['Hand.L'].tail_local)/.002+[-1.,1.,-3.]
    picture(scene,folder/'rig-hand.png',(-64,0,0),origin,60.,100.,1200)
    for ob in scene.objects:
        if ob.type=='MESH':
            ob.hide_render=False
    clips,frames=CLIPS,POSES
    if rig.get('kinetic_version')==15:
        from light15 import NAMES
        import fit_plate14
        clips,frames=NAMES,(*POSES,52,50,60)
        fit_plate14.render(folder,tuple(fit_plate14.VIEWS))
        scene.eevee.taa_render_samples=36
    for i,(take,f) in enumerate(zip(clips,frames)):
        scene.frame_set(1+i*PERIOD+f)
        field=((0.,34.,438.),585.,970.,1940) if ink else ((0.,34.,417.),564.,925.,1776)
        picture(scene,folder/(take+'.png'),((-13,-5,6,34,59,71,-20)[i],1.,0.),*field)
        if i==0:
            pose,centre,size=(-14.,-4.,0.),(0.,-14.,724.),246.
            if ink:
                centre,size=(0.,-14.,747.),312.
        elif i==3:
            pose,centre,size=(49.,5.,0.),(-11.,-10.,152.),356.
        elif take=='Walk':
            pose,centre,size=(78.,5.,0.),(0.,-8.,161.),363.
        elif take=='Run':
            sleeve=rig.pose.bones['Hand.R']
            centre=(np.array(sleeve.head[:])*.36+np.array(sleeve.tail[:])*.64)/.002
            pose,size=(-54.,3.,0.),184.
        elif take=='Turn':
            pose,centre,size=(-24.,3.,0.),(0.,-58.,510.),479.
        else:
            hand=rig.pose.bones['Hand.'+('R' if i==1 else 'L')]
            centre=np.array(hand.tail[:])/.002
            centre[2]+=4.
            pose,size=((2. if i==1 else 9.),0.,0.),123.
        picture(scene,folder/(take+'-detail.png'),pose,centre,size,size,1024)


def shoot(scene,folder,output,python,keys):
    import bpy
    if not keys and (not output or output.exists()):
        raise ValueError('Choose a fresh movie output')
    kinetic=scene.objects['ArmGuide'].get('kinetic_version')==15
    if kinetic:
        import theatre15
        shadow=theatre15.Shadow(scene)
        stage=theatre15
        if scene.objects['ArmGuide'].get('atelier_edition')==16:
            import theatre16 as stage
    count=stage.COUNT if kinetic else COUNT
    scratch=folder/'surface.png'
    proc=None
    if not keys:
        mode='compose15' if kinetic else 'compose'
        if kinetic and scene.objects['ArmGuide'].get('atelier_edition')==16:
            mode='compose16'
        proc=subprocess.Popen([python,'-B','-X','utf8',str(Path(__file__).resolve()),
                               mode,str(output)],stdin=subprocess.PIPE)
    try:
        for j in keys or range(count):
            if kinetic:
                i,f=stage.cue(j)
                if i<7:
                    scene.frame_set(1+i*PERIOD+int(f),subframe=f-int(f))
                else:
                    from cel16 import FRAMES
                    scene.frame_set(FRAMES[i-7])
                cameras=stage.shot(i,f)
            else:
                i,f=divmod(j,PERIOD)
                scene.frame_set(j+1)
                cameras=shot(i,f)
            for col,(pose,centre,size) in enumerate(cameras):
                width=(LEFT if col==0 else W-LEFT)
                path=folder/f'key-{j:03}-{col}.png' if keys else scratch
                picture(scene,path,pose,centre,size*width/H,size,H)
                if not col:
                    spots=np.asarray(shadow.read(scene,cameras[0]) if kinetic else positions(scene),dtype='<f')
                    if keys:
                        (folder/f'key-{j:03}.dat').write_bytes(spots.tobytes())
                    else:
                        proc.stdin.write(spots.tobytes())
                if not keys:
                    data=path.read_bytes()
                    proc.stdin.write(struct.pack('<I',len(data)))
                    proc.stdin.write(data)
            if j%30==0:
                print('REEL',j,count,flush=True)
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Movie compositor failed')
    finally:
        if proc and not proc.stdin.closed:
            proc.stdin.close()
            proc.wait()


def stationery(i):
    from PIL import Image,ImageDraw
    from plates import font,backdrop,INK,RED,MUTE,PAPER
    page=Image.new('RGB',(W,H),PAPER)
    page.paste(backdrop(W-LEFT,H),(LEFT,0))
    g=ImageDraw.Draw(page)
    g.text((40,39),'米多岚',font=font(34,'title'),fill=INK,anchor='lm')
    g.text((LEFT-39,41),'Midolan    /    '+CLIPS[i],font=font(23,'number'),fill=MUTE,anchor='rm')
    g.line((41,75,LEFT-40,75),fill='#d6cdd3',width=2)
    g.text((40,H-37),f'0{i+1}',font=font(26,'number'),fill=RED,anchor='lm')
    g.text((105,H-39),TITLES[i],font=font(25,'title'),fill=INK,anchor='lm')
    g.text((LEFT-39,H-37),f'0{i+1}   —   04',
           font=font(19,'number'),fill=MUTE,anchor='rm')
    return page


def overlay(j,base,feet,left,right):
    from PIL import Image,ImageDraw
    from plates import RED
    page=base.copy()
    y0=H-155
    strip=np.array(page.crop((0,y0,LEFT,H)),dtype='f')
    y,x=np.ogrid[y0:H,:LEFT]
    shade=np.zeros_like(x+y,dtype='f')
    for u,v,lift in feet:
        blur=min(1.,lift/20)
        shade+=np.exp(-((x-u)/(66.+40*blur))**2-((y-v)/(8.+7*blur))**2)*(.68-.52*blur)
    strip-=shade[:,:,None]*np.array([49,48,43],dtype='f')
    page.paste(Image.fromarray(np.clip(strip,0,255).astype('uint8')),(0,y0))
    g=ImageDraw.Draw(page)
    g.line((41,75,41+int((LEFT-81)*(j%PERIOD+1)/PERIOD),75),fill=RED,width=3)
    for raw,origin,w in ((left,0,LEFT),(right,LEFT,W-LEFT)):
        im=Image.open(BytesIO(raw)).convert('RGBA')
        if im.size!=(w,H):
            raise ValueError(f'Camera output is {im.size}, expected {w} x {H}')
        if not origin:
            x0,top,x1,bottom=im.getchannel('A').getbbox()
            if min(x0,w-x1)<2 or top<72 or bottom>H-54:
                raise ValueError(f'Body outside stage at {j}: {(x0,top,x1,bottom)}')
        page.paste(im,(origin,0),im)
    return page


def compose(output,kinetic=False,*,editorial=False):
    if kinetic:
        if editorial:
            import theatre16 as stage
        else:
            import theatre15 as stage
        draw,rate,count=stage.overlay,stage.RATE*stage.FACTOR,stage.COUNT
        bases=list(map(stage.stationery,range(len(stage.ORDER))))
        def plate(j):
            return bases[stage.cue(j)[0]]
    else:
        draw,rate,count=overlay,RATE,COUNT
        bases=list(map(stationery,range(4)))
        def plate(j):
            return bases[j//PERIOD]
    if output.is_dir():
        for file in sorted(output.glob('key-*.dat')):
            j=int(file.stem[4:])
            pictures=[(file.parent/f'key-{j:03}-{k}.png').read_bytes() for k in (0,1)]
            page=draw(j,plate(j),np.fromfile(file,'<f').reshape(2,3),*pictures)
            page.save(output/f'proof-{j:03}.png')
        return
    stream=sys.stdin.buffer
    def png():
        size=struct.unpack('<I',stream.read(4))[0]
        return stream.read(size)
    encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n',
        '-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(rate),'-i','-','-an',
        '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
        '-preset','medium','-crf','15','-colorspace','bt709','-color_primaries','bt709',
        '-color_trc','bt709','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    try:
        for j in range(count):
            feet=np.frombuffer(stream.read(24),'<f').reshape(2,3)
            page=draw(j,plate(j),feet,png(),png())
            encoder.stdin.write(page.tobytes())
    finally:
        encoder.stdin.close()
        status=encoder.wait()
    if status:
        raise RuntimeError(f'FFmpeg exited with {status}')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1] in ('compose','compose15','compose16'):
        mode=sys.argv[1]
        compose(Path(sys.argv[2]),mode!='compose',editorial=mode=='compose16')
    else:
        import sculpt
        parser=argparse.ArgumentParser()
        parser.add_argument('op',choices=('plates','film'))
        parser.add_argument('folder',type=Path)
        parser.add_argument('--python',default='python')
        parser.add_argument('--out',type=Path)
        parser.add_argument('--key',nargs='+',type=int)
        args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
        args.folder.mkdir(parents=True,exist_ok=True)
        scene=settings()
        if args.op=='plates':
            plates(scene,args.folder.resolve())
        else:
            shoot(scene,args.folder.resolve(),args.out,args.python,args.key)
