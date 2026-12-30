"""One silent, orthographic motion proof from the actual finished Blender meshes."""
import argparse
from math import cos, pi, sin
from pathlib import Path
import subprocess
import sys

import numpy as np

FPS=30
COUNT=FPS*16
PX=530.
DIVIDER=1170
# Allow the enlarged rear locks to cross x=1790 at the quarter turn
# without spilling into the second viewport.
CROP=1880
WIDTH,HEIGHT=CROP+1920-DIVIDER,1080


def _ease(i, start, end):
    u=max(0.,min(1.,(i-start)/(end-start)))
    return u**3*(10.-15.*u+6.*u*u)


def choreography(index):
    """A periodic sweep, not a set of canned images; the first pose is -22, -9."""
    t=2*pi*index/COUNT
    yaw=-22*cos(t)+(90**2-22**2)**.5*sin(t)
    # Let pitch and roll settle to zero at both exact profiles. The same
    # person looks forward throughout; the lens never drives a single eye.
    side=sin(yaw*pi/180)
    pitch=(-9*cos(t)+2.6*sin(2*t))*(1.-side*side)/cos(22*pi/180)**2
    tilt=-3.6*sin(2*t)*(1.-side*side)
    mag=1940.-105.*side**2
    # One continuous inspection move: portrait -> cuff span -> side of
    # the blouse -> portrait. The right camera remains a fixed-scale ruler.
    drop=_ease(index,161,232)
    focus=_ease(index,271,343)
    rise=_ease(index,379,439)
    outfit=drop*(1.-rise)
    face=1.-outfit
    x=585.+122.*side*face
    y=540.+(-33.+164.*sin(pitch*pi/180))*face
    # Coordinates in world metres, not a second deformation of the model.
    centre=np.array([0.,-.024-.034*focus,1.012+.132*focus])
    portrait=((yaw,pitch*face,tilt*face),mag,x,y,(outfit,centre,1510.+940.*focus))
    body=((-22.+360.*index/COUNT,0.,0.),PX,CROP+375.,553.,None)
    return portrait,body


def matte(path, version):
    """Typeset a neutral plate without any model images or screen overlays."""
    from PIL import Image,ImageDraw
    from plates import backdrop, font, PAPER, INK, MUTE, RED
    page=Image.new('RGB',(1920,HEIGHT),PAPER)
    page.paste(backdrop(DIVIDER,HEIGHT))
    x,y=np.meshgrid(np.arange(1920-DIVIDER)-375,np.arange(HEIGHT)-993)
    tone=np.asarray(page.crop((DIVIDER,0,1920,HEIGHT)),dtype='f')
    tone-=np.exp(-(x/123.)**2-(y/12.)**2)[...,None]*[55.,54.,38.]
    page.paste(Image.fromarray(tone.astype('uint8')),(DIVIDER,0))
    draw=ImageDraw.Draw(page)
    draw.text((1224,43),'米多岚',font=font(35,'title'),fill=INK,anchor='lm')
    draw.text((1865,47),'Midolan    /    '+version,font=font(24,'number'),fill=MUTE,anchor='rm')
    draw.line((1225,85,1865,85),fill='#d3cdd5',width=2)
    draw.line((1225,85,1303,85),fill=RED,width=3)
    draw.text((1545,1042),'自然视线　／　肘腕试动　／　360°',font=font(20),fill=MUTE,anchor='mm')
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)


def setup():
    import bpy
    import lens
    from stature import lens_frame
    from lowpoly import SCALE
    from mathutils import Matrix


    scene=bpy.context.scene
    lens.settings(final=True)
    scene.eevee.taa_render_samples=24
    scene.render.image_settings.compression=13
    scene.render.resolution_x=WIDTH
    scene.render.resolution_y=HEIGHT
    scene.render.resolution_percentage=100
    camera=scene.camera
    camera.data.type='ORTHO'
    camera.data.ortho_scale=WIDTH/PX
    camera.matrix_world=Matrix.Translation((0,-10,0)) @ Matrix.Rotation(pi/2,4,'X')
    source=[ob for ob in scene.objects if ob.type=='MESH']
    guide=scene.objects.get('ArmGuide')
    # The two temporary instances share all geometry and all four packed maps.
    # The file is opened read-only for this process: no poses are saved back.
    result=[]
    head,factor=lens_frame(bpy.data.objects['Head'])
    for close in (True,False):
        pivot=bpy.data.objects.new('View',None)
        scene.collection.objects.link(pivot)
        # The sleeve must use the armature belonging to its own copy.
        # Parenting the armature to the rotating frame keeps bind space fixed.
        rig=guide
        if guide:
            if close:
                rig=guide.copy()
                scene.collection.objects.link(rig)
            rig.parent=pivot
        for original in source:
            world=original.matrix_world.copy()
            ob=original.copy() if close else original
            if close:
                scene.collection.objects.link(ob)
            # Freeze the actual saved world transform, including calibrated
            # eye parents, before attaching to the turntable.
            if rig and original.parent==guide:
                ob.parent=rig
                ob.modifiers['ArmGuide'].object=rig
            else:
                ob.parent=pivot
            ob.matrix_world=world
        center=head*SCALE if close else np.array([0.,.068,.832])
        result.append((pivot,center,factor if close else 1.,rig))
    return result


def pose(views,index):
    from mathutils import Matrix, Vector
    from lens import AXES
    from master import M,frame
    wave=(_ease(index,159,222)-_ease(index,324,397))
    phase=2.*pi*(index-231.)/161.
    for (pivot,origin,factor,rig),(angles,mag,x,y,move) in zip(views,choreography(index)):
        if rig:
            for side in ('L','R'):
                rig.pose.bones['Forearm.'+side].rotation_euler.z=wave*5.*cos(phase)*pi/180.
                rig.pose.bones['Hand.'+side].rotation_euler.z=wave*7.*sin(phase)*pi/180.
        scale=mag/factor
        if move:
            amount,centre,lens=move
            scale=(1.-amount)*scale+amount*lens
            origin=(1.-amount)*origin+amount*centre
        rotation=frame(M.band(*angles))
        anchor=Vector(((x-WIDTH/2)/PX,0.,(HEIGHT/2-y)/PX))
        pivot.matrix_world=(Matrix.Translation(anchor)
                            @ Matrix(AXES@rotation@AXES.T).to_4x4()
                            @ Matrix.Scale(scale/PX,4)
                            @ Matrix.Translation(Vector(-origin)))

def encode(matte,output):
    filters=(f'[1:v]split=2[one][two];[one]crop={DIVIDER}:1080:0:0[a];'
             f'[two]crop={1920-DIVIDER}:1080:{CROP}:0[b];[a][b]hstack=inputs=2[layer];'
             '[0:v][layer]overlay=format=rgb:shortest=1,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[final]')
    return subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-loop','1','-framerate',str(FPS),
                '-i',str(matte),'-f','image2pipe','-framerate',str(FPS),'-c:v','png','-i','pipe:0',
                '-filter_complex',filters,'-map','[final]','-an','-frames:v',str(COUNT),'-c:v','libx264',
                '-crf','15','-preset','medium','-pix_fmt','yuv420p','-color_primaries','bt709',
                '-color_trc','bt709','-colorspace','bt709','-movflags','+faststart',str(output)],
                stdin=subprocess.PIPE)


def run():
    import bpy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matte',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--key',nargs='+',type=int)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    background=args.matte.resolve()
    output=args.out.resolve()
    if not background.exists() or output.exists():
        raise ValueError('Need an existing matte and a new output path')
    views=setup()
    encoder=None if args.key else encode(background,output)
    try:
        for i in (args.key or range(COUNT)):
            pose(views,i)
            path=background.parent/(f'key-{i:03d}.png' if args.key else 'frame.png')
            bpy.context.scene.render.filepath=str(path)
            bpy.ops.render.render(write_still=True)
            if encoder:
                encoder.stdin.write(path.read_bytes())
            if i%30==0:
                print(f'MOTION {i}/{COUNT}',flush=True)
    finally:
        if encoder:
            encoder.stdin.close()
            status=encoder.wait()
            if status:
                raise RuntimeError(f'Encoder exit {status}')


if __name__=='__main__':
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if '--matte' in sys.argv:
        parser=argparse.ArgumentParser()
        parser.add_argument('--matte',type=Path,required=True)
        parser.add_argument('--version',required=True)
        args=parser.parse_args()
        matte(args.matte,args.version)
    else:
        import sculpt
        run()
