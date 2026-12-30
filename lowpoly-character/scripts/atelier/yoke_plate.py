"""Reproducible shoulder close-ups. Each comparison uses the same timeline and lens.

blender -b MODEL.blend --python-exit-code 1 -P yoke_plate.py -- --render DIR
python -B yoke_plate.py --before DIR --after DIR --out PLATE.png

Add --focus to both commands for the two reported crops. The default still
renders and compares the four complete, matched shoulder windows. With
--focus, --wave-study may name the earlier F160 material study directly.
"""
import argparse
from math import cos, pi
from pathlib import Path
import sys


# Fixed in the standing sheet, never re-centred on the deformed silhouette.
# Match the user's sequence frame 302 (Peace +62) from motion_reel.shot.
# The opposite azimuth keeps the waving forearm clear of the sleeve root.
NEAR = 14.-15.*(.5-.5*cos(pi*62/120))
SHOTS = {
    'Wave': (178,(-46.,-7.,642.),-1,'挥手问好','右肩'),
    'Peace':(303,(52.,-7.,638.),1,'手指比耶','左肩'),
}
VIEWS = {'front':NEAR,'oblique':32.}
WIDTH,HEIGHT = 132.,88.
PIXELS = 576
# Centre, sheet width/height, vertical resolution and half-open source window.
# This is the original sequence camera, independent of subsequent reel edits.
FOCUS_FRAMES = {'Peace':303, 'Wave':160}
FOCUS = {
    'Peace':((24.,-51.,709.),252.*1172/1080,252.,1080,(121,644,917,1007)),
    'Wave':((-55.,-5.,636.),118.,95.,537,None),
}


def camera(clip,view,pixels=PIXELS):
    """Set the evaluated frame and orthographic camera without touching the rig."""
    import bpy
    import lens
    frame,centre,sign,_,_ = SHOTS[clip]
    bpy.context.scene.frame_set(frame)
    return lens.camera((sign*VIEWS[view],1.,0.),region=(centre,WIDTH,HEIGHT),pixels=pixels)


def focus_camera(clip):
    import bpy
    import lens
    centre,w,h,pixels,_ = FOCUS[clip]
    bpy.context.scene.frame_set(FOCUS_FRAMES[clip])
    yaw = NEAR if clip=='Peace' else -6.107
    return lens.camera((yaw,1.,0.),region=(centre,w,h),pixels=pixels)


def render(folder,*,focus=False):
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import bpy
    import sculpt  # install the atelier and lowpoly imports for Blender
    import lens
    folder = Path(folder).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    scene = bpy.context.scene
    lens.settings(final=True)
    if focus:
        scene.eevee.taa_render_samples = 24
    for clip in (FOCUS if focus else SHOTS):
        for view in (('focus',) if focus else VIEWS):
            if focus:
                focus_camera(clip)
            else:
                camera(clip,view)
            scene.render.filepath = str(folder/f'{clip}-{view}.png')
            bpy.ops.render.render(write_still=True)


def plate(before,after,out):
    """Pair whole, unscaled frames. The backgrounds and framing match in each row."""
    from PIL import Image, ImageDraw
    from plates import INK, MUTE, PAPER, RED, backdrop, font, heading

    before,after,out = map(Path,(before,after,out))
    proof = before.samefile(after)
    w,h = round(PIXELS*WIDTH/HEIGHT),PIXELS
    pad,rail,gap = 44,129,20
    left = pad+rail
    group = 98+2*h+gap
    width = 2*pad+rail+2*w+gap
    page = Image.new('RGB',(width,133+2*group+76),PAPER)
    pen = ImageDraw.Draw(page)
    sky = backdrop(w,h)
    remark = '机位校样　·　两列同源，非修改对照' if proof else '同帧同镜位　·　正交近景　·　俯角 1°'
    heading(page,'米多岚　／　披肩与袖根',remark)
    for i,(clip,(frame,_,sign,action,side)) in enumerate(SHOTS.items()):
        top = 130+i*group
        pen.text((pad,top+32),f'{i+1:02}',font=font(32,'number'),fill=RED,anchor='lm')
        pen.text((pad+58,top+30),f'{action}　·　{side}',font=font(30,'title'),fill=INK,anchor='lm')
        pen.text((width-pad,top+32),f'时间轴第 {frame} 帧',font=font(22),fill=MUTE,anchor='rm')
        for row,(view,yaw) in enumerate(VIEWS.items()):
            y = top+76+row*(h+gap)
            pen.text((pad,y+h//2-18),('近正面','斜前')[row],font=font(24),fill=INK,anchor='lm')
            pen.text((pad,y+h//2+23),f'{sign*yaw:+.2f}°',font=font(24,'number'),fill=MUTE,anchor='lm')
            for col,folder in enumerate((before,after)):
                x = left+col*(w+gap)
                if row==0:
                    label = '同源校样' if proof else ('调整前','调整后')[col]
                    pen.text((x+w//2,top+32),label,font=font(25),
                             fill=MUTE if proof or col==0 else RED,anchor='mm')
                path = folder/f'{clip}-{view}.png'
                with Image.open(path) as image:
                    if image.size!=(w,h) or image.mode!='RGBA':
                        raise ValueError(f'{path}: expected {w} by {h} RGBA from yoke_plate.render')
                    page.paste(sky,(x,y))
                    page.paste(image,(x,y),image)
    bottom = page.height-75
    pen.line((pad,bottom,width-pad,bottom),fill='#d3cdd5',width=2)
    pen.text((pad,bottom+34),'观察披肩下沿与黑袖的衔接，再看腋下轮廓。',font=font(21),fill=MUTE,anchor='lm')
    pen.text((width-pad,bottom+34),'肩侧按角色自身标注　·　水平转向右正左负',font=font(21),fill=MUTE,anchor='rm')
    out.parent.mkdir(exist_ok=True,parents=True)
    page.save(out)


def focus_plate(before,after,out,*,wave_study=None):
    """Pair the original collar crop and the uncropped underarm view, pixel for pixel."""
    from PIL import Image, ImageDraw
    from plates import INK, MUTE, PAPER, RED, backdrop, font, heading

    before,after,out = map(Path,(before,after,out))
    proof = before.samefile(after)
    pad,gap,bar = 44,24,82
    rows = []
    for clip,(_,w,h,pixels,window) in FOCUS.items():
        size = round(pixels*w/h),pixels
        x0,y0,x1,y1 = window or (0,0,*size)
        rows.append((clip,size,(x0,y0,x1,y1),x1-x0,y1-y0))
    column = max(row[3] for row in rows)
    width = 2*(pad+column)+gap
    top = 116
    page = Image.new('RGB',(width,top+sum(bar+row[4] for row in rows)+pad),PAPER)
    pen = ImageDraw.Draw(page)
    note = '同源校样　·　非修正结果' if proof else '同帧同镜位　·　原尺寸'
    heading(page,'米多岚　／　袖根衔接',note)
    for i,(clip,size,window,w,h) in enumerate(rows,1):
        name = {'Peace':'比耶　·　双肩','Wave':'挥手　·　腋下'}[clip]
        mid = top+bar//2
        pen.text((pad,mid),f'{i:02}',font=font(30,'number'),fill=RED,anchor='lm')
        pen.text((pad+54,mid),name,font=font(27,'title'),fill=INK,anchor='lm')
        pen.text((width-pad,mid),f'F{FOCUS_FRAMES[clip]}',font=font(24,'number'),fill=MUTE,anchor='rm')
        sky = backdrop(*size).crop(window)
        for col,folder in enumerate((before,after)):
            x = pad+col*(column+gap)+(column-w)//2
            label = '同源校样' if proof else ('前次试样','修正版')[col]
            pen.text((x+w//2,mid),label,font=font(23),anchor='mm',
                     fill=RED if col and not proof else MUTE)
            path = folder/f'{clip}-focus.png'
            if clip=='Wave' and not col and wave_study:
                path = wave_study
            with Image.open(path) as source:
                if source.size!=size or source.mode!='RGBA':
                    raise ValueError(f'{path}: expected {size} RGBA from --focus --render')
                image = source.crop(window)
                page.paste(sky,(x,top+bar))
                page.paste(image,(x,top+bar),image)
        top += bar+h
    out.parent.mkdir(exist_ok=True,parents=True)
    page.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--focus',action='store_true',help='Match the collar and underarm close-ups')
    parser.add_argument('--wave-study',type=Path,help='Prior 667 by 537 F160 view')
    for name in ('render','before','after','out'):
        parser.add_argument('--'+name,type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    pair = (args.before,args.after,args.out)
    if args.render and not any(pair):
        render(args.render,focus=args.focus)
    elif not args.render and all(pair):
        if args.focus:
            focus_plate(*pair,wave_study=args.wave_study)
        else:
            plate(*pair)
    else:
        parser.error('Use --render DIR in Blender, or --before DIR --after DIR --out FILE in Python')


if __name__=='__main__':
    main()
