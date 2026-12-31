"""Compare two posed Blender releases at fixed, orthographic sheet windows.

blender -b MODEL.blend --python-exit-code 1 -P fit_plate14.py -- --render DIR
python -B fit_plate14.py --before OLD --after NEW --out FILE.png

The second command writes FILE.png (hem and drape) and FILE_details.png
(face/neck, feet, isolated gloves and their actual raised position).
"""
import argparse
from pathlib import Path
import sys


# Timeline frame, yaw, pitch, centre in standing sheet units, field width,
# pixel width, pixel height. No camera is fitted anew to a changed silhouette.
# The hem is an estimate of the 321 x 179 web crop, rendered at four times
# its linear resolution. Frame 41 = Idle +40, NOT a recovered timestamp.
SHOTS = {
    'hem':        (41, 2.1,-36.,(10.24,0.,239.71),384.,1284,716),
    'front':      (1,  0.,   0.,(0.,0.,410.),     356., 636,704),
    'chest':      (1,  0.,   0.,(0.,0.,596.),     192., 636,536),
    'return':     (1,-44.,   1.,(0.,0.,596.),     192., 636,536),
    'side':       (1,-90.,   0.,(0.,28.,410.),    356., 636,704),
    'jaw':        (1,  0.,   0.,(0.,-23.,693.),   155., 636,452),
    'neck':       (1,-32., -15.,(0.,-23.,693.),   155., 636,452),
    'feet':       (1,  0.,   0.,(0.,-13.,38.),    100., 636,636),
    'forefoot':   (1,  0.,  51.,(0.,-13.,20.),    100., 636,636),
    'wave':       (178,0.,   0.,(-99.,-117.,728.),123., 636,636),
    'arch':       (1,  87.,  2.,(0.,-12.,33.),    118., 636,483),
    'peace':      (303,6.,   1.,(79.,-126.,734.), 122., 636,483),
    'glove-back': (1,-69.,   0.,(105.,-16.,408.),  73., 312,636),
    'glove-palm': (1, 69.,   0.,(105.,-16.,408.),  73., 312,636),
}


# Same lens for four independent orthographic directions. Shift the centre
# for the depth of the long hair, never auto-fit a silhouette per picture.
VIEWS = {key:(1,yaw,4.,(0.,56. if abs(yaw)==90 else 0.,418.),384.,768,1792)
         for key,yaw in [('anter',0),('left',-90),('rear',180),('right',90)]}


# Same physical density; the enlarged portrait and outer fans need a wider gate.
VIEWS16={key:(1,yaw,4.,(0.,53. if abs(yaw)==90. else -8.,434.),480.,960,1920)
         for key,(_,yaw,*_) in VIEWS.items()}


def render(folder,only):
    """Use the saved animation and material, never move or repose a part."""
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import bpy
    import sculpt  # atelier paths
    import lens

    folder = Path(folder).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    scene = bpy.context.scene
    lens.settings(final=True)
    meshes = [(ob,ob.hide_render) for ob in scene.objects if ob.type=='MESH']
    try:
        views=VIEWS16 if scene.objects['ArmGuide'].get('atelier_edition')==16 else VIEWS
        for name,(frame,yaw,pitch,centre,span,w,h) in {**SHOTS,**views}.items():
            if only and name not in only:
                continue
            scene.frame_set(frame)
            for ob,hidden in meshes:
                ob.hide_render = hidden or (name.startswith('glove-') and ob.name!='Hands')
            lens.camera((yaw,pitch,0.),region=(centre,span,span*h/w),pixels=h)
            scene.render.filepath = str(folder/(name+'.png'))
            bpy.ops.render.render(write_still=True)
    finally:
        for ob,hidden in meshes:
            ob.hide_render = hidden


# One pair is 2 x 636 plus 12. A glove view is 2 x 312 plus the same gap.
MARGIN, PAIR, GAP, GUTTER = 44,1284,12,44


def board(before,after,title,rows,footer):
    """Paste complete original frames. Compare the same camera across a pair."""
    from PIL import Image, ImageDraw
    from plates import INK, MUTE, PAPER, RED, font, heading

    proof = before.samefile(after)
    labels = ('同源校样','同源校样') if proof else ('v013','v014')
    note = '同源排版校样　·　非修正结果' if proof else '每组左侧 v013　·　右侧 v014　／　同帧同镜位'
    width = 2*MARGIN+2*PAIR+GUTTER
    height = 116+sum(96+SHOTS[row[0][1][0]][-1] for row in rows)+67
    page = Image.new('RGB',(width,height),PAPER)
    draw = ImageDraw.Draw(page)
    heading(page,title,note)
    top,idx = 116,0
    for row in rows:
        h = SHOTS[row[0][1][0]][-1]
        for group,(caption,names) in enumerate(row):
            idx += 1
            x = MARGIN+group*(PAIR+GUTTER)
            draw.text((x,top+39),f'{idx:02}',font=font(29,'number'),fill=RED,anchor='lm')
            draw.text((x+51,top+37),caption,font=font(26,'title'),fill=INK,anchor='lm')
            inner = sum(SHOTS[n][-2] for n in names)+(len(names)-1)*GAP
            for i,folder in enumerate((before,after)):
                left = x+i*(inner+(GUTTER if len(row)==1 else GAP))
                draw.text((left+inner//2,top+39),labels[i],font=font(23,'sans' if proof else 'number'),
                          fill=MUTE if proof or not i else RED,anchor='mm')
                for n in names:
                    path = folder/(n+'.png')
                    w,expected_h = SHOTS[n][-2:]
                    with Image.open(path) as src:
                        if src.size!=(w,h) or expected_h!=h or src.mode!='RGBA' or not src.getbbox():
                            raise ValueError(f'{path}: expected a nonempty {w} x {h} RGBA render')
                        tile = Image.new('RGB',src.size,'#dee0ec')
                        tile.paste(src,(0,0),src)
                        page.paste(tile,(left,top+76))
                    left += w+GAP
        top += h+96
    draw.line((MARGIN,top,width-MARGIN,top),fill='#d3cdd5',width=2)
    draw.text((MARGIN,top+32),footer,font=font(21),fill=MUTE,anchor='lm')
    return page


def plate(before,after,out):
    before,after,out = map(Path,(before,after,out))
    out.parent.mkdir(parents=True,exist_ok=True)
    board(before,after,'米多岚　／　裙摆与垂褶',[
        [('仰视　·　裙口与内衬',('hem',))],
        [('腰封与衬衫　·　正面',('chest',)),('白衬包边　·　斜侧',('return',))],
        [('正面　·　裙褶',('front',)),('侧面　·　轮廓',('side',))],
    ],'上排按截图估计机位，仰角 36°　／　下排同尺度平视，保留头发和袖口的遮挡。').save(out)
    board(before,after,'米多岚　／　颈部、手与足',[
        [('颈颌　·　正面',('jaw',)),('颈颌　·　斜仰',('neck',))],
        [('双脚　·　正面',('feet',)),('前掌　·　俯视',('forefoot',))],
        [('手背与掌心',('glove-back','glove-palm')),('挥手　·　袖口',('wave',))],
        [('足弓与脚背',('arch',)),('比耶　·　拇指对掌',('peace',))],
    ],'双脚两组镜头的横向比例相同。手套分离展示时暂隐其他部件，每版先看手背，再看掌心。').save(
        out.with_name(out.stem+'_details.png'))


def turnaround(folder,out,version='v014'):
    from PIL import Image, ImageDraw
    from plates import INK, MUTE, PAPER, RED, font, heading
    w,h=(960,1920) if version=='v016' else (768,1792)
    sheet=Image.new('RGB',(4*w+88,h+246),PAPER)
    heading(sheet,'米多岚　／　四面立姿',version+'     ·     全身同尺　　俯角 4°')
    pen=ImageDraw.Draw(sheet)
    for i,(name,title) in enumerate(zip(VIEWS,('正面','左向','背面','右向'))):
        x=44+w*i
        with Image.open(folder/(name+'.png')) as img:
            if img.size!=(w,h) or img.mode!='RGBA':
                raise ValueError(f'Check the four-view lens: {name}')
            if version=='v016':
                l,t,r,b=img.getchannel('A').getbbox()
                if min(l,t,w-r,h-b)<12:
                    raise ValueError(f'{name}: allow clearance around the hair and hem')
            sheet.paste(img,(x,126),img)
        pen.line((x+32,h+138,x+w-32,h+138),fill='#dbd6dc',width=2)
        pen.text((x+w//2-67,h+179),f'0{i+1}',font=font(26,'number'),fill=RED,anchor='rm')
        pen.text((x+w//2-42,h+178),title,font=font(28,'title'),fill=INK,anchor='lm')
    sheet.save(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('render','before','after','out'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--only',nargs='+',choices=(*SHOTS,*VIEWS))
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    if args.render and not any((args.before,args.after,args.out)):
        render(args.render,args.only)
    elif not args.render and all((args.before,args.after,args.out)):
        plate(args.before,args.after,args.out)
        turnaround(args.after,args.out.with_name(args.out.stem.removesuffix('_fit')+'_views.png'))
    else:
        parser.error('Use --render DIR in Blender, or --before OLD --after NEW --out FILE.png in Python')
