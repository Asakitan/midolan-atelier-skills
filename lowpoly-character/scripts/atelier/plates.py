"""Arrange the actual renders and the reference; never retouch a face on a plate."""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.append(str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts/atelier'))
from figure_camera import COLUMNS, WINDOWS, HALF_WIDTH, CENTRE_Y, HEEL_REGION

PAPER='#f7f5f1'
INK='#31283d'
MUTE='#746883'
RED='#984958'
FONTS=Path('C:/Windows/Fonts')


@lru_cache(maxsize=8)
def font(size, family='sans'):
    file={'title':'NotoSerifSC-VF.ttf','number':'georgiai.ttf','sans':'msyh.ttc'}[family]
    return ImageFont.truetype(str(FONTS/file),size)


def backdrop(w,h):
    x=(np.arange(w,dtype=np.float32)/w-.44)[None,:]
    y=(np.arange(h,dtype=np.float32)/h-.31)[:,None]
    ratio=np.clip(x*x+1.18*y*y,0,1)**.64
    light=np.array([239,236,244],np.float32)
    shade=np.array([149,164,197],np.float32)
    return Image.fromarray((light+ratio[:,:,None]*(shade-light)).astype(np.uint8))


def panel(src,w,h):
    with Image.open(src) as im:
        im=im.convert('RGBA')
        im.thumbnail((w,h),Image.Resampling.LANCZOS)
        sheet=backdrop(w,h)
        sheet.paste(im,((w-im.width)//2,(h-im.height)//2),im)
        return sheet


def heading(canvas,title,remark):
    g=ImageDraw.Draw(canvas)
    w=canvas.width
    g.text((43,26),title,font=font(44,'title'),fill=INK)
    g.text((w-43,54),remark,font=font(22),fill=MUTE,anchor='rm')
    g.line((44,109,w-44,109),fill='#d3cdd5',width=2)
    g.line((44,109,164,109),fill=RED,width=3)


def grid(dest, title, comment, files, columns, w,h, *, full=False):
    pad=44
    gap=15
    rows=(len(files)+columns-1)//columns
    canvas=Image.new('RGB',(pad*2+columns*w+(columns-1)*gap,
                            139+rows*(h+78)+15),PAPER)
    heading(canvas,title,comment)
    g=ImageDraw.Draw(canvas)
    for i,(file,caption) in enumerate(files):
        x=pad+(i%columns)*(w+gap)
        y=137+(i//columns)*(h+78)
        if full:
            with Image.open(file) as source:
                source=source.convert('RGBA')
                source.thumbnail((w,h),Image.Resampling.LANCZOS)
                canvas.paste(source,(x+(w-source.width)//2,y+(h-source.height)//2),source)
        else:
            canvas.paste(panel(file,w,h),(x,y))
        g.text((x,y+h+31),f'{i+1:02}',font=font(23,'number'),anchor='lm',fill=RED)
        g.text((x+49,y+h+31),caption,font=font(21),anchor='lm',fill=INK)
    canvas.save(dest,quality=96,subsampling=0)


def side_by_side(inp, out):
    w,h=590,676
    distance=203
    page=Image.new('RGB',(4*w+3*16+88,h+219),PAPER)
    heading(page,'米多岚　／　同尺度正脸','按眼高和弦圆中心对齐 · 每栏基准瞳距 203 像素 · 不分轴拉伸')
    g=ImageDraw.Draw(page)
    for i,(path,name,midpoint,ipd) in enumerate(inp):
        with Image.open(path) as source:
            im=source.convert('RGBA')
        ratio=ipd/distance
        a,b=midpoint
        # Same apparent IPD and same neutral eye height, with no independent X/Y gain.
        left,top=a-w*.5*ratio,b-463*ratio
        crop=im.transform((w,h),Image.Transform.AFFINE,
                        (ratio,0.,left,0.,ratio,top),resample=Image.Resampling.BICUBIC)
        cell=backdrop(w,h)
        cell.paste(crop,(0,0),crop)
        x=44+i*(w+16)
        page.paste(cell,(x,137))
        g.text((x,137+h+34),f'{i+1:02}',font=font(23,'number'),anchor='lm',fill=RED)
        g.text((x+44,137+h+34),name,font=font(22),anchor='lm',fill=INK)
    page.save(out)


def profile_proof(previous,current,dest,before,after):
    """Identical orthographic framing in both rows. No per-view retargeting."""
    views=[('front','正面',282.,0.,702.),('quarter','右转 43°',322.,32.,702.),
           ('side','左侧 90°',291.,-65.,702.)]
    w,h,pad,gap=655,637,42,12
    page=Image.new('RGB',(pad*2+3*w+2*gap,136+2*(h+64)),PAPER)
    heading(page,'米多岚　／　脸型与侧眼','上下同一镜位、同一比例 · 视线随头 · 无镜头追踪')
    g=ImageDraw.Draw(page)
    for row,(folder,tag) in enumerate(((previous,before),(current,after))):
        top=136+row*(h+64)
        for i,(name,label,width,offset,center) in enumerate(views):
            xx=pad+(w+gap)*i
            with Image.open(folder/(name+'.png')) as src:
                im=src.convert('RGBA')
            # The factor is the same in X/Y and is determined by camera width.
            scale=im.width/width
            step=scale*180./w
            left=im.width/2-w*step/2+offset*scale
            up=im.height/2-h*step/2+(center-688)*scale
            tile=im.transform((w,h),Image.Transform.AFFINE,
                   (step,0.,left,0.,step,up),resample=Image.Resampling.BICUBIC)
            cell=backdrop(w,h)
            cell.paste(tile,(0,0),tile)
            page.paste(cell,(xx,top))
            g.text((xx,top+h+24),tag,font=font(24,'number'),fill=RED,anchor='lm')
            g.text((xx+84,top+h+24),label,font=font(21),fill=INK,anchor='lm')
    page.save(dest,quality=97,subsampling=0)


def corner_proof(reference,baseline,front,dest,before,after):
    """Use the same scale at the two iris chords. Only crops, no ink fixes."""
    w,h=1160,326
    page=Image.new('RGB',(1405,145+3*(h+16)+17),PAPER)
    heading(page,'米多岚　／　眼角','正面同尺度 · 内角、下睑与眼尾')
    g=ImageDraw.Draw(page)
    for i,(source,tag) in enumerate(((reference,'原设'),(baseline,before),(front,after))):
        with Image.open(source) as src:
            image=src.convert('RGBA')
        k=1. if i==0 else image.width*57./(282.*176.)
        x,y=(387.,500.) if i==0 else (image.width/2,image.height/2+14.*image.width/282.)
        ratio=k/3.
        eye=image.transform((w,h),Image.Transform.AFFINE,
              (ratio,0.,x-w*ratio/2,0.,ratio,y-192.*ratio),resample=Image.Resampling.BICUBIC)
        top=137+i*(h+16)
        page.paste(eye,(200,top),eye)
        center=top+h/2
        g.text((48,center-22),f'0{i+1}',font=font(20,'number'),fill=RED,anchor='lm')
        g.text((48,center+22),tag,font=font(30,'title' if i==0 else 'number'),fill=INK,anchor='lm')
    page.save(dest)


def confirm_eye_strokes(older,newer):
    """Compare the approved vector strokes, not the hair painted over them."""
    from collections import Counter
    from xml.etree import ElementTree as xml
    from master import M, frame, silhouette
    from paper import Paper
    from stages import PHASES
    from visage import eye

    def paths(doc):
        # Numeric mark/gradient IDs change when another hair is drawn.
        # Resolve references, including the actual clip curves and colours.
        defs={el.get('id'):el for el in doc[0]}
        def data(tag):
            def link(v):
                return data(defs[v[5:-1]]) if v.startswith('url(#') else v
            return (tag.tag,tuple((k,link(v)) for k,v in sorted(tag.items()) if k!='id'),
                    tuple(map(data,tag)))
        def scan(node,clips):
            if node.get('clip-path'):
                clips+= (data(defs[node.get('clip-path')[5:-1]]),)
            if node.tag.endswith('}path'):
                yield (clips,data(node))
            for child in node:
                yield from scan(child,clips)
        return Counter(record for group in doc[2:] for record in scan(group,()))

    p=Paper(PHASES,zoom=1.55,pivot=(640.,586.))
    band=M.band()
    mask=p.clip(silhouette(band)[:,:2])
    for side in (1,-1):
        eye(p,band,side,frame(band),dict(rest=True),[mask],side==1)
    marks=paths(xml.fromstring(p.svg()))
    if not marks:
        raise ValueError('Missing eye vectors')
    for file in (older,newer):
        missing=marks-paths(xml.parse(file.with_suffix('.svg')).getroot())
        if missing:
            raise ValueError(f'{file.name}: {sum(missing.values())} eye paths differ')
    return sum(marks.values())


def approved_proof(choice,drawing,render,dest,version,selected_front=None):
    """A full RGB lock on the chosen drawing; a per-stroke lock on a restyle.
    None of the selected pixels are used to paint the character.
    """
    with Image.open(choice) as source:
        approved=source.convert('RGB')

    def window(path):
        with Image.open(path) as front:
            if front.size!=(1600,1600) or approved.size!=(768,236):
                raise ValueError('This proof needs the calibrated front and selected crop')
            return front.convert('RGB').crop((416,736,1184,972))

    diff=np.any(np.asarray(approved)!=np.asarray(window(selected_front or drawing)),axis=2)
    if np.any(diff):
        raise ValueError(f'Approved artwork no longer matches: {diff.sum()} pixels')
    print('Selected window: 768 x 236, 0 different RGB pixels in the selected front')
    rows=[(approved,'用户选图','2D')]
    if selected_front:
        count=confirm_eye_strokes(selected_front,drawing)
        sample=window(drawing)
        delta=np.any(np.asarray(approved)!=np.asarray(sample),axis=2)
        print(f'Preserved {count} eye paths; restyled window: {delta.sum()} different RGB pixels')
        rows.append((sample,'本版画稿','2D'))
    with Image.open(render) as model:
        step=model.width/282.
        q=step*57./(176.*1.55*1.25)
        tile=model.convert('RGB').transform(approved.size,Image.Transform.AFFINE,
            (q,0,model.width*.5-384*q,0,q,model.height*.5+14.*step-141.8125*q),
            resample=Image.Resampling.BICUBIC)
    rows.append((tile,'模型实渲',version))
    board=Image.new('RGB',(1016,152+248*len(rows)),PAPER)
    heading(board,'米多岚　／　眼睛定稿','正交正面 · 自然视线')
    pen=ImageDraw.Draw(board)
    for i,(image,title,sub) in enumerate(rows):
        top=134+248*i
        board.paste(image,(203,top))
        pen.text((45,top+93),sub,font=font(21,'number'),fill=RED,anchor='lm')
        pen.text((45,top+131),title,font=font(28,'title'),fill=INK,anchor='lm')
    board.save(dest)


def board_match(drawing,shots,dest):
    """Use the original paper and the saved camera centres, not box fitting."""
    plan=json.loads((drawing/'midolan_plan.json').read_text(encoding='utf8'))
    width,height=470,1088
    page=Image.new('RGB',(2*width*3+140,137+height+99),PAPER)
    heading(page,'米多岚　／　先画后建','左列原画、右列实渲　·　每对共用同一机位与倍率　·　中组采用有限距离透视')
    g=ImageDraw.Draw(page)
    board=Image.open(drawing/'midolan_figure.png').convert('RGB')
    for i,(name,span,shift) in enumerate([('正面',(26,461),0),('左转 28° · 俯视 4.5°',(474,819),-46),
                                         ('正侧面',(823,1260),42)]):
        cx,cy=plan['views'][i]['centre']
        x=40+i*(width*2+30)
        y=136
        # The shift only changes the pair's paper margins, never either scale.
        centre=width//2+shift
        page.paste('#fffdfb',(x,y,x+width*2,y+height))
        a,b=span
        src=board.crop((2*a,232,2*b,2316)).resize((b-a,1042),Image.Resampling.LANCZOS)
        page.paste(src,(round(x+centre+a-cx),round(y+height/2+116-cy)))
        with Image.open(shots/f'paper-{i}.png') as raw:
            left=raw.width//2-2*centre
            render=raw.crop((left,0,left+2*width,2*height)).resize((width,height),Image.Resampling.LANCZOS)
        page.paste(render,(x+width,y),render)
        for j,label in enumerate(('原画' if i!=1 else '体块','实渲')):
            cell=x+j*width
            g.line((cell+25,y+height,cell+width-25,y+height),fill='#d8d0d8',width=2)
            g.text((cell+width*.5,y+height+39),name+'　／　'+label,
                   font=font(25),fill=RED if not j else INK,anchor='mm')
    page.save(dest)


def length_match(images,versions,dest):
    """Use the actual cage stations under a shared side camera, not the alpha bbox."""
    (_,yc,zc),width,height=HEEL_REGION
    k=8
    w,h=round(width*k),round(height*k)
    page=Image.new('RGB',(2*w+112,h+423),PAPER)
    g=ImageDraw.Draw(page)
    feet=[]
    for version in versions:
        stem='midolan_'+version
        data=json.loads((dest.parent/f'{stem}_anatomy.json').read_text(encoding='utf8'))
        if data['source']!=stem+'.blend':
            raise ValueError(f'{stem}: anatomy report is from another source')
        feet.append(data['foot'])
    delta=2*(feet[1]['length_y']-feet[0]['length_y'])
    change=100*(feet[1]['length_y']/feet[0]['length_y']-1.)
    if any(abs(feet[0][key]-feet[1][key])>.01 for key in ('heel_y','ground_min_z')):
        raise ValueError('Heel or ground moved: repeat the standing fit before comparing soles')
    heading(page,'米多岚　／　足长与支撑',
            f'脚跟和地面固定　·　同一正交镜头　　足长 {delta:+.2f} mm　／　{change:+.2f}%')
    for i,(src,version,foot) in enumerate(zip(images,versions,feet)):
        x,y=44+i*(w+24),141
        with Image.open(src) as im:
            if abs(im.width/im.height-width/height)>.001:
                raise ValueError('Expected the calibrated heel camera')
            sample=im.convert('RGBA').resize((w,h),Image.Resampling.LANCZOS)
            bg=backdrop(w,h)
            bg.paste(sample,(0,0),sample)
            page.paste(bg,(x,y))
        heel=x+w/2+(yc-foot['heel_y'])*k
        tip=heel+k*foot['length_y']
        base=y+h/2+zc*k
        stations={s['fraction']:s for s in foot['stations']}
        # Each height guide is anchored at the same fraction, not at the same X.
        instep=stations[.55]['upper_z']
        u,v=heel+.55*(tip-heel),base-instep*k
        g.line((u,v,u+48,v-57,x+w-36,v-57),fill='#766982',width=2)
        g.ellipse((u-5,v-5,u+5,v+5),outline=INK,fill=PAPER,width=2)
        g.text((x+w-36,v-76),f'足背高　{instep*2:.2f} mm',font=font(21),fill=INK,anchor='rs')
        g.text((x+w-35,y+35),version,font=font(34,'number'),fill=INK,anchor='rt')
        line=base+31
        for pos in (heel,tip):
            g.line((pos,line-9,pos,line+9),fill=INK,width=2)
        g.line((heel,line,tip,line),fill=INK,width=2)
        if i:
            old=heel+k*feet[0]['length_y']
            g.line((old,line,tip,line),fill=RED,width=6)
            g.line((old,line-10,old,line+10),fill=RED,width=2)
        g.text((x,y+h+40),'调整后' if i else '调整前',font=font(25),fill=RED if i else MUTE,anchor='lm')
        g.text((x+w,y+h+39),f"{foot['length_y']*2:.2f} mm",font=font(37,'number'),fill=INK,anchor='rm')
        for j,(label,n) in enumerate([('内弓下缘',stations[.4]['medial_z']),
                                     ('外弓下缘',stations[.4]['lateral_z']),
                                     ('前掌横宽',stations[.7]['full_width_x'])]):
            at=x+j*(w+20)//3
            g.line((at,y+h+86,at+286,y+h+86),fill='#d3cdd5',width=2)
            g.text((at,y+h+129),label,font=font(22),fill=MUTE,anchor='lm')
            g.text((at+286,y+h+128),f'{2*n:.2f}',font=font(30,'number'),fill=INK,anchor='rm')
    g.line((44,h+329,page.width-44,h+329),fill='#d3cdd5',width=2)
    g.text((44,h+371),'沿跟尖纵轴量取　／　40% 处取内外各三分区最低点，55% 处取足背最高点，70% 处量横向跨度。',
           font=font(21),fill=MUTE,anchor='lm')
    g.text((page.width-44,h+371),'单位　mm　／　红段为本次足长变化',font=font(21),fill=RED,anchor='rm')
    page.save(dest)


def distal_match(drawing,shots,dest):
    """Pair pre-model crops with untouched renders; keep principal-point offsets."""

    width=2*HALF_WIDTH
    step=2*width+20
    page=Image.new('RGB',(step*len(COLUMNS)+68,1226),PAPER)
    heading(page,'米多岚　／　手足透视对照',
            '同一只手、同一只脚　　每组左为画稿，右为实渲　　首组正交，其余两组为有限距离透视')
    g=ImageDraw.Draw(page)
    views=(('手背 · 正侧','指缘 · 俯 24°','掌心 · 仰 8°'),('内侧 · 足弓','斜俯 30°','足背 · 俯 64°'))
    board=Image.open(drawing/'midolan_distal.png').convert('RGB')
    y=142
    for j,(a,b) in enumerate(WINDOWS):
        h=b-a
        for i,cx in enumerate(COLUMNS):
            x=44+i*step
            # The optical centre on the paper does not depend on the model.
            cy=CENTRE_Y[j][i]
            src=board.crop((int(2*cx)-width,2*a,int(2*cx)+width,2*b))
            with Image.open(shots/f'detail-{j}-{i}.png') as raw:
                top=raw.height//2+int(2*(a-cy))
                if top<0 or top+2*h>raw.height or raw.width!=2*width:
                    raise ValueError('Unexpected detail camera or render size')
                render=raw.crop((0,top,raw.width,top+2*h)).convert('RGBA')
            page.paste('#fffdfb',(x,y,x+2*width,y+h))
            page.paste(src.resize((width,h),Image.Resampling.LANCZOS),(x,y))
            model=render.resize((width,h),Image.Resampling.LANCZOS)
            page.paste(model,(x+width,y),model)
            g.line((x+width,y+8,x+width,y+h-8),fill='#eee8e7',width=1)
            g.line((x+18,y+h,x+2*width-18,y+h),fill='#d8d0d8',width=2)
            for k,label in enumerate(('画稿','实渲')):
                g.text((x+(k+.5)*width,y+h+37),label+'　／　'+views[j][i],
                       font=font(24),fill=RED if k==0 else INK,anchor='mm')
        y+=h+91
    page.save(dest)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['render','study','drawing','baseline','reference','out']:
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--version',required=True)
    ap.add_argument('--heel-reference',type=Path,help='Prior heel view. Requires both versioned anatomy reports in --out')
    ap.add_argument('--board',action='store_true',help='Include calibrated pre-model drawings and paper cameras')
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--selection',type=Path)
    ap.add_argument('--selected-front',type=Path,help='Prior approved PNG with its SVG; compare eye paths across restyles')
    ap.add_argument('--baseline-version',required=True)
    args=ap.parse_args()
    r=args.render
    s=args.study
    d=args.drawing
    version=args.version
    args.out.mkdir(exist_ok=True,parents=True)
    def deliver(suffix):
        return args.out/f'midolan_{version}_{suffix}'
    if args.board:
        board_match(d,s,deliver('from_board.png'))
        distal_match(d,s,deliver('distal.png'))
    if args.heel_reference:
        length_match([args.heel_reference,s/'heel.png'],[args.baseline_version,version],deliver('length.png'))
    if args.selection:
        approved_proof(args.selection,d/'midolan_front.png',r/'front.png',deliver('eyes.png'),version,
                       args.selected_front)
    if args.previous:
        profile_proof(args.previous,r,deliver('profile.jpg'),args.baseline_version,version)
        grid(deliver('sleeves.png'),'米多岚　／　袖口与手腕','原镜位 · 同一足线 · 自然垂手',
             [(root/f'arm-{view}.png',v+' · '+label)
              for view,label in [('right','右侧 90°'),('oblique','左转 32°')]
              for root,v in [(args.previous,args.baseline_version),(s,version)]],4,427,754)
        grid(deliver('garment.png'),'米多岚　／　白衬弧面与袖口','同一正交镜位 · 每列等比对照',
             [(root/f'garment-{view}.png',v+' · '+label)
              for root,v in [(args.previous,args.baseline_version),(s,version)]
              for view,label in [('front','正面'),('quarter','左转 47°'),
                                 ('side','正侧面'),('hand','袖口与手指')]],4,536,458)
    corner_proof(args.reference,args.baseline,r/'front.png',deliver('corners.png'),
                 args.baseline_version,version)
    grid(deliver('preview.jpg'),'米多岚　／　全身转面','同一份网格 · 正交投影 · 中性视线',
         [(r/f'full-{name}.png',text) for name,text in [
            ('front','正面'),('oblique','左转 34°'),('side','左侧 90°'),
            ('reverse','斜背 143°'),('back','背面')]],5,536,1000,full=True)
    grid(deliver('stocking.png'),'米多岚　／　白袜布面','连续网格 · 同一张彩色图集 · 灰模不含贴图',
         [(s/f'sock-{key}.png',label) for key,label in [
             ('clay','灰模 · 布面起伏'),('front','正面 · 趾尖明暗'),('top','俯视 · 前掌与脚背'),
             ('profile','侧面 · 足弓与落地'),('turn','斜面 · 弧形压影'),('sole','底面 · 纤维拉伸')]],3,665,536)
    grid(deliver('outfit.png'),'米多岚　／　衣装结构','同一站姿 · 领口与袖口 · 腰封与裙摆',
         [(s/'yoke.png','肩领、菱扣与衬衫'),(s/'sleeve.png','袖口、腕部和指节'),
          (s/'drape.png','腰封与裙褶')],3,672,696)
    grid(deliver('head.jpg'),'米多岚　／　头部转面','完整眼球 · 同一中性头模 · 实际遮挡',
         [(r/'front.png','正面 · 中性'),(s/'ahead.png','左转 22° · 抬头 9° · 自然视线'),
          (s/'slope.png','右转 45° · 低头 12° · 转眼'),(s/'profile-gaze.png','左侧 90° · 自然视线'),
          (s/'crown.png','右转 22° · 低头 24° · 随头'),(s/'behind.png','斜背 157° · 发根')],3,695,695)
    grid(deliver('study.png'),'米多岚　／　结构与视线','上排检查层次 · 下排固定镜位，仅转动眼球',
         [(s/'clay-study.png','素模 · 眼眶与颊面'),(s/'zones.png','后发、鬓发、刘海'),
          (s/'parted.png','收起前发 · 查看眉眼'),(s/'ahead.png','随头向前'),
          (s/'meeting.png','朝向镜头 · 限位内'),(s/'fixation.png','共同目标 · 右上方')],3,660,660)
    grid(deliver('angles.jpg'),'米多岚　／　自然视线','转头不追镜头 · 无水平拉伸',
         [(s/f'rest{yaw}.png',('左转 ' if yaw<0 else '右转 ')+str(abs(yaw))+'°')
              for yaw in (-90,-65,-36,90,65,36)],3,608,608)
    grid(d/'midolan_process.jpg','米多岚　／　原画六步','左转 22° · 抬头 9° · 同一组笔迹',
         [(d/f'midolan_study-{k:02d}.png',label) for k,label in
           [(7,'颅球、头盒与眼眶'),(14,'灰瞳校正与遮挡'),(23,'三色发区'),
            (29,'撤掉辅助层'),(43,'眼睛与肤色'),]]+[(d/'midolan_study.png','发丝与染线')],3,645,645)
    center=(650.,650.+14*1300/282)
    ipd=57.*1300/282
    side_by_side([(args.reference,'原设',(387,500),175.5),
                  (args.baseline,args.baseline_version+' · 旧模实渲',center,ipd),
                  (d/'midolan_front.png','公式原画',(800.,(586+75*1.55)*1.25),176*1.55*1.25),
                  (r/'front.png',version+' · 新模实渲',center,ipd)], deliver('face.png'))
    with Image.open(s/'portrait.png') as raw:
        image=raw.convert('RGBA')
    canvas=backdrop(*image.size)
    canvas.paste(image,(0,0),image)
    canvas.save(deliver('portrait.png'))


if __name__=='__main__':
    main()
