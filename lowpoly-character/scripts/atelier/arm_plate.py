"""Registered sleeve and hand comparison in standing sheet coordinates.

python -B arm_plate.py previous.glb current.glb --joints ARMS.json --out arms.png

Only the +X side of the two neutral GLBs is drawn. The overlay uses the CURRENT
construction data; no joints are estimated from garment centroids.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from form_plate import AA, RULE, TEAL, depth_image, dot, fit, read, text, view
from plates import INK, MUTE, PAPER, RED, heading


ANGLES = (0,-45,90)
WIDTH, HEIGHT, DETAIL = 302, 854, 300
LEFT, GAP, STEP, TOP = 85, 12, 654, 218
AXIS = LEFT+3*STEP


def arm(source):
    parts, uv, atlas = read(source)
    offset = 0
    selected = {}
    for name, triangles in parts.items():
        end = offset+len(triangles)
        if name in ('Sleeves','Cuffs','Hands'):
            keep = triangles[:,:,0].mean(axis=1)>0
            selected[name] = triangles[keep], uv[offset:end][keep]
        offset = end
    xyz, coords = map(np.concatenate,zip(*selected.values()))
    return xyz, coords, atlas, selected['Hands'][0], selected['Cuffs'][0]


def frames(arms, joints):
    """One common scale per row. Centre each azimuth only once on both versions."""
    all_points = np.vstack([a[0].reshape(-1,3) for a in arms]+[joints])
    hands = np.vstack([a[3].reshape(-1,3) for a in arms])
    bottom = hands[:,2].min()-5
    rim = max(a[4][:,:,2].min() for a in arms)
    scale, magnification = np.inf, DETAIL/(rim+21-bottom)
    centres, detail_centres = [], []
    for angle in ANGLES:
        matrix = view(angle,0)
        p = all_points @ matrix.T
        scale = min(scale,fit(p,WIDTH,HEIGHT,13)[0])
        centres.append((p.min(0)+p.max(0))[:2]*.5)
        u = (hands[hands[:,2]<=rim+21] @ matrix.T)[:,0]
        detail_centres.append((u.min()+u.max())*.5)
        magnification = min(magnification,(WIDTH-16)/np.ptp(u))
    full = np.array([WIDTH,HEIGHT])*.5-scale*np.array(centres)
    details = np.column_stack([WIDTH*.5-magnification*np.array(detail_centres),
                               np.full(len(ANGLES),DETAIL+bottom*magnification)])
    return scale,full,magnification,details


def render(data, matrix, scale, origin, h):
    """Rasterize sampled base colour and a fine contour on a transparent page."""
    xyz, uv, tex = data[:3]
    projected = xyz @ matrix.T * (AA*scale)
    projected[:,:,:2] += origin*AA
    depth, ids, weights = depth_image(projected,WIDTH*AA,h*AA)
    hit = ids>=0
    a,b,c = uv[ids[hit]].transpose(1,0,2)
    u,v = weights[hit].T
    coords = np.zeros_like(weights)
    coords[hit] = (a+u[:,None]*(b-a)+v[:,None]*(c-a))*tex.shape[1::-1]-.5
    colour = cv2.remap(tex,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # Only delineate the outline and depth breaks (e.g. one finger before another).
    edge = cv2.morphologyEx(hit.astype('uint8'),cv2.MORPH_GRADIENT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))).astype(bool)
    near = np.where(hit,depth,0.)
    for axis in (0,1):
        edge |= hit & np.roll(hit,1,axis) & (np.abs(near-np.roll(near,1,axis))>AA*scale*3)
    colour[edge] = ImageColor.getrgb(INK)
    rgba = Image.fromarray(np.dstack([colour,(hit|edge).astype('uint8')*255]))
    return rgba.resize((WIDTH,h),Image.Resampling.LANCZOS)


def measurements(points):
    vectors = np.diff(points,axis=0)
    lengths = np.linalg.norm(vectors,axis=1)
    if np.any(lengths<1e-6):
        raise ValueError('Two consecutive arm anchors coincide')
    a,b = vectors[:2],vectors[1:3]
    turn = np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(axis=1)))
    return lengths,turn


def guide(page, side, xyz, scale, origin, tag, draft):
    """Construction lines are deliberate annotations, not an X-ray of a GLB rig."""
    g = ImageDraw.Draw(page)
    kind = '假设轴 · 校样' if draft else '当前版 · 构造轴'
    text(g,AXIS,151,'04',RED,30,'lm','number')
    text(g,AXIS+53,149,kind,INK,29,'lm','title')
    text(g,page.width-46,151,'正侧  +90°',MUTE,20,'rm')
    text(g,AXIS+WIDTH/2,194,tag,MUTE,22,'mm','number')
    page.paste(side,(AXIS,TOP),side.getchannel('A').point(lambda a:a*.48))
    points = (xyz@view(90,0).T)[:,:2]*scale+origin+[AXIS,TOP]
    lengths,turn = measurements(xyz)
    labels = ('肩','肘','腕','掌','中指尖')
    # Leave enough room for labels even if the wrist sits close to the palm.
    label_y = points[:,1].copy()
    for i in range(1,5):
        label_y[i] = max(label_y[i],label_y[i-1]+49)
    label_y[-1] = min(label_y[-1],TOP+HEIGHT-16)
    for i in range(3,-1,-1):
        label_y[i] = min(label_y[i],label_y[i+1]-49)
    ink = ImageDraw.Draw(page,'RGBA')
    path = list(map(tuple,points))
    ink.line(path,(255,255,255,195),9,joint='curve')
    ink.line(path,ImageColor.getrgb(TEAL)+(232,),4,joint='curve')
    for i,((x,y),ly) in enumerate(zip(path,label_y)):
        accent = i in (1,2)
        shade = RED if accent else TEAL
        edge = AXIS+WIDTH+6
        ink.line([(x,y),(edge-16,y),(edge,ly),(edge+16,ly)],ImageColor.getrgb(shade)+(198,),2)
        if accent:
            ink.ellipse((x-15,y-15,x+15,y+15),fill=(255,252,248,134),outline=RED,width=2)
        dot(g,x,y,shade,9 if accent else 6)
        text(g,edge+26,ly,labels[i],shade,25 if accent else 21)
        if accent:
            text(g,page.width-45,ly,f'{turn[i-1]:.1f}°',RED,28,'rm','number')
        else:
            text(g,page.width-45,ly,f'Z  {xyz[i,2]:.1f}',MUTE,18,'rm')
    text(g,AXIS,TOP+HEIGHT+34,'三维线段长度',INK,24)
    text(g,page.width-46,TOP+HEIGHT+34,'原设定单位',MUTE,18,'rm')
    for i,length in enumerate(lengths):
        y = TOP+HEIGHT+99+i*56
        g.line((AXIS,y-29,page.width-44,y-29),fill=RULE,width=1)
        text(g,AXIS,y,labels[i]+'  →  '+labels[i+1],MUTE,22)
        text(g,page.width-46,y,f'{length:.1f}',INK,26,'rm','number')
    y = TOP+HEIGHT+99+4*56
    g.line((AXIS,y-29,page.width-44,y-29),fill=RULE,width=2)
    text(g,AXIS,y,'上臂  :  前臂',TEAL,22)
    text(g,page.width-46,y,f'{lengths[0]/lengths[1]:.2f}  :  1',TEAL,26,'rm','number')


def plate(previous,current,joints,out):
    previous,current = Path(previous),Path(current)
    data = json.loads(Path(joints).read_text(encoding='utf-8-sig'))
    draft = previous.samefile(current) or data.get('draft',False)
    xyz = np.asarray(data['joints_sheet'],float)
    if xyz.shape!=(5,3) or not np.isfinite(xyz).all() or np.any(xyz[:,0]<=0):
        raise ValueError('Expected five finite +X shoulder-to-fingertip anchors in joints_sheet')
    arms = [arm(previous),arm(current)]
    tags = [p.stem.split('_')[-1] for p in (previous,current)]
    scale,full,mag,detail = frames(arms,xyz)
    page = Image.new('RGB',(2600,1524),PAPER)
    g = ImageDraw.Draw(page)
    note = '排版校样 · 假设轴线，不作版本验收' if draft else '正 X 侧　·　同一正交标尺　·　中性姿态与内嵌底色'
    heading(page,'米多岚　／　从肩到指尖',note)
    text(g,45,194,'Z',MUTE,19,'mm','number')
    for z in range(0,850,50):
        y = TOP+full[0,1]-z*scale
        if TOP<y<TOP+HEIGHT:
            g.line((LEFT-10,y,AXIS-24,y),fill='#e2dde1',width=1)
            text(g,LEFT-21,y,str(z),MUTE,18,'rm')
    text(g,LEFT,TOP+HEIGHT+34,f'腕指局部　／　相对上排放大 {mag/scale:.2f} 倍',INK,22)
    text(g,AXIS-43,TOP+HEIGHT+34,'每组共用同一原点，不按手指位置重新对齐。',MUTE,20,'rm')
    for j,(angle,caption) in enumerate(zip(ANGLES,['正面','斜面','正侧面'])):
        left = LEFT+j*STEP
        text(g,left,151,f'{j+1:02}',RED,30,'lm','number')
        text(g,left+53,149,caption,INK,29,'lm','title')
        text(g,left+2*WIDTH+GAP,151,'方位 '+(f'{angle:+}°' if angle else '0°'),MUTE,20,'rm')
        g.line((left+STEP-19,137,left+STEP-19,TOP+HEIGHT+3),fill=RULE,width=2)
        for i,data in enumerate(arms):
            x = left+(WIDTH+GAP)*i
            text(g,x+WIDTH/2,194,tags[i],MUTE if i==0 else RED,22,'mm','number')
            whole = render(data,view(angle,0),scale,full[j],HEIGHT)
            page.paste(whole,(x,TOP),whole)
            if angle==90 and i==1:
                guide(page,whole,xyz,scale,full[j],tags[i],draft)
            close = render(data,view(angle,0),mag,detail[j],DETAIL)
            y = TOP+HEIGHT+64
            g.rectangle((x,y,x+WIDTH-1,y+DETAIL-1),fill='#e9e5ec')
            page.paste(close,(x,y),close)
    g.line((44,1463,page.width-44,1463),fill=RULE,width=2)
    legend = '测试校样，所有轴点仅供排版。' if draft else '右栏为新版肩、肘、腕、掌的真实骨架端点与中指尖投影。'
    text(g,44,1493,legend+'肘腕转角按前后两段的三维方向计算，伸直为 0°。',MUTE,20)
    text(g,page.width-44,1493,'1 单位 = 2 毫米',MUTE,20,'rm')
    out = Path(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    page.save(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('current',type=Path)
    parser.add_argument('--joints',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    plate(args.previous,args.current,args.joints,args.out)
