"""Drawing lesson from the exported, standing GLB. No Blender or reference bitmaps.

python -B form_plate.py midolan_v009.glb --out midolan_v009_form.png

The front view samples the built-in atlas. Insets isolate real mesh parts; solid
and broken sections are classified against just the parts in the respective view.
All measurements below are in the original sheet axes (+X right, +Y back, +Z up).
"""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageColor, ImageDraw

from inspect_glb import GLB, instances, mesh_geometry, surfaces
from plates import PAPER, INK, MUTE, RED, font, heading
from tailor_measure import cuff_rims, registered

TEAL, GUIDE, RULE = '#2d7579', '#a992af', '#d7d0d7'
AA = 2


def read(source,*,controls=None):
    glb = GLB(Path(source))
    materials = surfaces(glb)[1]
    parts, coords, images, errors = {}, [], set(), []
    for _, node, world, _ in instances(glb.doc):
        desc, tri = mesh_geometry(glb, node, world, materials, errors)
        if controls is not None and desc['name']=='Hands':
            controls['rings']=node.get('extras',{}).get('digit_stations')
        parts[desc['name']] = tri[:, :, [0, 2, 1]] * [500., -500., 500.]
        for prim in glb.doc['meshes'][node['mesh']]['primitives']:
            tex = materials[prim['material']]['maps']['baseColorTexture']
            images.add(tex['image'])
            uv = glb.array(prim['attributes'][f"TEXCOORD_{tex['uv']}"])
            idx = glb.array(prim['indices']) if 'indices' in prim else np.arange(len(uv))
            coords.append(uv[idx.reshape(-1, 3)])
    if errors or len(images) != 1:
        raise ValueError(errors or 'Expected a common base-colour atlas')
    image = glb.doc['images'][images.pop()]
    with Image.open(BytesIO(glb.view(image['bufferView']))) as atlas:
        return parts, np.concatenate(coords), np.asarray(atlas.convert('RGB'))


def cut(tri, axis, offset):
    """Intersect the three edges of each triangle with one sheet plane."""
    above = tri[:, :, axis] > offset
    i, j = np.nonzero(above != np.roll(above, -1, axis=1))
    a, b = tri[i, j], tri[i, (j+1) % 3]
    u = (offset-a[:, axis])/(b[:, axis]-a[:, axis])
    seg = (a+(b-a)*u[:, None]).reshape(-1, 2, 3)
    return seg[np.linalg.norm(seg[:, 1]-seg[:, 0], axis=1) > 1e-7]


def section(tri, axis, offset):
    """Follow the longest closed contour; wrist sections can also cut the thumb."""
    edges = defaultdict(set)
    for a, b in cut(tri, axis, offset).round(6):
        if np.array_equal(a,b):
            continue
        edges[tuple(a)].add(tuple(b))
        edges[tuple(b)].add(tuple(a))
    rings = []
    while edges:
        start = next(iter(edges))
        loop = [start]
        while loop[-1] in edges:
            a = loop[-1]
            b = min(edges[a])
            loop.append(b)
            for x, y in ((a,b), (b,a)):
                edges[x].remove(y)
                if not edges[x]:
                    del edges[x]
            if b == start:
                rings.append(np.array(loop))
                break
    if not rings:
        raise ValueError(f'No closed section on axis {axis} at {offset:.3f}')
    return max(rings, key=lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def below(tri, z):
    """Clip just the displayed portion of the tube, without changing the GLB."""
    low = tri[:, :, 2] <= z
    extra = []
    for row in tri[low.any(axis=1) & ~low.all(axis=1)]:
        poly = []
        for a, b in zip(row, np.roll(row,-1,axis=0)):
            if a[2] <= z:
                poly.append(a)
            if (a[2] <= z) != (b[2] <= z):
                poly.append(a+(b-a)*((z-a[2])/(b[2]-a[2])))
        extra.extend([poly[0], poly[i], poly[i+1]] for i in range(1,len(poly)-1))
    return np.concatenate([tri[low.all(axis=1)], np.array(extra).reshape(-1,3,3)])


def digits(hand,count):
    """Recover the five pole fans from the triangles, not vertex order or UV seams.

    Traverse eight neighbours at each level. The ring count and bend
    locations are recorded on the hand, not inferred from a UV seam.
    """
    vertices, idx = np.unique(hand.reshape(-1,3), axis=0, return_inverse=True)
    adjacency = [set() for _ in vertices]
    for i, j, k in idx.reshape(-1,3):
        adjacency[i].update((j,k))
        adjacency[j].update((i,k))
        adjacency[k].update((i,j))
    fingers = []
    for seed, links in enumerate(adjacency):
        if len(links) != 8:
            continue
        shell, seen, chain = {seed}, set(), [vertices[[seed]]]
        for _ in range(count+1):
            seen |= shell
            shell = set().union(*(adjacency[n] for n in shell)) - seen
            if len(shell) != 8:
                break
            q = vertices[sorted(shell)]
            xy = q-q.mean(axis=0)
            plane = np.linalg.svd(xy, full_matrices=False)[2][:2]
            a, b = plane @ xy.T
            chain.append(q[np.argsort(np.arctan2(b,a))])
        else:
            tube = hand[np.isin(idx.reshape(-1,3),list(seen|shell)).all(axis=1)]
            fingers.append((vertices[seed,1],chain,tube))
    if len(fingers) != 5:
        raise ValueError('Expected five octagonal fingertip fans')
    return [(chain,tube) for _,chain,tube in sorted(fingers,key=lambda f:f[0])]


def view(azimuth, elevation):
    """Orthogonal screen basis: to the right, down, then towards the observer."""
    a, e = np.radians([azimuth, elevation])
    c, s, h, v = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    return np.array([[c,s,0], [s*v,-c*v,-h], [s*h,-c*h,v]])


@njit
def depth_image(t, w, h):
    """Store the nearest triangle and barycentrics per oversampled pixel."""
    depth = np.full((h,w), -np.inf, np.float32)
    face = np.full((h,w), -1, np.int32)
    weights = np.empty((h,w,2), np.float32)
    for i in range(len(t)):
        x,y,z = t[i,0]
        bx,by,bz = t[i,1]
        cx,cy,cz = t[i,2]
        det = (bx-x)*(cy-y)-(by-y)*(cx-x)
        if abs(det) < 1e-9:
            continue
        for r in range(max(0,int(np.ceil(min(y,by,cy)))), min(h,int(max(y,by,cy))+1)):
            for k in range(max(0,int(np.ceil(min(x,bx,cx)))), min(w,int(max(x,bx,cx))+1)):
                u = ((k-x)*(cy-y)-(r-y)*(cx-x))/det
                v = ((r-y)*(bx-x)-(k-x)*(by-y))/det
                if min(u,v,1-u-v) < -1e-8:
                    continue
                d = z+u*(bz-z)+v*(cz-z)
                if d>depth[r,k]:
                    depth[r,k] = d
                    face[r,k] = i
                    weights[r,k,0] = u
                    weights[r,k,1] = v
    return depth,face,weights


def fit(points,w,h,margin=12):
    xy = points.reshape(-1,points.shape[-1])[:,:2]
    lo,hi = xy.min(axis=0),xy.max(axis=0)
    scale = np.min((np.array([w,h])-2*margin)/(hi-lo))
    return scale,(np.array([w,h])-scale*(lo+hi))*.5


def lighting(tri,index,weights):
    """Keep the broad facets; temper alternating diagonals on curved cloth."""
    n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    n /= np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True))
    verts,idx = np.unique(tri.reshape(-1,3).round(5),axis=0,return_inverse=True)
    normals = np.zeros_like(verts)
    np.add.at(normals,idx.ravel(),np.repeat(n,3,axis=0))
    normals /= np.maximum(1e-9,np.linalg.norm(normals,axis=1,keepdims=True))
    # Interpolate the vertex light with the same barycentrics as the depth.
    lamp = [-.48,-.55,.68]
    smooth = (normals@lamp)[idx.reshape(-1,3)]
    u,v = weights.T
    a,b,c = smooth[index].T
    light = (.74*(a+u*(b-a)+v*(c-a))+.26*(n@lamp)[index])*np.sign(n[index,2])
    return (.28+.59*light.clip(-.44,1)+.12*np.clip((light-.44)/.12,0,1))[:,None]


class Study:
    """Render once, then compare centre-line samples to that part's depth surface."""
    def __init__(self, parts, angle, w, h, atlas=None):
        self.w,self.h = w,h
        self.rot = view(*angle)
        t = np.concatenate(list(parts.values())) @ self.rot.T
        self.scale,self.origin = fit(t,w,h)
        self.scale *= AA
        self.origin *= AA
        t *= self.scale
        t[:,:,:2] += self.origin
        self.depth,index,weights = depth_image(t,AA*w,AA*h)
        pix = index>=0
        groups = np.repeat(np.arange(len(parts)),[len(q) for q in parts.values()])[index]
        rgb = np.full((*pix.shape,3),ImageColor.getrgb(PAPER),np.uint8)
        if atlas is not None:
            self.front_ids = np.where(pix,groups,-1)
            coords, tex = atlas
            a,b,c = coords[index[pix]].transpose(1,0,2)
            u,v = weights[pix].T
            uv = a+u[:,None]*(b-a)+v[:,None]*(c-a)
            x,y = (uv * tex.shape[1::-1]).astype(int).T
            rgb[pix] = tex[y.clip(0,len(tex)-1),x.clip(0,tex.shape[1]-1)]
        else:
            tones = {'Torso':('#c3b4c8','#fffaf2'),'Placket':('#cdc0c1','#fffef9'),
                     'Collar':('#71647e','#d0c6d7'),'Jabot':('#a69db4','#fffefe'),
                     'Sleeves':('#817b94','#ded9e8'),'Cuffs':('#bdafc7','#fffbf1'),
                     'Hands':('#b5acbf','#fff8ed'),'Legs':('#b0b0c8','#fffcf2')}
            palettes = np.array([[ImageColor.getrgb(k) for k in tones[name]] for name in parts])
            mix = lighting(t,index[pix],weights[pix])
            rgb[pix] = palettes[groups[pix],0]*(1-mix)+palettes[groups[pix],1]*mix
            edges = np.zeros_like(pix)
            for axis in (0,1):
                other = np.roll(self.depth,1,axis=axis)
                edges |= pix & (other>-np.inf) & ((np.roll(groups,1,axis=axis)!=groups) |
                                                  (np.abs(other-self.depth.clip(-1e8,None))>AA*5))
            inner = cv2.dilate(edges.astype(np.uint8),np.ones((2,2),np.uint8)).astype(bool)
            rgb[inner & pix] = [110,94,125]
        exterior = cv2.morphologyEx(pix.astype(np.uint8),cv2.MORPH_GRADIENT,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        rgb[exterior>0] = ImageColor.getrgb(INK)
        self.image = Image.fromarray(rgb)
        self.pen = ImageDraw.Draw(self.image,'RGBA')

    def project(self,q):
        xyz = (np.asarray(q)@self.rot.T)*self.scale
        xyz[...,:2] += self.origin
        return xyz

    def plane(self,loop,tone):
        self.pen.polygon([tuple(p) for p in self.project(loop)[:,:2]],ImageColor.getrgb(tone)+(34,))

    def line(self,points,tone,weight=2.5):
        # Sample by projected length. Test the spine before giving it pen width.
        q = self.project(points)
        path = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1))]
        s = np.linspace(0,path[-1],max(2,int(np.ceil(path[-1]))+1))
        x,y,d = [np.interp(s,path,c) for c in q.T]
        i,j = np.rint(y).astype(int),np.rint(x).astype(int)
        nearest = self.depth[i.clip(0,self.depth.shape[0]-1), j.clip(0,self.depth.shape[1]-1)]
        visible = d>=nearest-1.3
        kind = np.where(visible,1,np.where(s%(11*AA)<6*AA,2,0))
        ends = np.r_[0,np.flatnonzero(np.diff(kind))+1,len(s)]
        for start,end in zip(ends,ends[1:]):
            if not kind[start]:
                continue
            span = slice(start,end+1)
            self.pen.line(list(zip(x[span],y[span])),
                          tone if visible[start] else ImageColor.getrgb(tone)+(116,),
                          width=round(weight*AA*(1 if visible[start] else .74)),joint='curve')

    def put(self,page,x,y):
        page.paste(self.image.resize((self.w,self.h),Image.Resampling.LANCZOS),(x,y))


def closed(points):
    return np.vstack([points,points[0]])


def stripe(tri,axis,offsets):
    """Sample the span of the cut, not the cloud of neighbouring vertices."""
    def span(offset):
        line = cut(tri,axis,offset)
        return np.ptp(line[:,:,0]) if len(line) else 0.
    return section(tri,axis,max(offsets,key=span))


def dot(g,x,y,tone,r=5):
    g.ellipse((x-r,y-r,x+r,y+r),fill=tone,outline=PAPER,width=1)


def text(g,x,y,message,colour=INK,size=22,anchor='lm',family='sans'):
    g.text((x,y),message,fill=colour,font=font(size,family),anchor=anchor)


class Detail:
    """Place orthographic sections at equal gains along both axes."""
    def __init__(self,points,w=332,h=250,margin=14):
        self.w,self.h = w,h
        self.scale,self.shift = fit(points,w,h,margin)
        self.image = Image.new('RGB',(w*AA,h*AA),PAPER)
        self.g = ImageDraw.Draw(self.image,'RGBA')

    def line(self,path,tone,weight=2,fill=False,knots=False):
        pts = [tuple(q) for q in ((np.asarray(path)*self.scale+self.shift)*AA)]
        if fill:
            self.g.polygon(pts,ImageColor.getrgb(tone)+(26,))
        self.g.line(pts,tone,round(weight*AA),joint='curve')
        if knots:
            for x,y in pts:
                dot(self.g,x,y,tone,AA*4.5)

    def put(self,page,x,y):
        page.paste(self.image.resize((self.w,self.h),Image.Resampling.LANCZOS),(x-self.w//2,y))

    def width(self,ring,tone,top):
        lo,hi = ring.min(0),ring.max(0)
        y = ((13 if top else self.h-13)-self.shift[1])/self.scale
        self.line([[lo[0],y],[hi[0],y]],tone,1.3)
        for point in (ring[ring[:,0].argmin()],ring[ring[:,0].argmax()]):
            x = point[0]
            self.line([[x,y+(-4 if top else 4)/self.scale],[x,point[1]]],tone,1)


def label(page,x,y,number,title,angle,aside,metric,explanation):
    g = ImageDraw.Draw(page)
    text(g,x,y+20,f'{number:02}',RED,34,'lm','number')
    text(g,x+65,y+18,title,INK,33,'lm','title')
    text(g,x+829,y+19,f'方位 {angle[0]:+}°　俯角 {angle[1]}°',MUTE,19,'rm')
    text(g,x+655,y+106,aside,MUTE,21,'mm')
    text(g,x+655,y+422,metric,RED,23,'mm')
    g.line((x,y+541,x+835,y+541),fill=RULE,width=1)
    text(g,x,y+584,explanation,INK,22)


def bodice(page,x,y,parts):
    torso = parts['Torso']
    # The red guide follows the fitted white field at ten registered
    # stations. Its X varies: the side inset is a projection, not a plane cut.
    result = registered(torso*2.)
    curve = np.asarray(result['points_mm'])/2.
    low,high = curve[[0,-1],2]
    front = result['fitted_sag_mm']/2.
    peak = (low+high)*.5
    angle = (44,16)
    label(page,x,y,1,'衣身的纵弧与横截面',angle,'侧投影　白衬半宽线',
          f'拟合弓高  {front:.2f}  单位','横切衣面，沿半宽线取十个点。用侧投影的首尾连线作弦，量出向前的弧度。')
    panel = Study({k:parts[k] for k in ('Torso','Placket','Collar','Jabot')},angle,462,452)
    for z in (low,peak):
        ring = section(torso,2,z)
        panel.plane(ring,TEAL)
        panel.line(ring,TEAL)
    panel.line(curve,RED,3.4)
    panel.put(page,x,y+62)
    yz = curve[:,1:]*[1,-1]
    t = np.linspace(0.,1.,81)[:,None]
    chord = (1.-t)*yz[0]+t*yz[-1]
    fitted = chord - 4*t*(1.-t)*[front,0.]
    chart = Detail(yz,margin=22)
    chart.line(fitted,RED,2.5,fill=True)
    chart.line(yz[[0,-1]],MUTE,1.75)
    chart.line([fitted[40],chord[40]],TEAL,2.3)
    for a,b in (yz*chart.scale+chart.shift)*AA:
        dot(chart.g,a,b,RED,AA*4.)
    chart.put(page,x+655,y+143)
    g = ImageDraw.Draw(page)
    text(g,x+655,y+468,f'弦端 Z = {low:g}、{high:g}',MUTE,19,'mm')
    text(g,x+556,y+270,'← 前',RED,18,'mm')
    text(g,x+754,y+270,'后 →',MUTE,18,'mm')
    return peak


def sleeve(page,x,y,parts):
    t = parts['Sleeves']
    lo,hi = t[:,:,2].min(),t[:,:,2].max()
    pinch,_ = cuff_rims(parts['Cuffs'])
    broad = stripe(t,2,np.arange(np.floor(pinch[:,2].max())+1,lo+.45*(hi-lo),1))
    upper = section(t,2,round(lo+.70*(hi-lo)))
    span,small = [np.ptp(q[:,0]) for q in (broad,pinch)]
    angle = (22,21)
    label(page,x,y,2,'袖管的放量与收束',angle,'俯视　同轴叠合',
          f'横宽  {span:.1f}  →  {small:.1f}  单位','沿袖身取两个水平截面，再追踪袖口的斜接缝。俯视保留各圈中心的偏移。')
    panel = Study({k:parts[k] for k in ('Sleeves','Cuffs')},angle,462,452)
    for ring,tone in [(upper,TEAL),(broad,RED),(pinch,TEAL)]:
        panel.plane(ring,tone)
        panel.line(ring,tone)
    panel.put(page,x,y+62)
    flat = [q[:,:2]*[1,-1] for q in (broad,pinch)]
    chart = Detail(np.vstack(flat),margin=25)
    for ring,tone in zip(flat,[RED,TEAL]):
        chart.line(ring,tone,2.5,fill=True)
    chart.width(flat[0],RED,True)
    chart.width(flat[1],TEAL,False)
    chart.put(page,x+655,y+143)
    g = ImageDraw.Draw(page)
    text(g,x+584,y+468,f'Z = {broad[0,2]:.0f}',RED,19,'mm')
    text(g,x+726,y+468,f'接缝 {len(pinch)-1} 点',TEAL,19,'mm')
    return broad[0,2]


def palm(page,x,y,parts,levels):
    hand = parts['Hands']
    # v011 and earlier have eight rings, with bends at 3/9 and 5/9.
    levels=levels or (.24,.74,1.,1.64,2.,2.48,2.77,2.93)
    joints=[len(levels)-levels.index(t) for t in (1.,2.)]
    fingers,mesh = zip(*digits(hand,len(levels)))
    base = max(f[-1][:,2].max() for f in fingers[1:])
    wrist = base+.38*(hand[:,:,2].max()-base)
    angle = (69,12)
    panel = Study({'Hands':below(hand,wrist+6)},angle,462,452)
    box = []
    for z in (base+2,wrist):
        ring = section(hand,2,z)
        a,b = ring[:,:2].min(0),ring[:,:2].max(0)
        box.append(np.array([[a[0],a[1],z],[b[0],a[1],z],[b[0],b[1],z],[a[0],b[1],z]]))
        panel.plane(box[-1],TEAL)
        panel.line(closed(box[-1]),TEAL,1.8)
        panel.line(ring,TEAL,2.6)
    for edge in zip(*box):
        panel.line(edge,TEAL,1.8)
    for f in fingers:
        for k in joints:
            panel.line(closed(f[k]),RED,2.)
    panel.put(page,x,y+62)
    # The middle finger has two ring centres between the web and the pole.
    middle = fingers[2]
    anchors = np.array([middle[i].mean(0) for i in (-1,*joints,0)])
    lengths = np.linalg.norm(np.diff(anchors,axis=0),axis=1)
    label(page,x,y,3,'掌盒与指节',angle,'中指　正面投影',
          '  /  '.join(f'{n:.1f}' for n in lengths)+'  单位','掌盒包住腕、掌两圈。按指根、两处转折、指尖的三维位置量三段弦长。')
    chart = Study({'Hands':mesh[2]},(0,0),332,250)
    for i,q in enumerate(middle[1:],1):
        chart.line(closed(q),TEAL if i in joints else GUIDE,1.6)
    path = chart.project(anchors)[:,:2]
    chart.pen.line([tuple(q) for q in path],RED,AA*2)
    for a,b in path:
        dot(chart.pen,a,b,RED,AA*4.5)
    chart.put(page,x+489,y+143)
    text(ImageDraw.Draw(page),x+655,y+468,'从指根到指尖',MUTE,19,'mm')
    return base+2


def wedge(page,x,y,parts):
    foot = below(parts['Legs'],57.5)
    front,back = foot[:,:,1].min(),foot[:,:,1].max()
    met = stripe(foot,1,np.arange(front+.15*(back-front),front+.46*(back-front),.25))
    ankle = section(foot,2,51.5)
    floor = foot.reshape(-1,3)
    floor = floor[floor[:,2]<.0001]
    toe,heel = floor[floor[:,1].argmin()],floor[floor[:,1].argmax()]
    bridge = section(foot,2,34.5)
    shape = np.array([toe,met[met[:,2].argmax()],bridge[bridge[:,1].argmin()],heel])
    angle = (-56,22)
    label(page,x,y,4,'足部的楔形与支撑',angle,'侧投影　前掌与后跟',
          f'前掌横宽  {np.ptp(met[:,0]):.1f}  单位','用前掌较宽的袜面截线近似跖线。侧面连起脚背和落地点，观察足弓留白。')
    panel = Study({'Legs':foot},angle,462,452)
    for ring,tone in [(ankle,TEAL),(met,RED)]:
        panel.plane(ring,tone)
        panel.line(ring,tone)
    panel.put(page,x,y+62)
    side = Study({'Legs':foot},(-90,0),332,250)
    side.plane(shape,TEAL)
    proj = side.project(shape)[:,:2]
    side.pen.line([tuple(q) for q in closed(proj)],TEAL,AA*2)
    side.pen.line([(0,proj[0,1]),(AA*332,proj[0,1])],GUIDE,AA)
    for a,b in proj:
        dot(side.pen,a,b,RED,AA*4.5)
    side.put(page,x+489,y+143)
    text(ImageDraw.Draw(page),x+655,y+468,f'横截位置 Y = {met[0,1]:.1f}',MUTE,19,'mm')
    return met[:,2].mean()


def standing(page,parts,uv,atlas,heights):
    g = ImageDraw.Draw(page)
    text(g,44,215,'正面标尺',INK,31,'lm','title')
    top = parts['Head'][:,:,2].max()
    hem = parts['Skirt'][:,:,2].min()
    text(g,605,219,f'头模顶 Z {top:.1f}　裙缘 Z {hem:.1f}',MUTE,20,'rm')
    body = Study(parts,(0,0),486,1220,(uv,atlas))
    body.put(page,106,262)
    x,y = body.origin/AA+[106,262]
    k = body.scale/AA
    limit = 20*int(np.ceil(max(q[:,:,2].max() for q in parts.values())/20))
    g.line((90,y,90,y-limit*k),fill=RULE,width=2)
    for z in range(0,limit+1,20):
        v = y-z*k
        g.line((90,v,112 if z%100==0 else 99,v),fill=MUTE,width=2 if z%100==0 else 1)
        if z%100==0:
            text(g,80,v,str(z),MUTE,18,'rm')
    for i,(z,name) in enumerate(zip(heights,['Torso','Sleeves','Hands','Legs']),1):
        # Anchor the callout on the named visible part, not a lock behind its arm.
        target = body.front_ids[:,body.w*AA//2:]==list(parts).index(name)
        rows = np.flatnonzero(target.any(axis=1))
        row = rows[np.abs(rows-(body.origin[1]-z*body.scale)).argmin()]
        hits = np.flatnonzero(target[row])
        edge,v = x+hits[len(hits)//2]/AA,262+row/AA
        g.line((edge,v,566,v),fill=PAPER,width=4)
        g.line((edge,v,566,v),fill=RED,width=1)
        dot(g,edge,v,RED,6)
        text(g,610,v,f'{i:02}',RED,25,'rm','number')
    g.line((106,y+1,592,y+1),fill=MUTE,width=2)
    text(g,x,1512,'地面为零点　·　每小格 20 单位',MUTE,20,'mm')


def plate(source,dest):
    controls={}
    parts,uv,atlas = read(source,controls=controls)
    one = {name:q[q[:,:,0].mean(axis=1)>0] for name,q in parts.items()
           if name in ('Hands','Sleeves','Cuffs','Legs')}
    canvas = Image.new('RGB',(2496,1632),PAPER)
    tag = Path(source).stem.split('_')[-1]
    heading(canvas,'米多岚　／　结构与透视',f'{tag}　·　原设定坐标　／　X 向右　Y 向后　Z 向上')
    g = ImageDraw.Draw(canvas)
    text(g,44,148,'正交投影　·　各局部等比放大　·　1 单位 = 2 毫米',MUTE,21)
    for x,tone,name in [(1450,INK,'网格外缘'),(1705,RED,'主截线'),(1930,TEAL,'辅助截线'),(2180,MUTE,'被遮挡的线段')]:
        if tone==MUTE:
            for k in range(4):
                g.line((x+15*k,149,x+15*k+8,149),fill=tone,width=3)
        else:
            g.line((x,149,x+54,149),fill=tone,width=3)
        text(g,x+71,148,name,MUTE,21)
    for x in (640,1544):
        g.line((x,203,x,1518),fill=RULE,width=2)
    g.line((685,858,2452,858),fill=RULE,width=2)
    heights = [bodice(canvas,686,201,parts), sleeve(canvas,1595,201,one),
               palm(canvas,686,900,one,controls['rings']), wedge(canvas,1595,900,one)]
    standing(canvas,parts,uv,atlas,heights)
    g.line((44,1554,2452,1554),fill=RULE,width=2)
    text(g,44,1590,'读图　／　正前方为 0°，向 +X 移动视点为正。局部只对图中部件判遮挡。掌盒、指节连线和足楔是绘画辅助，不是骨骼。',MUTE,21)
    text(g,2452,1590,Path(source).name,MUTE,21,'rm')
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    plate(args.source,args.out)
