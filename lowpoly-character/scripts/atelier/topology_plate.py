"""Draw the visible edges of the original +X glove and stocking control cages.

python -B topology_plate.py control_cages.json --out topology.png

The temporary depth triangles map back to their source faces. Ink is evaluated
against those faces' perimeter segments only, never a quad's render diagonal.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageColor, ImageDraw

from form_plate import AA, RULE, Study, depth_image, fit, lighting, text, view
from plates import INK, MUTE, PAPER, RED, heading

WIRE, FAN, SEAM = '#485a70', '#ae5d27', '#b32157'
CEILING = 71.  # A complete existing loop. Only the views are cropped.


class Cage:
    def __init__(self,source,foot=False):
        self.xyz = np.asarray(source['vertices'],float)
        seams = {tuple(sorted(pair)) for pair in source['seams']}
        self.faces = source['faces']
        self.seams = np.asarray(sorted(seams),int)
        self.tris = np.array([q for q in self.faces if len(q)==3],int)
        self.foot = foot
        fans = {tuple(sorted((a,b))) for q in self.tris for a,b in zip(q,np.roll(q,1))}
        # Tags in increasing precedence: ordinary, native triangle, UV cut.
        polygons, tags, triangles, owner = [], [], [], []
        for face in self.faces:
            if foot and self.xyz[face,2].max()>CEILING+.001:
                continue
            i = len(polygons)
            edges = [tuple(sorted((a,b))) for a,b in zip(face,face[1:]+face[:1])]
            flags = [3 if k in seams else 2 if k in fans else 1 for k in edges]
            if len(face)==3:
                polygons.append([*face,face[0]])
                tags.append([*flags,0])
            else:
                a,b,c,d = face
                polygons.append(face)
                tags.append(flags)
                triangles.append((a,c,d))
                owner.append(i)
            triangles.append(face[:3])
            owner.append(i)
        self.polygons = np.array(polygons)
        self.tags = np.array(tags)
        self.triangles = np.array(triangles)
        self.owner = np.array(owner)


def components(faces):
    """Connected paths or patches, independent of the order of the indices."""
    incident = defaultdict(set)
    for i,q in enumerate(faces):
        for v in q:
            incident[v].add(i)
    pending = set(range(len(faces)))
    while pending:
        found = {pending.pop()}
        todo = list(found)
        while todo:
            for v in faces[todo.pop()]:
                new = incident[v] & pending
                todo.extend(new)
                pending.difference_update(new)
                found.update(new)
        yield faces[sorted(found)]


def boundaries(strip):
    """Measure the two closed section rings bordering a refinement strip."""
    edges = Counter(tuple(sorted((a,b))) for q in strip for a,b in zip(q,np.roll(q,1)))
    rim = np.array([e for e,count in edges.items() if count==1])
    return ' → '.join(str(n) for n in sorted(map(len,components(rim))))+' 边／圈'


def tip_view(mesh):
    """Look down the fan normal, with a slight bias towards the distal axis."""
    faces = min(components(mesh.tris), key=lambda patch:mesh.xyz[patch,2].mean())
    q = mesh.xyz[faces]
    normal = np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]).sum(0)
    if normal[2]>0:
        normal *= -1
    azimuth = np.degrees(np.arctan2(normal[0],-normal[1]))
    elevation = np.degrees(np.arctan2(normal[2],np.linalg.norm(normal[:2])))
    angle = (azimuth,.7*elevation-27.)
    span = np.ptp((q@view(*angle).T)[:,:,:2],axis=(0,1)).max()
    return angle,q.mean(axis=(0,1)),2.46*span,f'{len(faces)} 个三角面'


@njit
def paint_edges(image,xy,visible,faces,tags,tones,radii):
    """Only the foremost face at this subpixel is allowed to leave a mark."""
    for y in range(visible.shape[0]):
        for x in range(visible.shape[1]):
            i = visible[y,x]
            if i<0:
                continue
            chosen,alpha = 0,0.
            for k in range(4):
                tag = tags[i,k]
                if not tag or tag<chosen:
                    continue
                a,b = faces[i,k], faces[i,(k+1)%4]
                u,v = x-xy[a,0], y-xy[a,1]
                dx,dy = xy[b,0]-xy[a,0], xy[b,1]-xy[a,1]
                t = min(1.,max(0.,(u*dx+v*dy)/max(1.e-12,dx*dx+dy*dy)))
                d = ((u-t*dx)**2+(v-t*dy)**2)**.5
                coverage = min(1.,radii[tag]+.5-d)
                if coverage>0 and (tag>chosen or coverage>alpha):
                    chosen,alpha = tag,coverage
            if chosen:
                for channel in range(3):
                    image[y,x,channel] += (tones[chosen,channel]-image[y,x,channel])*alpha


class WireView(Study):
    def __init__(self,mesh,angle,w,h,focus=None,span=None):
        self.w,self.h = w,h
        self.rot = view(*angle)
        if focus is None:
            self.scale,self.origin = fit(mesh.xyz[np.unique(mesh.polygons)]@self.rot.T,w,h,17)
        else:
            self.scale = w/span
            self.origin = np.array([w,h])*.5-(focus@self.rot.T)[:2]*self.scale
        self.scale *= AA
        self.origin *= AA
        q = self.project(mesh.xyz)
        tri = q[mesh.triangles]
        self.depth,index,weights = depth_image(tri,w*AA,h*AA)
        hit = index>=0
        visible = np.where(hit,mesh.owner[index],-1)
        # The ankle window is a flat page annotation, not added topology.
        hull = None
        if mesh.foot and angle[1]>0:
            rim = q[np.isclose(mesh.xyz[:,2],CEILING),:2]
            hull = np.rint(256*cv2.convexHull(rim.astype('float32'))).astype('int32')
            cap = cv2.fillConvexPoly(np.zeros_like(index,np.uint8),hull,1,shift=8).astype(bool)
            hit[cap] = False
            visible[cap] = -1
        rgb = np.full((*hit.shape,3),ImageColor.getrgb(PAPER),np.uint8)
        light = lighting(tri,index[hit],weights[hit])[:,0]
        native = mesh.tags[visible[hit],3]==0
        base = np.where(native[:,None],[231,167,124],[184,189,211])
        rgb[hit] = base+light[:,None]*([255,253,244]-base)
        outline = cv2.morphologyEx(hit.astype('uint8'),cv2.MORPH_GRADIENT,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        rgb[outline>0] = ImageColor.getrgb(INK)
        colours = np.array([ImageColor.getrgb(c) for c in (INK,WIRE,FAN,SEAM)],float)
        radii = AA*np.array([0.,.52,.72,1.56])*(1.23 if focus is not None else 1.)
        paint_edges(rgb,q,visible,mesh.polygons,mesh.tags,colours,radii)
        if hull is not None:
            rgb[cap] = [228,224,234]
            cv2.polylines(rgb,[hull],True,ImageColor.getrgb(INK),3,cv2.LINE_AA,shift=8)
        self.image = Image.fromarray(rgb)


def labels(g,x,y,cage,title):
    n = len(cage.tris)
    text(g,x,y,title,INK,30,'lm','title')
    text(g,x+148,y+2,f'四边面 {len(cage.faces)-n}　 三角面 {n}　 缝边 {len(cage.seams)}',MUTE,21)


def plate(source,out):
    doc = json.loads(Path(source).read_text(encoding='utf-8-sig'))
    glove,foot = Cage(doc['Hands']),Cage(doc['Legs'],True)
    page = Image.new('RGB',(2640,1664),PAPER)
    g = ImageDraw.Draw(page)
    heading(page,'米多岚　／　手足控制笼','正 X 单侧　·　原始布线　·　只显示可见面')
    labels(g,44,166,glove,'白手套')
    labels(g,1100,166,foot,'白袜')
    for x,tone,label in [(1840,WIRE,'四边网格'),(2080,FAN,'原生三角面'),(2350,SEAM,'UV 缝边')]:
        g.line((x,168,x+50,168),fill=tone,width=4)
        text(g,x+64,166,label,INK,21)
    panels = [
        (44,480,glove,(87,6),'手背','外侧'),
        (566,480,glove,(-81,6),'掌心','内侧'),
        (1100,956,foot,(-88,7),'足侧','内侧'),
        (2090,506,foot,(6,66),'足背','俯视'),
    ]
    for i,(x,w,mesh,angle,name,view_name) in enumerate(panels,1):
        text(g,x,240,f'{i:02}',RED,28,'lm','number')
        text(g,x+53,239,name,INK,25)
        text(g,x+w,240,view_name,MUTE,20,'rm')
        WireView(mesh,angle,w,912).put(page,x,268)
    # Keep the whole object in the depth pass even for a tight detail crop.
    angle,centre,size,count = tip_view(glove)
    mid = glove.xyz[glove.seams].mean(axis=1)
    web = np.median(mid[mid[:,2] < glove.xyz[:,2].min()+.5*np.ptp(glove.xyz[:,2])],axis=0)
    bands = sorted(components(foot.tris),key=len,reverse=True)[:2]
    near,far = sorted(bands,key=lambda patch:foot.xyz[patch,1].mean(),reverse=True)
    def crest(indices):
        centres = foot.xyz[indices].mean(axis=1)
        return centres[centres[:,2].argmax()]
    details = [
        (44,480,glove,(-92,0),web,25.,'指根  ·  环线交接','掌面接向四指'),
        (566,480,glove,angle,centre,size,'指尖  ·  三角收拢',count),
        (1100,726,foot,(-10,48),crest(near),32.,'足背  ·  第一处加密',boundaries(near)),
        (1870,726,foot,(8,59),crest(far),24.,'前掌  ·  第二处加密',boundaries(far)),
    ]
    for x,w,mesh,angle,focus,span,caption,amount in details:
        WireView(mesh,angle,w,282,focus,span).put(page,x,1210)
        g.rectangle((x,1210,x+w,1492),outline=RULE,width=1)
        text(g,x,1532,caption,INK,22)
        text(g,x+w,1532,amount,MUTE,20,'rm')
    g.line((44,203,2596,203),fill=RULE,width=2)
    g.line((1073,133,1073,1560),fill=RULE,width=2)
    g.line((44,1588,2596,1588),fill=RULE,width=2)
    text(g,44,1625,'正交投影　／　深度计算的临时对角线不计入原网格。缝边用于拆分贴图，几何仍然相连。',MUTE,20)
    text(g,2596,1625,'按整侧统计　·　袜面显示至 Z = 71，截口为示意平面',MUTE,20,'rm')
    dest = Path(out)
    dest.parent.mkdir(exist_ok=True,parents=True)
    page.save(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    plate(args.source,args.out)
