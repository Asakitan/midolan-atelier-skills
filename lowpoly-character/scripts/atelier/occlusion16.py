"""Test the actual v016 GLB at each closed tick, including half frames.
Uses NumPy, Pillow and Numba. The printed measurement excludes drawn outlines.
Run: python -B occlusion16.py MODEL.glb --out MODEL_occlusion.json
"""
import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[3]/'anime-character-drawing/scripts/atelier'))
from ink_eyes16 import GLINTS
from life16 import SCORE
from light15 import lens_basis
from master import M
from motion_glb import Motion

EYES = ('EyeLeft', 'EyeRight')  # neutral screen order, anatomically R and L
AXES = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
YAW = (0, -65, 65, -90, 90)
RATE = 20


@njit
def frontmost(points, tri, tags, cols, rows):
    """Each sample retains the nearest double-sided triangle, not its material colour."""
    depth = np.full((rows, cols), -np.inf)
    visible = np.zeros((rows, cols), np.uint8)
    for i, (a, b, c) in enumerate(tri):
        x,y,z = points[a]
        u,v,w = points[b]
        p,q,r = points[c]
        x0,x1 = max(0, int(np.ceil(min(x,u,p)))), min(cols-1, int(np.floor(max(x,u,p))))
        y0,y1 = max(0, int(np.ceil(min(y,v,q)))), min(rows-1, int(np.floor(max(y,v,q))))
        if x0>x1 or y0>y1:
            continue
        u,v,w,p,q,r = u-x,v-y,w-z,p-x,q-y,r-z
        d = u*q-v*p
        if abs(d)<1.e-11:
            continue
        for row in range(y0, y1+1):
            for col in range(x0, x1+1):
                s = ((col-x)*q-(row-y)*p)/d
                t = ((row-y)*u-(col-x)*v)/d
                if min(s,t,1.-s-t)>=-1.e-10:
                    h = z+s*w+t*r
                    if h>depth[row,col]:
                        depth[row,col],visible[row,col] = h,tags[i]
    return np.bincount(visible.ravel(), minlength=7)[1:].reshape(2,3)


def locate(tri, xy):
    """Barycentric hits at one exact projected mark, independently of the sample grid."""
    a,b,c = tri[:, :, :2].transpose(1,0,2)
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    keep = np.flatnonzero(abs(det)>1.e-12)
    dx,dy = (xy-a[keep]).T
    s = (dx*v[keep,1]-dy*v[keep,0])/det[keep]
    t = (dy*u[keep,0]-dx*u[keep,1])/det[keep]
    bary = np.column_stack((1.-s-t,s,t))
    ok = bary.min(1)>=-1.e-8
    return keep[ok],bary[ok]


def cup_area(t, tags):
    """Resolve thin I00 cup returns below the lateral spacing of the sampling grid.

    For every cup triangle subtract each nearer fragment. The three oriented
    occluder edges and the difference of the two affine depth planes bound it.
    """
    def area(p):
        x,y = (p-p[0]).T
        return .5*abs(x[:-1]@y[1:]-y[:-1]@x[1:])

    def difference(poly, planes):
        if ((poly@planes[:,:2].T+planes[:,2]).max(0)<=1.e-11).any():
            return [poly]
        out = []
        for plane in planes:
            d = poly@plane[:2]+plane[2]
            inside = d>=0.
            if inside.all():
                continue
            if not inside.any():
                return out+[poly]
            left,right = [],[]
            for i,positive in enumerate(inside):
                if positive!=inside[i-1]:
                    q = poly[i-1]+(poly[i]-poly[i-1])*d[i-1]/(d[i-1]-d[i])
                    left.append(q)
                    right.append(q)
                (left if positive else right).append(poly[i])
            poly = np.asarray(left)
            if area(np.asarray(right))>1.e-10:
                out.append(np.asarray(right))
            if area(poly)<1.e-10:
                break
        return out

    t[:,:,:2] -= t[tags>0,:,:2].mean((0,1))
    lo,hi = t.min(1),t.max(1)
    a,b,c = t.transpose(1,0,2)
    det = np.cross(b-a,c-a)[:,2]
    keep = ((lo[:,:2]<hi[tags>0,:2].max(0)) & (hi[:,:2]>lo[tags>0,:2].min(0))).all(1)
    ix = t[:,:,2].mean(1).argsort()[::-1]
    ix = ix[keep[ix] & (abs(det[ix])>1.e-8)]
    t,lo,hi,tag = t[ix],lo[ix],hi[ix],tags[ix]
    h = np.ones_like(t)
    h[:,:,:2] = t[:,:,:2]
    z = (np.linalg.inv(h)@t[:,:,2,None]).squeeze(-1)
    edges = np.cross(h,np.roll(h,-1,axis=1))*np.sign(det[ix,None,None])
    edges /= np.linalg.norm(edges[:,:,:2],axis=2,keepdims=True)
    total = np.zeros(2)
    for i in np.flatnonzero(np.isin(tag,[1,4])):
        hit = ((lo[:,0]<hi[i,0]) & (hi[:,0]>lo[i,0]) &
               (lo[:,1]<hi[i,1]) & (hi[:,1]>lo[i,1]) & (hi[:,2]>lo[i,2]))
        pieces = [t[i,:,:2]]
        for j in np.flatnonzero(hit):
            if j!=i:
                planes = np.vstack([z[j]-z[i],edges[j]])
                pieces = [q for p in pieces for q in difference(p,planes)]
                if not pieces:
                    break
        total[tag[i]//3] += sum(map(area,pieces))
    return total


def bind(m):
    """Recover the two white orbital cups across glTF UV splits, plus each iris cap."""
    faces,tags,marks = [],[],{}
    mat = m.doc['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index']
    image = m.doc['images'][m.doc['textures'][mat]['source']]
    atlas = Image.open(BytesIO(m.glb.view(image['bufferView']))).convert('RGB')
    start = 0
    for name,(node,_,p,*_) in m.parts.items():
        f = m.triangles[name]
        label = np.zeros(len(f),np.uint8)
        if name=='Head':
            xyz,weld = np.unique(p,axis=0,return_inverse=True)
            ff = weld.ravel()[f]
            cup = np.bincount(ff.ravel(),minlength=len(xyz))==72
            for _ in range(19):
                cup[ff[cup[ff].any(1)]] = True
            white = cup[ff].all(1)
            label[white] = np.where(p[f[white],0].mean(1)<0,1,4)
            if [np.sum(label==i) for i in (1,4)] != [2664,2664]:
                raise ValueError('Socket topology differs from the two 72-column cups')
        if name in EYES:
            i = EYES.index(name)
            ob = m.doc['nodes'][node]
            arm = ob['extras']['iris_distance']
            radius = ob['extras']['iris_radius']
            iris = p[f,2].mean(1)>arm
            label[:] = 2+3*i+iris.astype(np.uint8)
            x,y,z = p.T
            uv = np.column_stack((x+(2*i-1)*M.reflection*M.rest_ratio*(z-arm),-y))/radius
            at = m.doc['meshes'][ob['mesh']]['primitives'][0]['attributes']
            tex = m.glb.array(at['TEXCOORD_0'])
            marks[name] = {}
            for key,xy in [('cross',(0.,0.)),('glint',GLINTS[0][:2])]:
                hits,b = locate(uv[f[iris]],xy)
                ids = f[iris][hits[0]]
                pixel = (b[0]@tex[ids]*atlas.size).astype(int)
                marks[name][key] = (ids,b[0],atlas.getpixel(tuple(pixel)))
        faces.append(f+start)
        tags.append(label)
        start += len(p)
    return np.vstack(faces),np.concatenate(tags),marks


def plate_cameras(m):
    """Recover the print windows on the delivered GLB, including pressure bounds."""
    import cel16
    import cutout16
    margin = {}
    for name,(node,*_) in m.parts.items():
        info = m.doc['nodes'][node]
        width = info.get('extras',{}).get('ink_width_grid')
        if width:
            faces = m.doc['meshes'][info['mesh']]['primitives']
            w = np.vstack([m.glb.array(pr['attributes']['_INK']) for pr in faces])
            margin[name] = w*width
    result = {}
    for key in cel16.CELS:
        _,points = m.sample(key,0.)
        basis = np.asarray(lens_basis((*cel16.VIEWS[key],0.)))[:2]
        lo,hi = [],[]
        for name,verts in points.items():
            xy = verts@basis.T
            weight = margin.get(name,0.)
            lo.append((xy-weight).min(0))
            hi.append((xy+weight).max(0))
        box = np.r_[np.min(lo,axis=0),np.max(hi,axis=0)]
        pose,(origin,w,h),ny = cutout16.shot(key,box)
        result[key] = pose,origin,w,h,ny//3
    return result

def read(path):
    m = Motion(path)
    cameras = plate_cameras(m)
    tri,tags,marks = bind(m)
    roi = np.unique(tri[tags>0])
    bones = {n['name']:i for i,n,*_ in m.tree if 'mesh' not in n}
    head = bones['Head']
    rest = m.sample('Idle',0.,parts=())[0][head,:3,:3]
    results = {}

    def view(matrix, cel=None, detail=False):
        points = np.vstack([positions[k] for k in m.parts])@matrix.T
        lo = np.floor(points[roi,:2].min(0)*RATE)
        extent = np.ceil(points[roi,:2].max(0)*RATE).astype(int)-lo.astype(int)
        grid = points.copy()
        grid[:,:2] = points[:,:2]*RATE-lo-.5
        count = frontmost(grid,tri,tags,*extent)
        if not detail:
            return count
        for name in EYES:
            i = EYES.index(name)
            ob = world[m.parts[name][0]]
            axis = matrix@AXES@ob[:3,2]
            center = matrix@AXES@ob[:3,3]*500.
            row = dict(samples=count[i].tolist(), axis=axis.round(5).tolist())
            for key,(ids,b,rgb) in marks[name].items():
                p = matrix@(b@positions[name][ids])
                hit,weight = locate(points[tri],p[:2])
                dz = (points[tri[hit],2]*weight).sum(1).max()-p[2]
                spot = dict(visible=bool(dz<1.e-5),occlusion_mm=round(max(0.,2.*dz),5),
                            atlas_rgb=rgb,offset_grid=(p[:2]-center[:2]).round(4).tolist())
                if cel:
                    _,origin,w,h,ny = cameras[cel]
                    spot['xy_px'] = ((p-matrix@origin)[:2]*ny/h+
                                     np.array([round(ny*w/h),ny])/2).round(3).tolist()
                row[key] = spot
            results.setdefault(cel or str(angle),{})[name] = row
        return count

    world,positions = m.sample('Idle',0.)
    for angle in YAW:
        view(np.asarray(lens_basis((angle,0.,0.))),detail=True)
    for cel in cameras:
        world,positions = m.sample(cel,0.)
        matrix = np.asarray(lens_basis(cameras[cel][0]))
        view(matrix,cel,True)
        if cel=='I00':
            xyz = np.vstack([positions[k] for k in m.parts])@matrix.T
            area = cup_area(xyz[tri],tags)
            for name,val in zip(EYES,area):
                results[cel][name]['visible_cup_px2'] = round(float(val*(cameras[cel][4]/cameras[cel][3])**2),7)

    closures = {}
    for clip in (*SCORE,'I00'):
        ticks = np.arange(round(m.clips[clip]*60)+1)*.5
        eyes = []
        for side in ('R','L'):
            j = bones['LidUpper.'+side]
            track = m.tracks[clip][j,'translation']
            eye = m.doc['nodes'][m.parts[EYES[len(eyes)]][0]]
            full = eye['extras']['eye_radius_m']*110./M.eye_radius
            eyes.append([(m.local[j,1,3]-track.sample(f/30.)[1])/full>.99995 for f in ticks])
        shut = np.asarray(eyes).T
        expected = np.ones_like(shut) if clip=='I00' else np.zeros_like(shut)
        for _,a,b,_ in SCORE.get(clip,(0,(),()))[2]:
            expected[(ticks>=a)&(ticks<=b)] = True
        if clip=='Peace':
            expected[(ticks>=65.)&(ticks<=66.),1] = True
        peaks = np.zeros((2,3),int)
        issues = []
        for index in np.flatnonzero((shut|expected).any(1)):
            f = ticks[index]
            world,positions = m.sample(clip,f/30.)
            rot = AXES@world[head,:3,:3]@rest.T@AXES.T
            views = {str(a):np.array(lens_basis((a,0.,0.)))@rot.T for a in YAW}
            views['fixed'] = np.array(lens_basis(cameras['I00'][0] if clip=='I00' else (0.,0.,0.)))
            for key,matrix in views.items():
                leak = view(matrix)*(shut[index]|expected[index])[:,None]
                peaks = np.maximum(peaks,leak)
                if leak.any():
                    issues.append([f,key,leak.tolist()])
        closures[clip] = dict(ticks=[ticks[x].tolist() for x in eyes],
                              timing_mismatch=ticks[(shut!=expected).any(1)].tolist(),
                              peak_samples=peaks.tolist(),leaks=issues)
    return dict(file=path.name,units='20 samples/grid/axis, each sample = 0.01 mm². '
                'Sample columns: white cup, white globe, iris. Includes all 21 meshes. '
                'Eyes ordered EyeLeft, EyeRight in frontal screen order. Cross and main glint '
                'are barycentric marks on the textured triangles with exact depth probes. '
                'Tick = clip-local 30 Hz; checked each full closure at 60 Hz for head-relative '
                '0, ±65, ±90 degrees and the fixed camera. No display-outline or filtering model.',
                views=results,closures=closures)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    res = read(args.glb)
    args.out.write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    faults = {k:r for k,r in res['closures'].items() if r['timing_mismatch'] or r['leaks']}
    ticks = sum(len(t) for r in res['closures'].values() for t in r['ticks'])
    print('Full closure samples:',ticks,'clips with mismatches or exposed surfaces:',list(faults))
    if faults:
        sys.exit(1)
