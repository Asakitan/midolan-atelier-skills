"""Pick a painted ribbon or its outline by pixel in a native atelier print.

Blender only. No rendering, scene save or use of a fitted screenshot.
Pixel centres are taken on the unscaled plate, before page composition.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sculpt  # projection and shared drawing paths
from contour16 import _weights
from editorial16 import SHOTS as COVERS
from eyeleaf16 import SHOTS as DETAILS
from hair_dye15 import chart
from light15 import lens_basis
from lowpoly import SCALE


SHOTS = {**COVERS,**DETAILS}


def _intersections(ob, graph, camera, picks):
    """Clip centre rays against deformed triangles, keeping the body and hull separate."""
    centre,basis,scale,origin = camera
    obj = ob.evaluated_get(graph)
    mesh = obj.data
    matrix = np.asarray(obj.matrix_world)
    co = np.empty(len(mesh.vertices)*3,np.float32)
    mesh.vertices.foreach_get('co',co)
    world = (co.reshape(-1,3)@matrix[:3,:3].T+matrix[:3,3])/SCALE
    pos = (world-centre)@basis.T*scale+origin
    mesh.calc_loop_triangles()
    tri = mesh.loop_triangles
    ids = np.array([face.vertices[:] for face in tri])
    hull = ob.modifiers.get('Outline') is not None
    layer = np.array([hull and face.material_index==1 for face in tri])
    a,b,c = pos[ids].transpose(1,0,2)
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    # Down points towards increasing row numbers. The flipped extrusion
    # is single sided; the base is not. Do not read a neighbouring lip.
    live = np.flatnonzero((np.abs(det)>1.e-9)&(~layer|(det<0.)))
    uv = mesh.uv_layers.active
    ribbon = chart(ob.name) if ob.name in ('Bangs','HairFront','HairBack') else None
    weight = _weights(ob) if ob.vertex_groups.get('Contour') else None
    for point,hits in picks.items():
        x,y = (np.asarray(point)+.5-a[live,:2]).T
        s = (x*v[live,1]-y*v[live,0])/det[live]
        t = (y*u[live,0]-x*u[live,1])/det[live]
        for j in np.flatnonzero((s>=0.)&(t>=0.)&(s+t<=1.)):
            i = live[j]
            bary = np.array([1.-s[j]-t[j],s[j],t[j]])
            # This edition uses a single unrimmed Solidify contour with
            # source indices repeated in order on the second surface.
            ix = ids[i]%len(ob.data.vertices)
            row = dict(mesh=ob.name,layer='outline' if layer[i] else 'body',
                       vertices=ix.tolist(),triangle=int(i),
                       depth=float(bary@pos[ids[i],2]))
            if uv:
                row['uv'] = (bary@np.array([uv.data[n].uv[:] for n in tri[i].loops])).round(6).tolist()
            if ribbon is not None:
                across,run,relief,key = bary@ribbon[ix]
                row.update(lock=round(key),u=round(across,5),v=round(run,5),h=round(relief,5))
            if weight is not None:
                row['pressure'] = round(float(bary@weight[ix]),5)
            hits.append(row)


def locate(scene, shot, pixels):
    f,yaw,pitch,centre,w,h,height = SHOTS[shot]
    width = round(height*w/h)
    if any(x<0 or x>=width or y<0 or y>=height for x,y in pixels):
        raise ValueError(f'Expected unscaled {shot} pixels in {width} by {height}')
    camera = (centre,np.asarray(lens_basis((yaw,pitch,0.))),
              [height/h,height/h,1.],[width/2,height/2,0.])
    picks = {tuple(pixel):[] for pixel in pixels}
    base,sub = scene.frame_current,scene.frame_subframe
    objects = [ob for ob in scene.objects if ob.type=='MESH' and not ob.hide_render]
    rims = [m for ob in objects for m in ob.modifiers
            if m.name=='Outline' and m.show_render and not m.show_viewport]
    try:
        for rim in rims:
            rim.show_viewport=True
        scene.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        for ob in objects:
            _intersections(ob,graph,camera,picks)
    finally:
        for rim in rims:
            rim.show_viewport=False
        scene.frame_set(base,subframe=sub)
    records = []
    for xy,hits in picks.items():
        hits.sort(key=lambda r:-r['depth'])
        body = next((r for r in hits if r['layer']=='body'),None)
        records.append(dict(pixel=xy,front=hits[0] if hits else None,body=body))
    return dict(shot=shot,frame=f,size=[width,height],picks=records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot',choices=SHOTS)
    parser.add_argument('--at',type=int,nargs=2,action='append',required=True)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    data=locate(bpy.context.scene,opts.shot,opts.at)
    opts.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
