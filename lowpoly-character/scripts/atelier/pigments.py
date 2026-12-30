"""Analytic colours in neutral coordinates, then one shared game-ready UV atlas."""
from pathlib import Path

import bpy
import numpy as np

import atlas
import complexion
import extremities
import familiar
import filament
import lens
import look
import lowpoly
import orbits
import paint
import silk
import stature
from stocking import ANKLE_CUT
import tailor

TEXELS = {'Head':2.75,'Ears':1.4,'Horns':1.5,'Lashes':5.4,'EyeLeft':4.5,'EyeRight':4.5,'HairSilk':1.35,
          'Bangs':1.68,'HairFront':1.36,'HairShell':.64,'HairBack':.9,
          'Jabot':2.5,'Collar':1.5,'Placket':1.55,'Cuffs':1.4,'Hands':1.65,'Legs':1.08}
FOOT_TEXELS = 4.15
BELT_TEXELS = 2.05
BRUSHES = familiar.PAINT | filament.PAINT | tailor.PAINT | extremities.PAINT | complexion.PAINT
BRUSHES['HairSilk']=silk.thread_ink
ROUGH = paint.ROUGH | dict(Neck=.70, EyeLeft=.26, EyeRight=.26, Lashes=.56, HairSilk=.51,
                           Torso=.83, Collar=.74, Jabot=.63, Placket=.68, Sleeves=.79,
                           Cuffs=.69, Skirt=.87)


def unwrap(objects,size):
    # Density is a per-island decision. Split at the ankle and belt edges;
    # never give two different scales to loops in the same UV island.
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=objects[0]
    for obj in objects:
        obj.select_set(True)
        layer=obj.data.uv_layers.new(name='UVMap')
        obj.data.uv_layers.active=layer
        layer.active_render=True
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='ANGLE_BASED',margin=.001)
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode='OBJECT')
    for obj in objects:
        mesh=obj.data
        layer=mesh.uv_layers['UVMap'].data
        density=TEXELS.get(obj.name,1.)
        if density==1. and obj.name!='Skirt':
            continue
        coords=np.empty(2*len(layer),dtype='f')
        layer.foreach_get('uv',coords)
        coords*=density
        if obj.name=='Legs':
            # The sole has fine tension lines. Enlarging the entire shin
            # for those strokes would take texels away from both eyes.
            foot=[i for poly in mesh.polygons if poly.center.z<ANKLE_CUT*lowpoly.SCALE
                  for i in poly.loop_indices]
            coords.reshape(-1,2)[foot]*=FOOT_TEXELS/density
        elif obj.name=='Skirt':
            # The two inset stud rows and V stitch belong to their own
            # seamed waistband. Do not upscale the entire bell of the skirt.
            belt=[i for poly in mesh.polygons if mesh.materials[poly.material_index].name=='fold'
                  for i in poly.loop_indices]
            coords.reshape(-1,2)[belt]*=BELT_TEXELS/density
        layer.foreach_set('uv',coords)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=8./size)
    bpy.ops.object.mode_set(mode='OBJECT')
    for obj in objects:
        me=obj.data
        me.calc_loop_triangles()
        uv=np.array([q.uv[:] for q in me.uv_layers['UVMap'].data])
        tri=uv[[f.loops[:] for f in me.loop_triangles]]
        a,b,c=tri.transpose(1,0,2)
        x,y=(b-a).T
        u,v=(c-a).T
        area=x*v-y*u
        if not np.isfinite(uv).all() or area.min()<=0:
            raise ValueError(f'{obj.name}: invalid or inverted UVs')
        if obj.name in ('Head','EyeLeft','Lashes','Legs'):
            print(f'UV {obj.name}: area {area.sum()*size*size/2:.0f} texels',flush=True)
        if obj.name=='Legs':
            feet=np.array([t.center.z<ANKLE_CUT*lowpoly.SCALE for t in me.loop_triangles])
            print(f'UV below ankle: {area[feet].sum()*size*size/2:.0f} texels',flush=True)


def pad(rgba,inside,steps):
    """Only copy the frontier; don't duplicate a complete 8K canvas per direction."""
    h,w=inside.shape
    for _ in range(steps):
        grown=inside.copy()
        for target,source in ((np.s_[1:,:],np.s_[:-1,:]),(np.s_[:-1,:],np.s_[1:,:]),
                              (np.s_[:,1:],np.s_[:,:-1]),(np.s_[:,:-1],np.s_[:,1:])):
            clear=inside[source] & ~grown[target]
            r,c=np.nonzero(clear)
            rgba[target][r,c]=rgba[source][r,c]
            grown[target][r,c]=True
        inside=grown
    return rgba


def palette(objects, folder, size, factor):
    names = {ob.name for ob in objects}
    missing = (names-BRUSHES.keys()) | (names-ROUGH.keys())
    if missing:
        raise KeyError(f'Material setup incomplete for {sorted(missing)}')
    folder.mkdir(parents=True,exist_ok=True)
    unwrap(objects,size)
    resolution=size*factor
    pos,par,key,keys=atlas.raster(objects,resolution)
    canvas=np.zeros((resolution,resolution,4),np.float32)
    for i,(name,base) in enumerate(keys):
        # Use bounded chunks even if one long rear ribbon spans half the atlas.
        ix=np.flatnonzero(key.ravel()==i)
        for start in range(0,len(ix),1<<18):
            block=ix[start:start+(1<<18)]
            xyz=pos.reshape(-1,3)[block]
            uv=par.reshape(-1,2)[block]
            rgb=np.zeros((len(block),3),np.float32)
            BRUSHES[name](rgb,base,*xyz.T,*uv.T)
            if not np.isfinite(rgb).all():
                raise ValueError(f'{name} / {base}: non-finite paint samples')
            canvas.reshape(-1,4)[block,:3]=np.clip(rgb,0,1)
            canvas.reshape(-1,4)[block,3]=ROUGH[name]
    del pos,par
    inside=key>=0
    del key
    if factor==2:
        # Resolve each pixel against just its covered samples *before* dilation.
        # The result does not average atlas background into a bright hair edge.
        coverage=atlas.half(inside.astype('f'))
        canvas=atlas.half(canvas)
        inside=coverage>0
        np.divide(canvas,coverage[...,None],out=canvas,where=inside[...,None])
    pad(canvas,inside,7)
    color=np.ascontiguousarray(canvas[...,:3])
    rough=np.ascontiguousarray(canvas[...,3])
    del canvas
    neutral=np.empty_like(color)
    neutral[:]=[128/255,128/255,1.]
    maps={}
    for name,image in [('BaseColor',color),('Normal',neutral),('Roughness',rough),
                       ('Metallic',np.zeros_like(rough))]:
        label='Midolan_'+name
        maps[name]=atlas.save(label,image,folder/(label+'.png'),data=name!='BaseColor')
    return maps


def style(objects,maps):
    head=bpy.data.objects['Head']
    white={v for poly in head.data.polygons if head.data.materials[poly.material_index].name=='white'
           for v in poly.vertices}
    look.dress(objects,maps)
    # The colour sheet carries most of the illumination. Retain a subtle
    # animated value change at the edge without hiding the iris or cheek marks.
    for name,low,high in [('Midolan_Toon',(.86,.82,.87,1.),(1.,1.,1.,1.)),
                          ('Midolan_Face',(.99,.964,.973,1.),(1.,1.,1.,1.))]:
        material=bpy.data.materials[name]
        ramp=next(n.color_ramp for n in material.node_tree.nodes if n.type=='VALTORGB')
        ramp.interpolation='EASE'
        ramp.elements[0].color=low
        ramp.elements[1].color=high
        ramp.elements[0].position=.106
        ramp.elements[1].position=.285
    if 'Legs' in {obj.name for obj in objects}:
        # Don't let a second, sharp lighting ramp cross the rounded tips.
        # The colour already holds the arc, compression and contact shadow.
        hose=bpy.data.materials['Midolan_Toon'].copy()
        hose.name='Atelier_Hosiery'
        ramp=next(n.color_ramp for n in hose.node_tree.nodes if n.type=='VALTORGB')
        ramp.elements[0].color=(.94,.909,.932,1.)
        ramp.elements[0].position=.015
        ramp.elements[1].position=.63
        bpy.data.objects['Legs'].data.materials[0]=hose
    # Brow and eyelid ink belongs to real surface coordinates. A hull on the
    # thin caps or buttons produces false outer strokes at oblique angles.
    exclude={'Lashes','Placket','EyeLeft','EyeRight','HairSilk'}
    ink=[ob for ob in objects if ob.name not in exclude]
    look.outline(ink,width=.35)
    shader=next(n for n in bpy.data.materials['Midolan_Ink'].node_tree.nodes if n.type=='EMISSION')
    shader.inputs['Color'].default_value=(.016,.012,.021,1.)
    inks={}
    for key,color in [('Skin',(.094,.036,.054,1.)),('Hair',(.036,.025,.048,1.)),
                      ('Cloth',(.089,.052,.083,1.))]:
        mat=bpy.data.materials['Midolan_Ink'].copy()
        mat.name='Atelier_'+key
        glow=next(n for n in mat.node_tree.nodes if n.type=='EMISSION')
        glow.inputs['Color'].default_value=color
        inks[key]=mat
    for ob in ink:
        if ob.name in ('Head','Neck','Ears'):
            ob.data.materials[1]=inks['Skin']
        if ob.name.startswith('Hair') or ob.name=='Bangs':
            ob.data.materials[1]=inks['Hair']
        if ob.name in ('Hands','Legs','Cuffs','Jabot'):
            ob.data.materials[1]=inks['Cloth']
        width={'Head':.53,'Neck':.45,'HairShell':.53,'Bangs':.292,'HairFront':.38,'HairBack':.44,
               'Hands':.27,'Cuffs':.35,'Legs':.25,'Jabot':.34,'Horns':.52,'Ears':.39}.get(ob.name,.49)
        shell=ob.modifiers['Outline']
        shell.thickness=width*lowpoly.SCALE
        if ob.name=='Head':
            # A contour inside the whites leaves a false lash across the eye.
            # The real lid already carries its own line; keep just the silhouette.
            group=ob.vertex_groups.new(name='Contour')
            surface=set(range(len(ob.data.vertices)))
            from master import M,ease
            points=M.local(np.array([v.co[:] for v in ob.data.vertices])/lowpoly.SCALE)
            x,y,z=points.T
            fade=ease(y,30.,65.)*ease(y,171.,139.)*ease(np.abs(x),2.,10.)*ease(z,87.,128.)
            weights=np.rint(16*(1.-fade)).astype(int)
            for w in np.unique(weights):
                use=set(np.flatnonzero(weights==w).tolist()).intersection(surface-white)
                if use:
                    group.add(sorted(use),w/16.,'REPLACE')
            shell.vertex_group=group.name
            shell.thickness_vertex_group=0.
    for ob in objects:
        if ob.name in (*orbits.EYES,'Lashes','Neck'):
            ob.data.materials[0]=bpy.data.materials['Midolan_Face']


def finish(objects, folder, size, stage, plan):
    print('Applying neutral-stroke atlas',flush=True)
    final=stage=='paint'
    maps=palette(objects,folder/'textures',size,2 if final else 1)
    orbits.pivots(objects)
    style(objects,maps)
    stature.place(objects,plan)
    bpy.context.preferences.filepaths.save_version=0
    lens.settings(final=final)
    lens.camera((0,0,0),full=final)
    dest=folder/'atelier.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
    lens.shot(folder,'front',pixels=1300)
    lens.shot(folder,'study',(-22,-9,0),gaze='rest',pixels=1300)
    lens.shot(folder,'quarter',(43,9,-5),pixels=1200,width=322.,offset=-14.)
    lens.shot(folder,'side',(-90,0,0),pixels=1200,width=291.,offset=46.)
    if final:
        for name,deg in (('front',0),('oblique',-34),('side',-90),('reverse',-143),('back',-180),('right',90)):
            lens.shot(folder,'full-'+name,(deg,0,0),full=True,pixels=1800)
