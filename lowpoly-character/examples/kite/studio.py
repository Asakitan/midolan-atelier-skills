"""Editable two-eye character study. Run only on a fresh background Blender session.

blender --factory-startup -b --python-exit-code 1 -P studio.py -- PLAN.json --out DIR
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'anime-character-drawing/examples'),str(PAIR/'lowpoly-character/scripts'),
              str(PAIR/'anime-character-drawing/scripts')]
from charfit.camera import rotation
from charfit.eyes import aim, iris_frame, painted_basis
from charfit.marks import unpack
from charbuild.orbit import globe, cornea
from charbuild.lidfit import morph_tracks
from cage import head
from kite_paint import skin_art, eye_art, lash_art, fold_art
from kite_lines import constraints
from windows import windows, targets, closure
from wardrobe import shapes, comb_art, comb_uv


# Right-handed, determinant +1. Bone rotations use conjugation, never this scale.
AXIS=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])


def image(folder,name,w,h,paint):
    rgba=np.ones((h,w,4),np.float32)
    for y in range(0,h,128):
        uv=np.meshgrid((np.arange(w)+.5)/w,(np.arange(y,min(h,y+128))+.5)/h)
        rgba[y:y+128,:,:3]=paint(uv)
    im=bpy.data.images.new(name,w,h,alpha=False)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw=str(folder/(name+'.png'))
    im.file_format='PNG'
    im.save()
    im.pack()
    return im


from charbuild.ink import flat_material as material, silhouette, contact_field


def pen(label, verts, paint):
    """Widths in Kite units. No outline on the globe or on the moving eyelid."""
    x,y,z=verts.T
    if label.startswith(('Globe.','Cornea.')):
        return None
    if label=='Face':
        # The front aperture has its own tapered pigment on the moving skin.
        p=np.maximum(np.clip((abs(x)-61)/11,0.,1.),np.clip((-y-32.)/19.,0.,1.))
        p=np.maximum(p,np.clip((10.-z)/9.,0.,1.))
        # Stop before the nasal return to the canthus. A hull across that
        # steep inturned wall produces a dotted vertical scratch at 45 deg.
        p=np.maximum(p,np.clip((5.8-abs(x))/3.,0.,1.)*np.clip((z-59.)/8.,0.,1.))
        return .70,p,'ink_skin'
    if label.startswith('Glove.'):
        # The glove starts inside a closed sleeve. Do not draw a second
        # outline on the hidden cap where the two pieces are sewn.
        ramp=(y.max()-y)/np.ptp(y)
        return .49,np.clip((ramp-.08)/.16,0.,1.),'ink_cloth'
    if label=='Neck' or label.startswith('Ear.'):
        return .39,.89,'ink_skin'
    if isinstance(paint,str) and paint.startswith('Ink.'):
        if paint=='Ink.cap':
            # Break on the buried lining, not across the temple overlap.
            rim=np.maximum(np.clip((y-24.)/31.,0.,1.),np.clip((-z-15.)/21.,0.,1.))
            return .65,rim,'ink_hair'
        # Release the stroke at a buried root and taper the very last section.
        v=np.clip((np.arange(len(verts))//12)/((len(verts)-2)//12-1),0.,1.)
        v[-2:]=[0.,1.]
        weight=np.interp(v,[0.,.15,.5,.87,1.],[.04,.41,1.,1.,.74])
        return .82,weight,'ink_hair'
    return (.25 if isinstance(paint,str) and paint=='accent' else .45),1.,'ink_cloth'


def armature(scene,plan,meters):
    rig=bpy.data.objects.new('Kite',bpy.data.armatures.new('Portrait controls'))
    scene.collection.objects.link(rig)
    rig.data.display_type='OCTAHEDRAL'
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    def bone(name,a,b,parent=None):
        joint=rig.data.edit_bones.new(name)
        joint.head=Vector((AXIS@a)*meters)
        joint.tail=Vector((AXIS@b)*meters)
        joint.parent=parent
        return joint
    base=bone("Base",[0,-127,-6],[0,-63,-6])
    head=bone("Head",[0,-58,-6],[0,8,-6],base)
    for key,row in plan['eyes'].items():
        eye=unpack(row)[0]
        bone("Eye."+key,eye.center,eye.center+np.array([0,.55*eye.radius,0]),head)
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def character(plan,out):
    scene=bpy.context.scene
    unit=plan["meters_per_unit"]
    rig=armature(scene,plan,unit)
    rig['metres_per_unit']=unit
    rig['source_profile']=plan['id']
    if 'calibration' in plan['design']:
        rig['unit_per_grid']=plan['design']['calibration']['unit_per_grid']
    parts=[]
    solids=[]
    outlines=[]
    palette=plan['design']['palette']
    def rgb(key):
        return np.array(list(bytes.fromhex(palette[key])))/255.
    mats={k:material(k,rgb(k),cull=k.startswith('ink_')) for k in palette if k not in ('skin','water_fold')}
    mats['skin']=material('Skin',rgb('skin'))
    maps=out/'maps'
    maps.mkdir()
    geometry=list(shapes(plan))
    vertices,faces,uv,paints,spans=head(plan)
    fringe=[q for _,bone,paint,q in geometry if bone=='Head' and
            isinstance(paint,str) and paint.startswith('hair')]
    rays=[(-.12+.125*np.cos(a),.45+.14*np.sin(a),1.) for a in np.arange(8)*np.pi/4.]
    rays.append((-.12,.45,1.))
    surface=[f for f,p in zip(faces,paints) if p in ('skin','Lid ink')]
    cast=contact_field((vertices,surface),fringe,(-80.,-49.,80.,63.),rays,pitch=.39,reach=42.)
    skin=image(maps,'Face',4096,2048,lambda uv:skin_art(plan,uv,rgb,cast))
    mats['portrait']=material('Brows and blush',rgb('skin'),skin)
    fold=image(maps,'Waterline',512,128,lambda uv:fold_art(uv,rgb))
    mats['water_fold']=material('water_fold',rgb('water'),fold)
    # Earlier saved plans predate selectable pens; keep their exact colours.
    lash_style=plan['design'].get('lash_pen','compass')
    eyelash=image(maps,'Flightline',2048,256,lambda uv:lash_art(uv,rgb,lash_style))
    mats['Lid ink']=material('Lid ink',rgb('line'),eyelash)

    def part(name,bone,verts,faces,paint,uv=None):
        data=bpy.data.meshes.new(name)
        data.from_pydata((verts@AXIS.T*unit).tolist(),[],[list(map(int,f)) for f in faces])
        data.update()
        if data.validate(verbose=False):
            raise ValueError("Unexpected mesh repair: "+name)
        ob=bpy.data.objects.new(name,data)
        scene.collection.objects.link(ob)
        parts.append(ob)
        ob.parent=rig
        group=ob.vertex_groups.new(name=bone)
        group.add(list(range(len(verts))),1.,'REPLACE')
        ob.modifiers.new('Pose','ARMATURE').object=rig
        if isinstance(paint,str):
            data.materials.append(mats[paint])
        else:
            slots=list(dict.fromkeys(paint))
            for key in slots:
                data.materials.append(mats[key])
            for p,k in zip(data.polygons,paint):
                p.material_index=slots.index(k)
        for p in data.polygons:
            p.use_smooth=True
        if uv is not None:
            layer=data.uv_layers.new(name='UVMap')
            layer.data.foreach_set('uv',np.vstack(uv).astype(np.float32).ravel())
        else:
            solids.append(ob)
        if not name.startswith('Stroke.'):
            style=pen(name,verts,paint)
            if style:
                width,pressure,tone=style
                normals=np.array([v.normal[:] for v in data.vertices])@AXIS
                shell,reverse,used,chosen=silhouette(verts,faces,normals,width,pressure)
                outlines.append((ob,bone,shell,reverse,chosen,tone))
        return ob

    face=part("Face","Head",vertices,faces,
              ['portrait' if k=='skin' else k for k in paints],uv)
    face.shape_key_add(name='Basis')
    blink={}
    mats['Cornea']=material('Tint',(.24,.16,.32),cull=True,opacity=.036)
    for name,record in plan['eyes'].items():
        indices,levels,offsets=spans[name]
        targets=[]
        for u,shift in zip(levels[1:],offsets):
            key=face.shape_key_add(name=f'Close.{name}.{round(100*u):03}',from_mix=False)
            pos=vertices.copy()
            pos[indices]+=shift
            key.data.foreach_set("co",(pos@AXIS.T*unit).astype(np.float32).ravel())
            targets.append(key)
        blink[name]=(levels,targets)
        eye,_,iris,pupil=unpack(record)
        p,f,t=globe(eye.radius,iris,pupil,sides=64,divisions=40)
        tex=image(maps,'Globe.'+name,512,1536,
                  lambda xy:eye_art(eye,iris,pupil,xy,rgb))
        node='Eye.'+name
        mats[node]=material('Pigment.'+name,rgb('iris'),tex)
        mount=painted_basis(eye,(0,0,1))
        part('Globe.'+name,node,p@mount.T+eye.center,f,node,t)
        surface,patch,chart=cornea(p,f,t,eye.radius,iris,plan['design']['cornea_u'])
        part('Cornea.'+name,node,surface@mount.T+eye.center,patch,'Cornea',chart)
        # The moving socket remains selectable as one editable region.
        face.vertex_groups.new(name='Edit.socket.'+name).add(indices.tolist(),1.,'REPLACE')
    for key in ('hair','hair_light','hair_dark','cap','wing','bob'):
        tex=image(maps,key,512,512,lambda xy:comb_art(key,xy,rgb))
        mats['Ink.'+key]=material('Ink.'+key,rgb('hair' if key in ('cap','wing','bob') else key),tex)
    for label,bone,paint,(vertices,faces) in geometry:
        if bone=='Head' and isinstance(paint,str) and (paint=='cap' or paint.startswith('hair')):
            chart=comb_uv(vertices,faces,cap=paint=='cap')
            if label.startswith(('Bob.','Swell.','Slip','Wake','Under.')):
                paint='bob'
            if label.startswith(('Wave','Wing','Wisp','Temple.','Flick.')):
                paint='wing'
            part(label,bone,vertices,faces,'Ink.'+paint,chart)
        else:
            part(label,bone,vertices,faces,paint)
    # The unpainted blockout has separate spare charts; not a packed game atlas.
    bpy.ops.object.select_all(action='DESELECT')
    for ob in solids:
        ob.select_set(True)
        ob.data.uv_layers.new(name='UVMap')
    bpy.context.view_layer.objects.active=solids[0]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.10,island_margin=.004)
    bpy.ops.object.mode_set(mode='OBJECT')
    # A second rigid mesh makes the pen visible in the GLB without bespoke shaders.
    for source,bone,vertices,reverse,chosen,tone in outlines:
        me=source.data
        chart=np.array([q.uv[:] for q in me.uv_layers.active.data])
        uv=[chart[list(me.polygons[i].loop_indices)[::-1]] for i in chosen]
        part('Stroke.'+source.name,bone,vertices,reverse,tone,uv)
    return rig,parts,blink

def export_rig(path):
    """Export a selected armature with its evaluated frame schedule."""
    bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',
        use_selection=True,export_yup=True,export_apply=False,export_extras=True,
        export_materials='EXPORT',export_skins=True,export_morph=True,export_morph_animation=True,
        export_cameras=False,export_lights=False,export_animations=True,export_animation_mode='SCENE',
        export_anim_scene_split_object=False,export_rest_position_armature=True,export_force_sampling=True,
        export_optimize_animation_size=False,export_frame_range=True,export_frame_step=1)


def animate(scene,rig,blink,plan):
    """Two seconds of acting and two of independent gaze stops; the pupil bones do not drive the eyelid keys."""
    scene.frame_start=1
    scene.frame_end=97
    scene.render.fps=24
    pivot=np.array([0.,-58.,-6.])
    target=np.asarray(plan['design']['target_head_u'],float)
    def arc(f,start,end):
        x=np.clip((f-start)/(end-start),0.,1.)
        return x*x*(3.-2.*x)
    def key(name,rotation_head,f):
        pb=rig.pose.bones[name]
        b=np.array(pb.bone.matrix_local.to_3x3())
        basis=b.T@AXIS
        pb.rotation_mode='QUATERNION'
        pb.rotation_quaternion=Matrix(basis@rotation_head@basis.T).to_quaternion()
        pb.keyframe_insert(data_path="rotation_quaternion",frame=f,group=name)
    for f in range(scene.frame_start,scene.frame_end+1):
        follow=arc(f,13,18)*(1.-arc(f,36,47))
        turn=arc(f,18,26)*(1.-arc(f,34,46))
        q=rotation(19*turn,4*turn,-5*turn)
        key('Head',q,f)
        for name,record in plan['eyes'].items():
            eye=unpack(record)[0]
            fixed=aim(eye.center,target=q.T@(target-pivot)+pivot)
            n=np.array([0.,0.,1.])*(1.-follow)+follow*fixed
            if f>49:
                n=rotation(*targets(f,plan['design'].get('diagonals')))[:,2]
            key('Eye.'+name,iris_frame(n),f)
            closed=closure(f,name,plan['design'].get('settle',0.))
            knots,keys=blink[name]
            for channel,w in zip(keys,morph_tracks(knots,closed)):
                channel.value=float(w)
                channel.keyframe_insert(data_path="value",frame=f,group='Blink.'+name)
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for point in curve.keyframe_points:
                            point.interpolation='LINEAR'
    for frame,label in ((1,'Rest'),(9,'Wink L'),(18,'Gaze only'),(26,'Follow'),
                        (31,'Both closed'),(35,'Open'),(43,'Wink R'),(49,'Rest'),(55,'Left stop'),(67,'Right stop'),
                        (79,'Up stop'),(91,'Down stop'),(97,'Return')):
        scene.timeline_markers.new(label,frame=frame)
    if plan['design'].get('diagonals'):
        for frame in (52,70):
            scene.timeline_markers.new('Diagonal '+str(frame),frame=frame)
    scene.frame_set(1)


def setup_camera(scene,unit):
    scene.render.engine='BLENDER_EEVEE'
    scene.eevee.taa_render_samples=16
    scene.view_settings.view_transform='Standard'
    scene.render.film_transparent=True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    scene.render.resolution_percentage=100
    scene.world=bpy.data.worlds.new("Paper")
    scene.world.color=(.34,.33,.32)
    cam=bpy.data.objects.new("Window",bpy.data.cameras.new("Orthographic"))
    scene.collection.objects.link(cam)
    scene.camera=cam
    cam.data.type='ORTHO'
    cam.data.clip_start=.01
    cam.data.clip_end=50
    def view(settings):
        q=AXIS@rotation(settings['yaw'],settings['pitch'],settings['roll']).T
        target=np.asarray(settings['anchor'])
        cam.matrix_world=(Matrix.Translation(Vector(AXIS@target*unit+q[:,2]*2.)) @
                          Matrix(q).to_4x4())
        cam.data.ortho_scale=settings['span']*unit
        scene.render.resolution_x,scene.render.resolution_y=settings['size']
        bpy.context.view_layer.update()
    view(next(windows()))
    return view


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--render",action="store_true",help="Render the motion and the profile windows")
    args=cli.parse_args(sys.argv[sys.argv.index("--")+1:])
    if not bpy.app.background or bpy.data.filepath:
        cli.error("Use a fresh background Blender session, not an existing file")
    plan=json.loads(args.plan.read_text('utf8'))
    if (plan['schema']!='charfit.plan/1' or plan['id']!='Kite' or
            plan['status']!=('measured_candidate' if 'calibration' in plan['design'] else
                            'within_observed_tolerance') or set(plan['eyes'])!={'R','L'}):
        cli.error("This example expects the fitted Kite plan, not a provisional or case-specific rig")
    paper=args.plan.parent/'draft.json'
    if not paper.is_file():
        cli.error("Draw and inspect the study with kite_board.py first")
    draft=json.loads(paper.read_text('utf8'))
    if any(draft.get(k)!=v for k,v in constraints(plan).items()):
        cli.error("Stale drawing: regenerate both sheets and compare to the revised plan")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    rig,parts,blink=character(plan,out)
    animate(scene,rig,blink,plan)
    full='calibration' in plan['design']
    view=setup_camera(scene,plan['meters_per_unit'])
    view(next(windows(full=full)))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.overlay.show_overlays=False
                space.overlay.show_extras=True
                space.region_3d.view_distance=.46 if full else .39
                space.region_3d.view_perspective='ORTHO'
                space.region_3d.view_rotation=Matrix(AXIS).to_quaternion()
                space.shading.color_type='TEXTURE'
                space.shading.type='MATERIAL'
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=rig
    rig.select_set(True)
    for im in bpy.data.images:
        if im.packed_file:
            im.filepath_raw='//maps/'+Path(im.filepath_raw).name
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'Kite.blend'),relative_remap=False)
    for ob in parts:
        ob.select_set(True)
    export_rig(out/'Kite.glb')
    views=[]
    for settings in windows(full=full,diagonals=plan['design'].get('diagonals'),
                            settle=plan['design'].get('settle',0.)):
        u=plan['meters_per_unit']
        views.append(dict(settings,span=settings['span']*u,
                          anchor=(np.array(settings['anchor'])*u).tolist()))
        if args.render:
            scene.frame_set(round(settings['t']*24))
            view(settings)
            scene.render.filepath=str(out/(settings['name']+'.png'))
            bpy.ops.render.render(write_still=True)
    (out/'views.json').write_text(json.dumps(views,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
