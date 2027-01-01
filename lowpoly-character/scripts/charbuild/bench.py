"""Editable cel-neutral setting study. Blender module; no reference pixels.

The caller supplies the actor's piece list in drawing coordinates, swatches,
face and eye painters, and exactly one recipe with measured head-local sections.
"""
import json
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
import numpy as np

from charfit.camera import rotation
from charfit.gates import Axes
from charfit.marks import unpack
from charfit.eyes import painted_basis
from .faceplate import windows
from .ink import contact_field,flat_material,silhouette
from .lidfit import morph_tracks
from .orbit import globe,cornea,pupil_bed

AXIS=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
FPS=24
ROLES=('Base','Head','Eye.R','Eye.L')


def page(directory,name,w,h,brush):
    """Create a packed sRGB image in a fresh maps/ folder."""
    data=np.ones((h,w,4),np.float32)
    for y in range(0,h,96):
        uv=np.meshgrid((np.arange(w)+.5)/w,(np.arange(y,min(y+96,h))+.5)/h)
        data[y:y+96,:,:3]=brush(*uv)
    if not np.isfinite(data).all():
        raise ValueError('Non-finite paint: '+name)
    image=bpy.data.images.new(name,w,h,alpha=False)
    image.pixels.foreach_set(data.ravel())
    image.filepath_raw=str(directory/(name+'.png'))
    image.file_format='PNG'
    image.save()
    image.pack()
    return image


def control_rig(scene,plan):
    axes=Axes(**plan['design']['axes'])
    unit=plan['meters_per_unit']
    D=axes.spacing
    obj=bpy.data.objects.new(plan['id'],bpy.data.armatures.new('Portrait controls'))
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    def joint(name,p,q,parent=None):
        b=obj.data.edit_bones.new(name)
        b.head=Vector(AXIS@p*unit)
        b.tail=Vector(AXIS@q*unit)
        b.parent=parent
        return b
    base=joint('Base',[0,-2.2*D,0],[0,-1.1*D,0])
    pivot=plan['design'].get('pivot',[0,-.80*D,0])
    head=joint('Head',pivot,np.asarray(pivot)+[0,D,0],base)
    for name,r in plan['eyes'].items():
        e=unpack(r)[0]
        joint('Eye.'+name,e.center,e.center+[0,.56*e.radius,0],head)
    bpy.ops.object.mode_set(mode='OBJECT')
    obj['chart_units_to_metres']=unit
    obj['frontal_spacing']=D
    obj.data.display_type='OCTAHEDRAL'
    return obj


class Atelier:
    def __init__(self,scene,plan,swatches,out):
        self.scene=scene
        self.plan=plan
        self.axes=Axes(**plan['design']['axes'])
        self.unit=plan['meters_per_unit']
        self.rig=control_rig(scene,plan)
        self.maps=out/'maps'
        self.maps.mkdir()
        self.swatches=swatches
        self.materials={}
        self.objects={}
        self.empty_uv=[]
        self.outlines=[]
        self.blink={}

    def color(self,name):
        pigment=name[1:] if name.startswith('#') else self.swatches[name]
        return np.asarray(list(bytes.fromhex(pigment)),float)/255.

    def palette(self,name,stroke=False):
        key=('Pen.' if stroke else '')+name
        if key not in self.materials:
            self.materials[key]=flat_material(key,self.color(name),cull=stroke)
        return self.materials[key]

    def canvas(self,name,w,h,brush):
        image=page(self.maps,name,w,h,brush)
        self.materials[name]=flat_material(name,(1.,1.,1.),texture=image)

    def add(self,name,p,f,color,joint,uv=None,*,stroke=False,pen=0.,tone=None,pressure=1.):
        if name in self.objects or name in ROLES or len(name.encode('utf8'))>62 or joint not in ROLES:
            raise ValueError('Duplicate, long or unmatched part: '+name)
        p=np.asarray(p,float)
        if not len(p) or not len(f) or not np.isfinite(p).all():
            raise ValueError('Missing geometry: '+name)
        me=bpy.data.meshes.new(name)
        me.from_pydata((p@AXIS.T*self.unit).tolist(),[],[list(map(int,g)) for g in f])
        me.update()
        if me.validate(verbose=False):
            raise ValueError('Blender repaired '+name)
        ob=bpy.data.objects.new(name,me)
        self.scene.collection.objects.link(ob)
        self.objects[name]=ob
        ob.parent=self.rig
        ob.vertex_groups.new(name=joint).add(list(range(len(p))),1.,'REPLACE')
        ob.modifiers.new('Character','ARMATURE').object=self.rig
        if isinstance(color,str):
            me.materials.append(self.palette(color,stroke))
        else:
            if len(color)!=len(f):
                raise ValueError('Swatches do not match faces of '+name)
            keys=list(dict.fromkeys(color))
            for key in keys:
                me.materials.append(self.palette(key,stroke))
            indices={v:k for k,v in enumerate(keys)}
            me.polygons.foreach_set('material_index',np.array([indices[v] for v in color],np.int32))
        me.polygons.foreach_set('use_smooth',np.ones(len(f),dtype=bool))
        if uv is not None:
            xy=np.vstack(uv)
            if xy.shape!=(len(me.loops),2) or not np.isfinite(xy).all():
                raise ValueError('Invalid corner chart in '+name)
            me.uv_layers.new(name='UVMap').data.foreach_set('uv',xy.astype(np.float32).ravel())
        else:
            self.empty_uv.append(ob)
        if pen>0:
            normals=np.array([v.normal[:] for v in me.vertices])@AXIS
            shell,reverse,_,chosen=silhouette(p,f,normals,pen,pressure)
            self.outlines.append((ob,joint,shell,reverse,chosen,tone))
        return ob

    def assign(self,parts,paints):
        data=self.plan['design']
        D=self.axes.spacing
        raw=[(p,self.axes.solid(p.points)) for p in parts]
        fringe=[(v,p.faces) for p,v in raw if paints.occluder(p.name)]
        head=windows(self.plan)
        skin=[f for f,t in zip(head.faces,head.paint) if t=='skin']
        field=None
        if fringe:
            incident=[(-.11+.06*np.cos(t),.49+.09*np.sin(t),1.) for t in np.arange(6)*np.pi/3.]
            # Freeze the hair cast in the original neutral UV chart when
            # comparing a width-only art revision. No lighting refit per mesh.
            receiver=head
            if 'cheek' in data:
                original=dict(data)
                del original['cheek']
                receiver=windows(dict(self.plan,design=original))
            field=contact_field((receiver.points,skin),fringe,(-1.16*D,-.71*D,1.16*D,.91*D),
                                incident,pitch=D/180,reach=.63*D)
        self.canvas('Complexion',4096,2048,
                    lambda x,y:paints.skin(self.plan,x,y,self.color,field))
        face_color=['Complexion' if k=='skin' else k for k in head.paint]
        for k in self.plan['eyes']:
            self.materials['cup.'+k]=flat_material('cup.'+k,self.color('white'))
            self.materials['shade.'+k]=flat_material('shade.'+k,self.color('silver'))
        face=self.add('Face',head.points,head.faces,face_color,'Head',head.uv,
                      pen=data['line'],tone='skin_ink',pressure=head.shell)
        face.shape_key_add(name='Basis')
        for j,col in enumerate(head.coords['meridians'].T[::data['cut']['sides']//8]):
            face.vertex_groups.new(name='Guide.Longitude.%02d'%j).add(col[col>=0].tolist(),1.,'REPLACE')
        self.materials['Clear']=flat_material('Clear',[.53,.72,.86],cull=True,opacity=.028)
        for k,record in self.plan['eyes'].items():
            ids,levels,changes=head.keys[k]
            keys=[]
            for v,delta in zip(levels[1:],changes):
                key=face.shape_key_add(name='Seal.%s.%03d'%(k,round(100*v)),from_mix=False)
                p=head.points.copy()
                p[ids]+=delta
                key.data.foreach_set('co',(p@AXIS.T*self.unit).astype(np.float32).ravel())
                keys.append(key)
            self.blink[k]=(levels,keys)
            for label,group in [('Tissue',ids),('Rim',np.unique(head.rims[k]))]:
                face.vertex_groups.new(name=label+'.'+k).add(group.tolist(),1.,'REPLACE')
            eye,lids,ri,rp=unpack(record)
            self.canvas('Iris.'+k,640,1536,
                        lambda x,y:paints.iris(data,k,x,y,self.color,eye,ri,rp))
            p,f,t=globe(eye.radius,ri,rp,sides=64,divisions=40)
            mount=painted_basis(eye,(0.,0.,1.))
            a,b,chart=cornea(p,f,t,eye.radius,ri,data['cornea'])
            if 'iris_relief' in data:
                # Move the two layers together; keep the tear-film thickness.
                new=pupil_bed(p,eye.radius,ri,data['iris_relief'])
                cap=p[:,2]>=np.sqrt(eye.radius**2-ri**2)-1.e-9*eye.radius
                a+=new[cap]-p[cap]
                p=new
            self.add('Globe.'+k,p@mount.T+eye.center,f,'Iris.'+k,'Eye.'+k,t)
            self.add('Cornea.'+k,a@mount.T+eye.center,b,'Clear','Eye.'+k,chart)
        for part,p in raw:
            self.add(part.name,p,part.faces,part.color,part.joint,part.uv,pen=part.pen,
                     tone=part.tone,pressure=part.pressure)

    def finish(self):
        if self.empty_uv:
            bpy.ops.object.select_all(action='DESELECT')
            for ob in self.empty_uv:
                ob.select_set(True)
                ob.data.uv_layers.new(name='UVMap')
            bpy.context.view_layer.objects.active=self.empty_uv[0]
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.smart_project(angle_limit=1.04,island_margin=.003)
            bpy.ops.object.mode_set(mode='OBJECT')
        for ob,joint,p,f,chosen,tone in self.outlines:
            me=ob.data
            uv=np.array([q.uv[:] for q in me.uv_layers.active.data])
            chart=[uv[list(me.polygons[i].loop_indices)[::-1]] for i in chosen]
            self.add('Stroke.'+ob.name,p,f,tone,joint,chart,stroke=True)
        self.scene.frame_set(1)


def performance(f):
    # A repeatable eye test, not a full-body action. Head stays in rest space.
    def pulse(start,peak,end):
        s=np.clip((f-start)/(peak-start) if f<=peak else (end-f)/(end-peak),0.,1.)
        return float(s*s*(3.-2.*s))
    a=pulse(9,15,22)
    lids={'L':a+pulse(63,69,75),'R':a+pulse(75,81,87)}
    yaw=10.*(pulse(22,32,42)-pulse(42,52,62))
    pitch=6.*pulse(32,42,52)-5.*pulse(52,61,69)
    return yaw,pitch,lids


def act(book):
    scene=book.scene
    scene.frame_start,scene.frame_end=1,97
    scene.render.fps=FPS
    for f in range(scene.frame_start,scene.frame_end+1):
        yaw,pitch,blink=performance(f)
        for key,amount in blink.items():
            bone=book.rig.pose.bones['Eye.'+key]
            orientation=np.asarray(bone.bone.matrix_local.to_3x3()).T@AXIS
            bone.rotation_mode='QUATERNION'
            bone.rotation_quaternion=Matrix(orientation@rotation(yaw,pitch,0.)@orientation.T).to_quaternion()
            bone.keyframe_insert(data_path='rotation_quaternion',frame=f,group=key)
            t,keys=book.blink[key]
            for w,step in zip(morph_tracks(t,amount),keys):
                step.value=float(w)
                step.keyframe_insert(data_path='value',frame=f)
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for channel in strip.channelbags:
                    for curve in channel.fcurves:
                        for p in curve.keyframe_points:
                            p.interpolation='LINEAR'
    for i,label in ((1,'Setting'),(15,'Closed'),(32,'Right'),(42,'Down'),(52,'Left'),
                    (61,'Up'),(69,'Close L'),(81,'Close R'),(97,'Return')):
        scene.timeline_markers.new(label,frame=i)
    scene.frame_set(1)


def window(scene):
    """Render the named orthographic gate in metres, independent of selection."""
    scene.render.engine='BLENDER_EEVEE'
    scene.eevee.taa_render_samples=16
    scene.view_settings.view_transform='Standard'
    scene.render.film_transparent=True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    scene.render.resolution_percentage=100
    scene.world=bpy.data.worlds.new('Paper')
    scene.world.color=(.45,.43,.41)
    cam=bpy.data.objects.new('Matched gate',bpy.data.cameras.new('Orthographic'))
    scene.collection.objects.link(cam)
    scene.camera=cam
    cam.data.type='ORTHO'
    cam.data.clip_start=.01
    cam.data.clip_end=50.
    def apply(v):
        q=AXIS@rotation(v['yaw'],v['pitch'],v['roll']).T
        target=AXIS@np.asarray(v['anchor'])
        cam.matrix_world=Matrix.Translation(Vector(target+q[:,2]*4.))@Matrix(q).to_4x4()
        cam.data.ortho_scale=v['span']
        scene.render.resolution_x,scene.render.resolution_y=v['size']
        scene.frame_set(round(v['t']*FPS))
        bpy.context.view_layer.update()
    return apply


def snapshots(design,units):
    """Face gate centred between the eyes and forehead. No view-dependent scaling."""
    d=design['axes']['spacing']
    head_size,head_shift=design.get('portrait_D',(6.3,.10))
    def gate(name,theta=0,phi=0,rho=0,f=1,span=head_size,offset=(0,head_shift,0),size=(1260,1260)):
        return dict(name=name,clip=0,t=f/FPS,yaw=theta,pitch=phi,roll=rho,
                    anchor=(np.asarray(offset)*d*units).tolist(),span=span*d*units,size=size)
    yield gate('portrait')
    yield gate('detail',span=3.2,offset=(0,.16,.43),size=(1200,1100))
    height=(design['floor']-design['cap'])/d
    v=(design['axes']['v0']-(design['floor']+design['cap'])*.5)/d
    for yaw in [0,-30,-45,-60,-90,45,90,135,180]:
        yield gate('stand%+03d'%yaw,yaw,span=height*design.get('full_margin',1.125),offset=(0,v+.35,0),size=(840,1470))
    for theta in (-30,30,-45,45,-60,60,-90,90,135,180):
        yield gate('yaw%+03d'%theta,theta)
    for i in (-1,1):
        yield gate('pitch%+d'%i,0,i*23.)
        yield gate('incline%+d'%i,i*38,-i*15,9*i)
    for f in (12,15,32,42,52,61,69,81):
        yield gate('eyes-%02d'%f,0 if f!=61 else 25,f=f,span=2.40,offset=(0,-.055,.42),size=(1040,620))
    yield gate('closed-side',-76,f=15)
    yield gate('closed-turn',40,-9,8,f=15)


def publish(book,views,out):
    rig=book.rig
    book.scene.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':
                continue
            space=area.spaces.active
            space.overlay.show_overlays=False
            space.overlay.show_extras=True
            space.region_3d.view_distance=views[2]['span']*.86
            space.region_3d.view_location=Vector(AXIS@np.asarray(views[2]['anchor']))
            space.region_3d.view_perspective='ORTHO'
            space.region_3d.view_rotation=Matrix(AXIS).to_quaternion()
            space.shading.color_type='TEXTURE'
            space.shading.type='MATERIAL'
    for image in bpy.data.images:
        if image.packed_file:
            image.filepath_raw='//maps/'+Path(image.filepath_raw).name
    with (out/'views.json').open('x',encoding='utf8') as fp:
        json.dump(views,fp,ensure_ascii=False,indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(rig.name+'.blend')),relative_remap=False)
    for ob in book.objects.values():
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out/(rig.name+'.glb')),export_format='GLB',
        use_selection=True,export_yup=True,export_apply=False,export_extras=True,
        export_materials='EXPORT',export_skins=True,export_morph=True,export_morph_animation=True,
        export_cameras=False,export_lights=False,export_animations=True,export_animation_mode='SCENE',
        export_anim_scene_split_object=False,export_rest_position_armature=True,export_force_sampling=True,
        export_optimize_animation_size=False,export_frame_range=True,export_frame_step=1)


def build(model,colors,parts,paints,out):
    if not bpy.app.background or bpy.data.filepath:
        raise ValueError('Use an empty background session')
    out.mkdir(parents=True,exist_ok=False)
    with (out/'plan.json').open('x',encoding='utf8') as fp:
        json.dump(model,fp,ensure_ascii=False,allow_nan=False,indent=1)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    book=Atelier(scene,model,colors,out)
    book.assign(parts,paints)
    book.finish()
    act(book)
    views=list(snapshots(model['design'],book.unit))
    gate=window(scene)
    gate(views[0])
    publish(book,views,out)
    return book,gate,views


def render(scene,gate,views,out):
    out.mkdir(parents=True,exist_ok=False)
    for v in views:
        gate(v)
        scene.render.filepath=str(out/(v['name']+'.png'))
        bpy.ops.render.render(write_still=True)
