"""Reopen an assembled Blender scene for colour checks OR a versioned release.

blender -b atelier.blend --python-exit-code 1 -P release.py -- study DIR
blender -b midolan_v012.blend --python-exit-code 1 -P release.py -- paper DIR midolan_plan.json
blender -b atelier.blend --python-exit-code 1 -P release.py -- deliver DIR v012
"""
from pathlib import Path
from math import radians, sin
import argparse
import shutil
import sys

import bpy

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sculpt
import arm_rig
import lens
from figure_camera import HEEL_REGION
from lowpoly import SCALE
from master import M
from orbits import EYES
from stature import STANDING, read_plan
from stocking import VIEW_CUT

DRESS=('Torso','Collar','Jabot','Placket','Skirt','Sleeves','Cuffs')
HAIR=('HairShell','HairBack','Bangs','HairFront','HairSilk')
GROUPS={'Hair':HAIR,'Costume':DRESS,'Eyes':(*EYES,'Lashes')}


def arm_views(folder):
    """Both sleeves in context, framed the same way across skeleton edits."""
    folder.mkdir(parents=True,exist_ok=True)
    lens.camera((90,0,0),region=HEEL_REGION,pixels=884)
    bpy.context.scene.render.filepath=str(folder/'heel.png')
    bpy.ops.render.render(write_still=True)
    for name,yaw in (('right',90.),('oblique',-32.)):
        aim=(0.,-16.,502.) if yaw==90 else (82.,-23.,502.)
        lens.camera((yaw,0,0),region=(aim,187.,330.),pixels=1590)
        bpy.context.scene.render.filepath=str(folder/('arm-'+name+'.png'))
        bpy.ops.render.render(write_still=True)


def garment_views(folder):
    """The same physical windows before and after fitting, including the hair.

    This works on both the work scene and a parented release: only the
    orthographic camera moves. Neither the subject nor its rig is touched.
    """
    arm_views(folder)
    for name,pose,region in [
        ('front',(0,0,0),((0.,-10.,587.),204.,168.)),
        ('quarter',(-47,0,0),((0.,-10.,587.),204.,168.)),
        ('side',(-90,0,0),((0.,-10.,587.),204.,168.)),
        ('hand',(91,-6,0),((101.,-26.,410.),164.,157.))]:
        lens.camera(pose,region=region,pixels=1120)
        bpy.context.scene.render.filepath=str(folder/('garment-'+name+'.png'))
        bpy.ops.render.render(write_still=True)


def clothing(objects,folder):
    """Standing costume, then a material study of just the original hosiery.

    The temporary ankle crop is cut only on the saved 71-unit edge loop.
    The delivery remains one continuous stocking per leg.
    """
    import bmesh
    lens.shot(folder,'yoke',(-14,4,0),region=((0.,-33.,609.),163.,148.),pixels=1260)
    lens.shot(folder,'sleeve',(-64,-4,0),region=((106.,-3.,414.),127.,148.),pixels=1260)
    lens.shot(folder,'drape',(-21,1,0),region=((0.,18.,412.),385.,372.),pixels=1260)
    legs=bpy.data.objects['Legs']
    original=legs.data
    sample=original.copy()
    trim=bmesh.new()
    trim.from_mesh(original)
    bmesh.ops.delete(trim,geom=[v for v in trim.verts if v.co.z>VIEW_CUT*SCALE+1.e-6],
                     context='VERTS')
    trim.to_mesh(sample)
    trim.free()
    legs.data=sample
    for ob in objects:
        ob.hide_render=ob!=legs
    for name,pose,region in [
            ('top', (0.,32.,0.),((0.,-7.,17.),113.,91.)),
            ('profile',(-90.,0.,0.),((0.,-7.,23.),113.,91.)),
            ('sole',(0.,-90.,0.),((0.,-7.,17.),129.,104.)),
            ('front',(0.,4.,0.),((0.,-10.,26.),103.,83.)),
            ('turn',(23.,-34.,0.),((0.,-6.,24.),120.,97.))]:
        lens.shot(folder,'sock-'+name,pose,region=region,pixels=1050)
    legs.modifiers['Outline'].show_render=False
    lens.settings(studio=True)
    shade=bpy.context.scene.display.shading
    shade.color_type='SINGLE'
    shade.single_color=(.71,.69,.74)
    lens.shot(folder,'sock-clay',(0.,4.,0.),region=((0.,-10.,26.),103.,83.),pixels=1050)
    legs.modifiers['Outline'].show_render=True
    for ob in objects:
        ob.hide_render=False
    legs.data=original
    bpy.data.meshes.remove(sample)
    lens.settings(final=True)


def paper_views(folder,plan):
    """Reshoot the full figure and the six distal sketches at their original scale."""
    import bmesh
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    import numpy as np
    from figure_camera import Camera, COLUMNS, WINDOWS, HALF_WIDTH, closeups
    from foot_plan import ANKLE_CUT, rails

    settings=read_plan(plan)
    folder.mkdir(parents=True,exist_ok=True)
    lens.settings(final=True)
    scene=bpy.context.scene

    def shoot(view,aim,w,h,anchors,name):
        k,d=view.scale,view.distance
        origin=np.array([*aim,view.height])
        cam=lens.camera((view.yaw,view.pitch,0.),region=(origin,w/k,h/k),pixels=2*h)
        cam.data.sensor_fit='VERTICAL'
        if d:
            cam.data.type='PERSP'
            cam.data.lens=cam.data.sensor_height*k*d/h
            cam.matrix_world.translation=Vector(origin*SCALE)+cam.matrix_world.to_3x3()@Vector((0,0,d*SCALE))
        bpy.context.view_layer.update()
        got=np.array([world_to_camera_view(scene,cam,Vector(pt*SCALE))[:2] for pt in anchors])
        xy=(got-.5)*[w,-h]
        expected=view(anchors)[:,:2]-view.centre
        error=float(np.linalg.norm(expected-xy,axis=1).max())
        if error>.01:
            raise ValueError(f'Camera {name} disagrees by {error:.4f} drawing pixels')
        print(f'Sketch projection {name}: max {error:.6f} px')
        scene.render.filepath=str(folder/f'{name}.png')
        bpy.ops.render.render(write_still=True)
        cam.data.sensor_fit='AUTO'

    anchors=np.vstack([settings['arm'],[0,settings['foot']['heel'],0],
                       [0,settings['foot']['toe'],0],[0,1,settings['eye']]])
    for i,view in enumerate(settings['views']):
        shoot(Camera(**view),(0.,0.),592,1088,anchors,f'paper-{i}')

    # The distal sheet looks at the character's left side only. Mask the
    # opposite branch in this render process, retaining the actual arm weights,
    # ring normals, colours, camera distances and pose. Never resave the rig.
    limbs={'Hands','Sleeves','Cuffs','Legs'}
    for key in limbs:
        mesh=scene.objects[key].data
        edit=bmesh.new()
        edit.from_mesh(mesh)
        bmesh.ops.delete(edit,geom=[v for v in edit.verts if v.co.x<0],context='VERTS')
        edit.to_mesh(mesh)
        edit.free()
        mesh.update()
    rows=rails(settings['foot']['extra'])
    sole=rows[rows[...,2]<=ANKLE_CUT]
    mid=.5*(sole[:,:2].min(axis=0)+sole[:,:2].max(axis=0))
    probes=[np.array(settings['finger_axes']).reshape(-1,3),sole[::36]]
    for row,(top,bottom) in enumerate(WINDOWS):
        keep={'Legs'} if row else limbs-{'Legs'}
        for ob in scene.objects:
            if ob.type=='MESH':
                ob.hide_render=ob.name not in keep
        for i in range(len(COLUMNS)):
            view=closeups(i,settings['arm'][-1],mid)[row]
            cy=view.centre[1]
            h=int(2*max(cy-top,bottom-cy))
            shoot(view,view.aim,2*HALF_WIDTH,h,probes[row],f'detail-{row}-{i}')


def study(objects, folder):
    folder.mkdir(parents=True,exist_ok=True)
    lens.settings(final=True)
    garment_views(folder)
    clothing(objects,folder)
    angles=(-22,-9,0)
    width=1280./1.55*M.k
    height=M.sheet_eye_z+M.eye_y*M.k-54./1.55*M.k
    lens.shot(folder,'portrait',angles,gaze='rest',width=width,pixels=2560,center=height)
    for name,pose,target,width,offset in [
        ('meeting',angles,'camera',267.5,0.),
        ('ahead',angles,'rest',267.5,0.),
        ('fixation',angles,[225.,-60.,750.],267.5,0.),
        ('attitude',(-37.,-3.,4.),'camera',313.,13.),
        ('slope',(45.,12.,-6.),'camera',330.,-14.),
        ('profile-gaze',(-90.,0.,0.),'rest',305.,46.),
        ('crown',(22.,24.,-8.),'rest',354.,-16.),
        ('behind',(157.,-9.,-4.),'rest',336.,-4.)]:
        lens.shot(folder,name,pose,gaze=target,width=width,offset=offset,pixels=1400,center=700.)
    # The character looks ahead in both profiles. Do not substitute a
    # camera-tracking still for the neutral pose in the exported mesh.
    for yaw in (-90,-65,-36,0,36,65,90):
        lens.shot(folder,f'rest{yaw}',(yaw,0.,0.),pixels=1440,width=221.,
                  offset=27.*sin(radians(yaw)),center=686.)
    for name in ('HairSilk','HairFront','Bangs'):
        bpy.data.objects[name].hide_render=True
    lens.shot(folder,'parted',angles,gaze='camera',pixels=1100)
    for name in HAIR:
        ob=bpy.data.objects[name]
        ob.hide_render=False
        color={'HairShell':'8071bf','HairBack':'7262ae','HairFront':'44ae88',
               'Bangs':'e88179','HairSilk':'47a78d'}[name]
        mat=bpy.data.materials.new('Check_'+name)
        mat.use_nodes=True
        node=mat.node_tree.nodes.new('ShaderNodeEmission')
        node.inputs[0].default_value=tuple((int(color[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1.,)
        mat.node_tree.links.new(node.outputs[0],mat.node_tree.nodes['Material Output'].inputs['Surface'])
        ob.data.materials[0]=mat
    lens.shot(folder,'zones',angles,gaze='camera',pixels=1100)
    for ob in objects:
        ob.hide_render=ob.name not in ('Head','Neck','Ears',*EYES)
        if ob.hide_render:
            continue
        mat=bpy.data.materials.new('Clay_'+ob.name)
        mat.diffuse_color=(.61,.61,.61,1.)
        ob.data.materials[0]=mat
        if ob.name in EYES:
            mark=bpy.data.materials.new('IrisZone_'+ob.name)
            mark.diffuse_color=(.18,.18,.18,1.)
            ob.data.materials.append(mark)
            for face in ob.data.polygons:
                if -face.center.y > ob['iris_distance']:
                    face.material_index=len(ob.data.materials)-1
        for modifier in ob.modifiers:
            modifier.show_render=False
    lens.settings(studio=True)
    lens.shot(folder,'clay-study',angles,gaze='camera',width=255.,pixels=1100)
    # Poses and diagnostic pigments exist only in this process.


def baseline(folder):
    """Render the previous delivery at rest, without changing its own rig."""
    folder.mkdir(parents=True,exist_ok=True)
    lens.settings(final=True)
    garment_views(folder)
    for label,pose,res,w,dx in [('front',(0,0,0),1300,282.,0.),
                               ('quarter',(43,9,-5),1200,322.,-14.),
                               ('side',(-90,0,0),1200,291.,46.)]:
        lens.camera(pose,width=w,pixels=res,offset=dx)
        bpy.context.scene.render.filepath=str(folder/(label+'.png'))
        bpy.ops.render.render(write_still=True)


def target_control(collection):
    target=bpy.data.objects.new('GazeTarget',None)
    target.empty_display_type='SPHERE'
    target.empty_display_size=.05
    target.location=(0.,-2.2,STANDING.sheet_eye_z*SCALE)
    target['Follow']=0.
    target.id_properties_ui('Follow').update(min=0.,max=1.,description='0 = neutral; 1 = both pupils follow this object')
    collection.objects.link(target)
    for name in EYES:
        eye=bpy.data.objects[name]
        # Keep the artist's rest meridian in the child. Tracking belongs to
        # the parent at the sphere centre; it must not erase this calibration.
        pivot=bpy.data.objects.new(name+'Pivot',None)
        collection.objects.link(pivot)
        pivot.empty_display_type='PLAIN_AXES'
        pivot.empty_display_size=.028
        pivot.location=eye.location.copy()
        eye.parent=pivot
        eye.location=(0.,0.,0.)
        con=pivot.constraints.new('DAMPED_TRACK')
        con.name='Common target'
        con.track_axis='TRACK_NEGATIVE_Y'
        con.target=target
        con.influence=0.
        drive=con.driver_add('influence').driver
        drive.type='AVERAGE'
        prop=drive.variables.new()
        prop.name='weight'
        prop.type='SINGLE_PROP'
        prop.targets[0].id=target
        prop.targets[0].data_path='["Follow"]'
        stop=pivot.constraints.new('LIMIT_ROTATION')
        stop.name='Eye travel'
        stop.owner_space='LOCAL'
        for axis,angle in zip('xyz',(11.,0.,18.)):
            setattr(stop,'use_limit_'+axis,True)
            setattr(stop,'min_'+axis,-radians(angle))
            setattr(stop,'max_'+axis,radians(angle))
    bpy.context.view_layer.update()


def deliver(objects,dest,version):
    if len(version)<4 or version[0]!='v' or not version[1:].isdigit():
        raise ValueError('Use a fresh numeric version, e.g. v012')
    base='midolan_'+version
    folder=dest/'textures'/base
    if any(dest.glob(base+'.*')) or folder.exists():
        raise FileExistsError(f'Choose a fresh version: {base}')
    images=[im for im in bpy.data.images if im.name.startswith('Midolan_')]
    if len(images)!=4 or any(not Path(bpy.path.abspath(im.filepath)).is_file() for im in images):
        raise ValueError('All four atlas files are required')
    folder.mkdir(parents=True)
    bpy.context.preferences.filepaths.save_version=0
    scene=bpy.context.scene
    lens.camera((0,0,0),full=True,pixels=1780)
    lens.aim((0,0,0))
    for img in images:
        dst=folder/(img.name+'.png')
        shutil.copyfile(bpy.path.abspath(img.filepath),dst)
        img.filepath=str(dst)
        img.reload()
        img.pack()
    root=bpy.data.collections.new('Midolan · '+version)
    scene.collection.children.link(root)
    for key,items in GROUPS.items():
        col=bpy.data.collections.new(key)
        root.children.link(col)
        for name in items:
            ob=bpy.data.objects[name]
            for original in list(ob.users_collection):
                original.objects.unlink(ob)
            col.objects.link(ob)
    for ob in objects:
        if root not in ob.users_collection and scene.collection in ob.users_collection:
            scene.collection.objects.unlink(ob)
            root.objects.link(ob)
        nodes=ob.data.materials[0].node_tree.nodes
        nodes.active=nodes['BaseColor']
    origin=bpy.data.objects['Head']['cranium_origin_m'][:]
    bpy.data.objects['Legs']['stocking_cut_m']=VIEW_CUT*SCALE
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':
                continue
            space=area.spaces.active
            space.overlay.show_overlays=False
            space.region_3d.view_location=(0.,0.,.84)
            space.region_3d.view_distance=2.5
            space.region_3d.view_rotation=(.70710678,.70710678,0.,0.)
            space.region_3d.view_perspective='ORTHO'
            space.shading.type='SOLID'
            space.shading.light='FLAT'
            space.shading.color_type='TEXTURE'
    target_control(bpy.data.collections['Eyes'])
    rig=arm_rig.install(bpy.data.collections['Costume'])
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=bpy.data.objects['Head']
    blend=dest/(base+'.blend')
    bpy.ops.wm.save_as_mainfile(filepath=str(blend),compress=True,relative_remap=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)
    # Preserve the six local arm bones and the two eye pivots. The Blender
    # target and outline modifiers never become mesh geometry or a baked pose.
    # Custom values are plain JSON; the glTF exporter converts transforms
    # from Z-up to Y-up but cannot know which extras are physical vectors.
    bpy.data.objects['Head']['cranium_origin_m']=[float(origin[0]),float(origin[2]),float(-origin[1])]
    for name in EYES:
        globe=bpy.data.objects[name]
        world=globe.matrix_world.copy()
        globe.parent=None
        globe.matrix_world=world
        globe['neutral_axis']=[0.,0.,1.]
    pbr=bpy.data.materials['Midolan_PBR']
    for ob in objects:
        ob.constraints.clear()
        ob.animation_data_clear()
        for mod in list(ob.modifiers):
            if mod.type!='ARMATURE':
                ob.modifiers.remove(mod)
        ob.data.materials.clear()
        ob.data.materials.append(pbr)
        ob.select_set(True)
    rig.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(dest/(base+'.glb')),use_selection=True,export_skins=True,
         export_format='GLB',export_yup=True,export_animations=False,export_extras=True,
         export_materials='EXPORT',export_cameras=False,export_lights=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op',choices=['study','baseline','deliver','paper'])
    parser.add_argument('dest',type=Path)
    parser.add_argument('version',nargs='?')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
    if args.op=='study':
        study(objects,args.dest.resolve())
    elif args.op=='baseline':
        baseline(args.dest.resolve())
    elif args.op=='paper':
        if not args.version:
            parser.error('paper needs midolan_plan.json')
        paper_views(args.dest.resolve(),Path(args.version))
    elif not args.version:
        parser.error('deliver needs a new version')
    else:
        deliver(objects,args.dest.resolve(),args.version)
