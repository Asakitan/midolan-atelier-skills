"""Orthographic camera and gaze poses, in real Blender coordinates."""
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from lowpoly import SCALE
from master import M, frame
from orbits import EYES
from stature import STANDING, lens_frame

# Right/down/forward (drawing) -> right/back/up (Blender).
AXES = np.array([[1,0,0],[0,0,-1],[0,-1,0]],float)


def camera(pose, *, full=False, width=282., center=702., offset=0., pixels=1024,
           region=None):
    scene = bpy.context.scene
    cam = bpy.data.objects.get('AtelierCamera')
    if cam is None:
        cam = bpy.data.objects.new('AtelierCamera',bpy.data.cameras.new('Orthographic'))
        scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = 'ORTHO'
    cam.data.clip_start = .01
    cam.data.clip_end = 50
    rot = frame(M.band(*pose))
    right, down, normal = (AXES @ rot.T).T
    img = np.column_stack((right,-down,normal))
    if region is not None:
        # Isotropic studio close-up, directly in the final standing coordinates.
        target,w,h=region
        origin=np.array(target,dtype=float)
    elif full:
        origin = np.array([0.,34.,416.])
        w,h = 480.,890.
    else:
        # Width, centre and offset are defined on the shared drawing block.
        # Use the calibration saved in the actual scene, including older poses.
        origin, factor = lens_frame(bpy.data.objects['Head'])
        origin += factor * (right*offset+down*(M.sheet([0.,0.,0.])[2]-center))
        w = h = width*factor
    mid = origin * SCALE
    cam.matrix_world = Matrix.Translation(Vector(mid+normal*6.)) @ Matrix(img).to_4x4()
    cam.data.ortho_scale = max(w,h)*SCALE
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = round(pixels*w/h)
    scene.render.resolution_y = pixels
    return cam


def aim(pose, mode='rest'):
    """Rotate the two painted globes about their centres; never move the lids."""
    rotation = frame(M.band(*pose))
    for side,name in zip((-1,1),EYES):
        obj=bpy.data.objects.get(name)
        if obj is None:
            continue
        target = None if mode in ('camera','rest') else mode
        c,p,n,u,v = M.mounted(side,rotation,target=target,rest=mode=='rest')
        local = AXES @ rotation.T @ np.column_stack([u,-n,-v])
        obj.rotation_euler=Matrix(local).to_euler()
        predicted = np.array(obj.location)/SCALE + local[:,1]*(-STANDING.arm*STANDING.k)
        error = np.linalg.norm(STANDING.local(predicted) @ rotation.T - p)
        if error>1.e-3:
            raise ArithmeticError(f'{name}: pivot error {error}')


def settings(studio=False, final=False):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH' if studio else 'BLENDER_EEVEE'
    scene.view_settings.view_transform = 'Standard'
    scene.render.film_transparent=True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    scene.render.image_settings.color_depth='8'
    if studio:
        shading=scene.display.shading
        shading.light='STUDIO'
        shading.color_type='MATERIAL'
        shading.show_cavity=True
        shading.show_object_outline=False
        shading.show_shadows=False
    else:
        scene.eevee.taa_render_samples=36 if final else 12
    scene.render.use_file_extension=True


def shot(folder, name, pose=(0,0,0), *, gaze='rest', **options):
    folder=Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    camera(pose,**options)
    aim(pose,gaze)
    bpy.context.scene.render.filepath=str(folder/(name+'.png'))
    bpy.ops.render.render(write_still=True)


def grey(objects, folder):
    for ob in objects:
        for mat in ob.data.materials:
            grey = {'black': .21,'white':.94,'skin':.64,'ear':.45,'trim':.09}.get(mat.name,.5)
            mat.diffuse_color=(grey,grey,grey,1.)
    settings(studio=True)
    shot(folder,'clay-front',width=244,pixels=840)
    shot(folder,'clay-study',(-22,-9,0),width=244,pixels=840,gaze='camera')
    shot(folder,'clay-oblique',(45,11,-5),width=244,pixels=840)
    shot(folder,'clay-side',(-90,0,0),width=244,pixels=840,offset=4.)
