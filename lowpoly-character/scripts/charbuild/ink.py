"""Editable, unlit cel artwork and fixed-width contour cages in object units.

Only flat_material needs bpy. A static hull may share a rigid carrier, not a
deforming socket. Exclude the changing interior or propagate its actual rig.
"""
import numpy as np


def flat_material(name, srgb, texture=None, *, cull=False, opacity=1.):
    """Color -> Surface. No glossy lobe; bake any designed shadow into the chart."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = cull
    x = np.asarray(srgb, float)
    if x.shape!=(3,) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("Use a single sRGB swatch in [0,1]")
    mat.diffuse_color=(*np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4),1.)
    tree=mat.node_tree
    tree.nodes.clear()
    output=tree.nodes.new('ShaderNodeOutputMaterial')
    output.location=(220,120)
    if texture is None:
        node=tree.nodes.new('ShaderNodeRGB')
        node.outputs[0].default_value=mat.diffuse_color
    else:
        coords=tree.nodes.new('ShaderNodeTexCoord')
        coords.location=(-680,120)
        space=tree.nodes.new('ShaderNodeMapping')
        space.location=(-460,120)
        node=tree.nodes.new('ShaderNodeTexImage')
        node.extension='EXTEND'
        node.image=texture
        tree.links.new(coords.outputs['UV'],space.inputs['Vector'])
        tree.links.new(space.outputs['Vector'],node.inputs['Vector'])
    node.location=(-140,120)
    node.label='Cel / '+name
    if not 0.<opacity<=1.:
        raise ValueError("Use a positive opacity at most one")
    if opacity<1.:
        # One clear shell only. Its depth test stays enabled. Never put the
        # pupil, iris, brows or their masks on this transparent material.
        mat.surface_render_method='BLENDED'
        mat.diffuse_color[3]=opacity
        mix=tree.nodes.new('ShaderNodeMixShader')
        clear=tree.nodes.new('ShaderNodeBsdfTransparent')
        clear.location=(0,390)
        mix.location=(220,120)
        output.location=(470,120)
        mix.inputs[0].default_value=opacity
        tree.links.new(clear.outputs[0],mix.inputs[1])
        tree.links.new(node.outputs[0],mix.inputs[2])
        node=mix
    tree.links.new(node.outputs[0],output.inputs['Surface'])
    return mat


def silhouette(vertices, faces, normals, width, pressure=1.):
    """Return offset points, reverse winding and source indices for weights/UVs.

    Input normals must refer to the unsplit cage, before UV or shading splits.
    Faces entirely in a zero-pressure region are dropped. Use an opaque material
    with backface culling. The original must occlude the expanded back surface.
    """
    p,n=np.asarray(vertices,float),np.asarray(normals,float)
    f=[np.asarray(row) for row in faces]
    w=np.broadcast_to(np.asarray(pressure,float),(len(p),))
    if (p.ndim!=2 or p.shape[1]!=3 or p.shape!=n.shape or
            not all(np.isfinite(a).all() for a in (p,n,w,width)) or
            width<=0 or w.min()<0 or w.max()>1):
        raise ValueError("Check positions, unit normals, positive width and pressure [0,1]")
    if not f or any(row.ndim!=1 or row.dtype.kind not in 'iu' or len(row)<3
                    or row.min()<0 or row.max()>=len(p) for row in f):
        raise ValueError("Expected indexed faces")
    length=np.linalg.norm(n,axis=1)
    if np.any((length==0) & (w>0)):
        raise ValueError("Supply a nonzero normal on each active vertex")
    offset=(width*w/np.where(length>0,length,1.))[:,None]*n
    selected=[i for i,row in enumerate(f) if np.any(w[row]>0)]
    if not selected:
        raise ValueError("No active outline")
    used=np.unique(np.concatenate([f[i] for i in selected]))
    remap=np.full(len(p),-1)
    remap[used]=np.arange(len(used))
    return (p+offset)[used], [remap[f[i][::-1]] for i in selected], used, selected


def contact_field(receiver, occluders, box, directions, *, pitch, reach):
    """Head-locked, orthographic skin cast; Blender's geometry kernel only.

    Inputs are (vertices, faces) pairs in the same +Z front frame, an XY
    receiver rectangle [xmin,ymin,xmax,ymax], surface-to-light vectors, sample
    step and cutoff distance (all lengths in design units). The returned
    sampler uses the *actual* foremost receiver at each XY, not a flat decal.
    Supply only the intended skin and separate occluder triangles. Do not use
    the front field on the back chart or on parts with independent motion.
    """
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    light=np.asarray(directions,float)
    if (not np.isfinite([pitch,reach,*box]).all() or min(pitch,reach)<=0 or
            light.ndim!=2 or light.shape[1]!=3 or not len(light) or
            not np.isfinite(light).all() or np.any(light[:,2]<=0)):
        raise ValueError("Check samples in U and front-facing source directions")
    sky=[Vector(q).normalized() for q in light]
    x0,y0,x1,y1=box
    if x0>=x1 or y0>=y1:
        raise ValueError('The receiver window is empty')
    v,f=receiver
    body=BVHTree.FromPolygons(v,f)
    pts,tri=[],[]
    for p,g in occluders:
        tri.extend(np.asarray(r)+len(pts) for r in g)
        pts.extend(p)
    if not tri:
        raise ValueError("Supply at least one occluding surface")
    foreground=BVHTree.FromPolygons(pts,tri)
    nx,ny=np.ceil(np.array([x1-x0,y1-y0])/pitch).astype(int)+1
    field=np.zeros((ny,nx))
    start=float(np.max(np.asarray(v)[:,2]))+pitch
    down=Vector((0.,0.,-1.))
    for j in range(ny):
        for i in range(nx):
            hit=body.ray_cast((x0+i*pitch,y0+j*pitch,start),down)[0]
            if hit is None:
                continue
            for direction in sky:
                d=foreground.ray_cast(hit,direction,reach)[3]
                if d is not None:
                    t=max(0.,(d/reach-.48)/.52)
                    field[j,i]+=1.-t*t*(3.-2.*t)
    field/=len(sky)

    def sample(x,y):
        x,y=np.broadcast_arrays(x,y)
        a=np.clip((x-x0)/pitch,0,nx-1.)
        b=np.clip((y-y0)/pitch,0,ny-1.)
        i=np.minimum(a.astype(int),nx-2)
        j=np.minimum(b.astype(int),ny-2)
        f,g=a-i,b-j
        value=((1.-g)*((1.-f)*field[j,i]+f*field[j,i+1])+
               g*((1.-f)*field[j+1,i]+f*field[j+1,i+1]))
        return np.where((x>=x0)&(x<=x1)&(y>=y0)&(y<=y1),value,0.)
    return sample
