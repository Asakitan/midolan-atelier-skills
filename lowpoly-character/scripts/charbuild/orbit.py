"""Editable globe and socket geometry. Arrays in a right-handed Y-up head frame."""
import numpy as np


def globe(radius, iris, pupil, *, sides=48, divisions=32):
    """One closed globe at the origin. +Z is its paint axis.

    Return vertices, triangles/quads and face-corner UVs (V rises north).
    The pupil and iris boundaries are full latitude rings, not overlay meshes.
    """
    if (not 0 < pupil < iris < radius or not np.isfinite(radius)
            or not isinstance(sides,int) or not isinstance(divisions,int)
            or sides < 4 or divisions < 4):
        raise ValueError("Need 0 < pupil < iris < radius and at least four sides/intervals")
    edges = np.array([0., np.arcsin(pupil/radius), np.arcsin(iris/radius), np.pi])
    polar = np.concatenate([np.linspace(a,b,int(np.ceil(divisions*(b-a)/np.pi))+1)[:-1]
                            for a,b in zip(edges,edges[1:])])[1:]
    az = np.arange(sides)*2.*np.pi/sides
    circle = np.column_stack((np.cos(az),np.sin(az)))
    xy = np.sin(polar)[:,None,None]*circle
    z = np.broadcast_to(np.cos(polar)[:,None,None],xy.shape[:2]+(1,))
    rows = np.dstack((xy,z)).reshape(-1,3)
    verts = radius*np.vstack(([0.,0.,1.], rows, [0.,0.,-1.]))
    rings = np.arange(1,1+len(rows)).reshape(-1,sides)
    faces, uv = [], []
    for j in range(sides):
        k = (j+1)%sides
        a, b = j/sides, (j+1)/sides
        v = 1-polar/np.pi
        faces.append([0, rings[0,j], rings[0,k]])
        uv.append([((a+b)/2,1.), (a,v[0]), (b,v[0])])
        for i in range(len(polar)-1):
            faces.append([rings[i,j], rings[i+1,j], rings[i+1,k], rings[i,k]])
            uv.append([(a,v[i]), (a,v[i+1]), (b,v[i+1]), (b,v[i])])
        faces.append([rings[-1,j],len(verts)-1,rings[-1,k]])
        uv.append([(a,v[-1]), ((a+b)/2,0.), (b,v[-1])])
    return verts, faces, uv


def cornea(vertices, faces, uv, radius, iris, thickness):
    """Outer surface over the pigment cap, using a globe() latitude exactly.

    Keep the pigment as the inner surface; do not add a second coincident
    inner mesh. The two patches meet at the limbus. Thickness is the designed
    axial height in U, *not* the rise of the spherical pigment above its chord.
    See checks on the actual triangulation before treating it as a clearance.
    """
    p=np.asarray(vertices,float)
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite([radius,iris,thickness]).all()
            or not 0.<thickness<iris<radius or len(faces)!=len(uv)
            or not np.allclose(np.linalg.norm(p,axis=1),radius,atol=1.e-9*radius,rtol=1.e-9)):
        raise ValueError("Use a globe in its own frame and 0 < thickness < iris < radius")
    z0=np.sqrt(radius**2-iris**2)
    edge=abs(p[:,2]-z0)<1.e-9*radius
    if edge.sum()<4:
        raise ValueError("Supply the exact iris latitude")
    inside=(p[:,2]>=z0)|edge
    source=[i for i,f in enumerate(faces) if np.all(inside[f])]
    used=np.flatnonzero(inside)
    remap=np.full(len(p),-1)
    remap[used]=np.arange(len(used))
    q=p[used].copy()
    t=np.clip((q[:,2]-z0)/(radius-z0),0.,1.)
    height=thickness*t*t
    height[edge[used]]=0.
    q*=1.+height[:,None]/radius
    return q,[remap[faces[i]] for i in source],[uv[i] for i in source]


def socket(keys, boundary, center, radius, surface_z, *, side, guard, rows=8, pin=None, fan=None):
    """Connect corresponding upper/lower rim keys to an existing anterior face loop.

    keys=(K,2,N,3) from lidfit.blink_keys; boundary=(2*N-2,3) from inner
    along the upper edge, then back along lower, sharing both corners.
    surface_z(x,y) gives uncut skin depth in head space. Returns
    (K,rows+1,2*N-2,3) samples and local quad indices. Reuse the original
    vertex IDs for the outer row. pin=(start,stop) fades lid displacement
    along the radial rows to protect nearby marks. Both ends may also be
    vectors of one scalar per loop station. fan=(2*N-2,2) or (K,2*N-2,2) supplies an XY
    change in the outgoing derivative at t=0, with zero change in both
    endpoint positions and final tangent. XY chart, not a CSG cutter.
    """
    data, outer, c = (np.asarray(a,float) for a in (keys,boundary,center))
    if (data.ndim!=4 or data.shape[1]!=2 or data.shape[2]<3 or data.shape[3]!=3
            or len(data)<1 or outer.shape!=(2*data.shape[2]-2,3) or c.shape!=(3,)
            or side not in (-1,1) or not isinstance(rows,int) or rows<2
            or not all(np.isfinite(a).all() for a in (data,outer,c,[radius,guard]))
            or radius<=0 or guard<0):
        raise ValueError("Check rim, matching boundary, sphere, side and row count")
    if np.max(abs(data[:,0,[0,-1]]-data[:,1,[0,-1]]))>1.e-8*radius:
        raise ValueError("Upper and lower corners must agree at every key")
    loop = np.concatenate((data[:,0],data[:,1,-2:0:-1]),1)
    t = np.linspace(0.,1.,rows+1)[None,:,None,None]
    anchor = loop[:,None]
    if pin is not None:
        start,stop=[np.broadcast_to(np.asarray(value,float),(len(outer),))[None,None,:,None]
                    for value in pin]
        if not np.all((start>=0)&(stop>start)&(stop<=1)):
            raise ValueError("Use 0 <= start < stop <= 1 for motion support")
        q = np.clip((t-start)/(stop-start),0.,1.)
        anchor = anchor + q*q*(3.-2.*q)*(anchor[:1]-anchor)
    field = anchor+t*(outer-anchor)
    if fan is not None:
        fan=np.asarray(fan,float)
        if fan.shape not in ((len(outer),2),(len(data),len(outer),2)) or not np.isfinite(fan).all():
            raise ValueError('Expected one finite XY derivative change per ring vertex')
        field[...,:2]+=t*(1.-t)**2*fan.reshape(-1,1,len(outer),2)
    x,y,z = np.moveaxis(field,-1,0)
    base = np.broadcast_to(surface_z(x,y), z.shape)
    # Lift the socket lip first; make the offset die at the face boundary.
    depth = base + (z[:,:1]-base[:,:1])*(1.-t[...,0])**2
    cap = (radius+guard)**2-(x-c[0])**2-(y-c[1])**2
    floor = c[2]+np.sqrt(np.maximum(0.,cap))
    z[...] = np.where(cap>=0.,np.maximum(depth,floor),depth)
    field[:,0], field[:,-1] = loop,outer
    if not np.isfinite(field).all():
        raise ValueError("Non-finite bridge; check the surface domain")
    if np.min(np.linalg.norm(field-c,axis=-1)) < radius+guard-1.e-8*radius:
        raise ValueError("Rim or face violates vertex clearance")
    m = len(outer)
    j = np.arange(rows*m).reshape(rows,m)
    k = np.roll(j,-1,axis=1)
    quads = np.stack((j,k,k+m,j+m),-1).reshape(-1,4)
    if side < 0:
        quads = quads[:,[0,3,2,1]]
    return field, quads


def triangles(faces):
    """Freeze fan diagonals for convex faces. Exporters may choose other diagonals."""
    return np.asarray([(face[0],face[i],face[i+1]) for face in faces
                       for i in range(1,len(face)-1)],int)


def cup(keys, center, radius, *, side, axis, clearance, directions, layers=6, tail=12, recession=2.):
    """Return a recessed socket's *inside* wall behind a matching aperture loop.

    Pass the same keys and side as socket(). axis is the fixed aperture normal,
    not an animated look direction. directions is one neutral 3D tangential
    direction per boundary station, in the loop's cyclic order. The returned
    field (K,V,3) shares the first ring with socket(). Reuse the seam indices,
    not overlapping geometry. A positive vertex clearance alone is insufficient:
    check the final faces and the interpolation chords. recession is the
    exponent of remaining distance to the seat (>=1). A lowered seam may
    need a more radial first return; check that it stays behind the upper
    lid, not just that it clears the sphere.
    """
    a=np.asarray(keys,float)
    c,n,d=(np.asarray(x,float) for x in (center,axis,directions))
    if (a.ndim!=4 or a.shape[1]!=2 or a.shape[2]<3 or a.shape[-1]!=3
            or n.shape!=(3,) or c.shape!=(3,) or d.shape!=(2*a.shape[2]-2,3)
            or not all(np.isfinite(q).all() for q in (a,c,n,d,[radius,clearance]))
            or np.linalg.norm(n)==0 or side not in (-1,1)
            or radius<=0 or clearance<=0 or min(tail,layers)<3 or not np.isfinite(recession) or recession<1.):
        raise ValueError("Check eyelid keys, axis, supports and seat")
    n=n/np.linalg.norm(n)
    d=d-(d@n)[:,None]*n
    if np.any(np.linalg.norm(d,axis=1)<1.e-10):
        raise ValueError("Cup rail parallel to axis")
    d/=np.linalg.norm(d,axis=1)[:,None]
    if np.any((np.cross(d,np.roll(d,-1,axis=0))@n)*side>=0.):
        raise ValueError("Station directions must wind once round the opening")
    loop=np.concatenate((a[:,0],a[:,1,-2:0:-1]),axis=1)
    dist=np.linalg.norm(loop-c,axis=2)
    seat=radius+clearance
    if dist.min() < seat or np.min((loop-c)@n)<=0:
        raise ValueError("Aperture must be on the anterior side, outside the seat")
    # Take the rim to an equatorial ring, gently rolling back into the socket.
    # Carry the corners on the same angular rails; recomputing azimuth from
    # the moving lips would swap rails as the eye closes across the centre.
    entry=(loop-c)/dist[...,None]
    rings=[loop]
    for t in np.linspace(0.,1.,layers+1)[1:]:
        ray=(1.-t)*entry+t*d
        ray/=np.linalg.norm(ray,axis=2,keepdims=True)
        length=seat+(dist-seat)*(1.-t)**recession
        rings.append(c+length[...,None]*ray)
    for t in np.linspace(0.,np.pi/2,tail+1)[1:-1]:
        q=c+seat*(d*np.cos(t)-n*np.sin(t))
        rings.append(np.broadcast_to(q,loop.shape))
    pole=np.broadcast_to(c-seat*n,(len(a),1,3))
    vertices=np.concatenate([*rings,pole],axis=1)
    count=len(d)
    base=np.arange((len(rings)-1)*count).reshape(-1,count)
    following=np.roll(base,-1,axis=1)
    quads=np.stack((base,base+count,following+count,following),-1).reshape(-1,4)
    e=len(rings)*count
    below=np.arange(e-count,e)
    fan=np.column_stack((below,np.full(count,e),np.roll(below,-1)))
    if side<0:
        quads,fan=quads[:,[0,3,2,1]],fan[:,[0,2,1]]
    return vertices,quads,fan


def pupil_bed(points,radius,iris,relief):
    """Keep the entire spherical shell to the limbus and remap its cap only.

    The chart and the closed mesh's connectivity are unchanged. Points are
    already local to the +Z paint axis. Apply this *before* mounting/posing
    and to both the opaque vertices and their transparent cap, not the socket.
    A positive convex rise is required. Never use this to fix protruding eyes.
    """
    L=np.sqrt(radius**2-iris**2)
    if not 0.<iris<radius or not 0.<relief<=radius-L:
        raise ValueError('A positive relief within the original spherical cap is required')
    p=np.array(points,dtype=float,copy=True)
    select=p[:,2]>=L
    t=p[select,2]-L
    p[select,2]=L+t*relief/(radius-L)
    return p
