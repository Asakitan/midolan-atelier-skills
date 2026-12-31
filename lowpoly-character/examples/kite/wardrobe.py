"""Kite-only silhouette, locks, insignia and colour blocking, in the design's U."""
import numpy as np
from charbuild.locks import sweep_lock
from charfit.volumes import loft


def close(rings):
    """Quad latitudes; two fan caps with explicit poles."""
    n,m,_=rings.shape
    a=np.arange((n-1)*m).reshape(n-1,m)
    b=np.roll(a,-1,axis=1)
    faces=list(np.stack((a,b,b+m,a+m),-1).reshape(-1,4))
    last=(n-1)*m
    for i in range(m):
        j=(i+1)%m
        faces.append([n*m,j,i])
        faces.append([n*m+1,last+i,last+j])
    return np.vstack((rings.reshape(-1,3),rings[0].mean(0),rings[-1].mean(0))),faces


def volume(sections):
    return close(loft(sections,48,subdivisions=2)[0])


def bead(center, radii, sides=20):
    t=np.linspace(-1.5,1.5,14)
    c=np.arange(sides)*2*np.pi/sides
    v=np.cos(t)[:,None]*np.sin(c)
    y=np.sin(t)[:,None]*np.ones_like(c)
    z=np.cos(t)[:,None]*np.cos(c)
    return close(center+radii*np.stack((v,y,z),axis=-1))


def lock(name, material, path, widths, thickness, across=(1.,0.,0.)):
    mesh=sweep_lock(path,widths,thickness,across,sides=12,samples=24)
    if not mesh['diagnostics']['ok']:
        flags={k:mesh['diagnostics'][k] for k in
               ('tight_stations','reversed_rails','twist_spans','degenerate_faces','flipped_faces')}
        raise ValueError(f"{name}: check curvature or sampling: {flags}")
    return name,'Head',material,(mesh['vertices'],mesh['faces'])



def pinna(side):
    """A tapered helical return and a shallow bowl, tucked into the side hair."""
    a=np.arange(32)*np.pi/16
    normal=np.array([.921*side,0.,.390])
    along=np.array([.39,0.,-.921*side])
    center=np.array([side*61.,-10.4,7.2])
    v=np.cos(a)
    h=np.sin(a)
    contour=(8.15*h*(1.-.27*v))[:,None]*along
    contour[:,1]-=13.8*v
    contour[:,2]+=3.1*v+.8*v**2
    rows=[]
    # Insertion sits inside the temple; the free rim is laid forward at
    # the helix. The tiny lobule has no detached oval or black perimeter.
    for s,z in ((.49,-.4),(.88,7.4),(1.,11.7),(.95,15.2),(.76,15.9),
                (.68,14.4),(.64,12.7),(.39,11.85),(.18,11.95)):
        depth=z-s*(2.8*v+.76*h*side)
        rows.append(center+depth[:,None]*normal+s*contour)
    mesh=close(np.asarray(rows))
    tones=['skin']*(5*32)+['neck_shadow']*32+['blush']*(2*32)
    tones+=['blush']*(len(mesh[1])-len(tones))
    return tones,mesh


def shapes(plan):
    from bob import bob
    from fringe import fringe
    from tailor import tailor
    if plan['design'].get('calibration'):
        from uniform import outfit
        yield from outfit(plan,close,bead)
    else:
        yield from tailor(plan,close,volume,bead)
    for s,key in ((-1,'R'),(1,'L')):
        if plan['design'].get('calibration'):
            tone,mesh=pinna(s)
            yield 'Ear.'+key,'Head',tone,mesh
        else:
            yield 'Ear.'+key,'Head','skin',bead([s*73,-11,5],[9,17,8])
    yield from bob(plan,lock,close)
    yield from fringe(plan,lock)


def comb_uv(vertices,faces,*,cap):
    """Kite's equal-count crown or swept strip, with two separate pole fans."""
    sides=80 if cap else 12
    rows=(len(vertices)-2)//sides
    v=np.linspace(.055,.945,rows)
    if cap:
        # The first half goes down the under-shell, the second up the outside.
        v=np.r_[np.linspace(.015,.08,rows//2),np.linspace(.105,.984,rows//2)]
    tex=[]
    for face in faces:
        a=np.asarray(face)
        pole=a>=len(vertices)-2
        u0=a[~pole]%sides/sides
        if np.ptp(u0)>.5:
            u0[u0<.5]+=1.
        uv=np.empty((len(face),2))
        uv[~pole,0]=u0
        uv[~pole,1]=v[a[~pole]//sides]
        if np.any(pole):
            uv[pole,0]=u0.mean()
            uv[pole,1]=float(uv[~pole,1].mean()>.5)
        tex.append(uv)
    return tex


def comb_art(key,grid,rgb):
    """Separate the shadow edge from pen accents on the lock's own chart."""
    u,v=grid
    if key=='cap':
        a=2*np.pi*u
        zone=np.sin(7*a+.65*np.sin(a*3)+.65*v)
        value=1.-.021*(zone<-.65)-.085*(v<.36)-.088*(v<.09)
        return np.clip(rgb('hair')*value[...,None],0.,1.)
    x=abs(4*u-2.)-1.
    # A broad flat crown, a different return and a single cast wedge.
    phase={'hair':.2,'hair_dark':1.6,'hair_light':-.57,'wing':.98,'bob':-.94}[key]
    pale=rgb('hair' if key in ('wing','bob') else key)
    flip=-1. if key in ('wing','hair_light') else 1.
    field=x*flip
    rear=np.where(u>.5,-1.,1.)
    fold=.68+.094*np.sin(v*6.+phase)+.55*(.25-v)
    edge=.92-.2*v+.064*np.cos(4.*v+.65)
    shade=.074*(field*rear>fold)+.038*(field*rear>edge)
    shade+=.035*(field*rear<-.85)+.037*(v<.16)
    base=pale*(1.-shade[...,None])
    # Thin, off-centre strokes release under pressure. Do not draw parallel
    # grooves all the way to the point or a bright rail along every spine.
    def sweep(a,b,path,width,opacity):
        t=np.clip((v-a)/(b-a),0.,1.)
        weight=(4.*t*(1.-t))**.82
        band=np.clip(.5+(width*weight-abs(field-path))/.009,0.,1.)
        return (opacity*np.minimum(1.,weight*3.)*band)[...,None]
    arc=-.61+.59*v+.055*np.cos(7.2*v+phase)
    mark=sweep(.27+.08*phase,.79+.085*phase,arc,.012 if key=='bob' else .017,.88)
    if key in ('wing','bob'):
        mark+=sweep(.54,.954,.39+.17*np.cos(7.*v+phase),.010,.58)
    base+=mark*(rgb('ink_hair')-base)
    # A small, quiet broken patch of light rather than a glossy cylinder.
    glint=np.maximum(0.,1.-abs(field-.22-.041*np.sin(v*10.+phase))/.255)
    light=.018*(glint>0.)*(abs(v-.43+.078*phase-.052*field)<.032*glint)
    return np.clip(base+light[...,None],0.,1.)
