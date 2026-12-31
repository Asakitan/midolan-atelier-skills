"""Paint only the altered garment and skin islands of the existing atlas.

Physical shading inputs are evaluated in the new neutral pose. The old UV
address of each corner, including both sides of a cut, is never replaced
by the nearest vertex of a newly posed glove. All colours are stored sRGB.
"""
import numpy as np

import blouse14
import drape_dye14
import foot_fit14
import glove_dye14
import neck_dye14
from refit14 import vertices
from ruler14 import rise


def _blocks(ob, size, chart=None, *, whole=False):
    """Rasterize original loop UVs at 2x2 samples per pixel, in bounded blocks."""
    me = ob.data
    me.calc_loop_triangles()
    uv = np.array([p.uv[:] for p in me.uv_layers['UVMap'].data])*(2*size)
    xyz = vertices(ob)
    n = np.array([p.normal[:] for p in me.vertices])
    if chart is not None and len(chart)!=len(xyz):
        raise ValueError(f'{ob.name}: ribbons do not match the painting chart')
    block, count = [], 0
    for tri in me.loop_triangles:
        if not whole and ob.name=='Legs' and min(xyz[i,2] for i in tri.vertices)>=46.:
            continue
        corners = uv[list(tri.loops)]
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        start, q, r = corners
        a, b = q-start
        c, d = r-start
        det = a*d-b*c
        if det <= 0.:
            raise ValueError(f'{ob.name}: check the original UV at triangle {tri.index}')
        x, y = np.meshgrid(np.arange(x0,x1), np.arange(y0,y1))
        X, Y = x+.5-start[0], y+.5-start[1]
        t, s = (X*d-Y*c)/det, (Y*a-X*b)/det
        valid = (t>=0) & (s>=0) & (t+s<=1)
        if not valid.any():
            continue
        bary = np.column_stack((1-t[valid]-s[valid], t[valid], s[valid]))
        ids = np.array(tri.vertices[:])
        data = [xyz[ids],n[ids]]
        if chart is not None:
            data.append(chart[ids])
        if ob.name == 'Torso':
            # Distance in sewn meridians, front centre = 0 on either side.
            col = ids % 56
            data.append(np.minimum(col,56-col))
        if ob.name == 'Skirt':
            row, j = np.divmod(ids, 80)
            # Never interpolate the last pleat backwards across all 79 others.
            if np.ptp(j)>1:
                j[j==0] = 80
            data += [row, j/80.]
        pixel = (y[valid]//2)*size+x[valid]//2
        block.append(np.column_stack((pixel,bary @ np.column_stack(data))))
        count += len(pixel)
        if count >= 131072:
            yield np.vstack(block)
            block, count = [], 0
    if block:
        yield np.vstack(block)


def _apply(ob, pixels, size, brush, chart=None, *, whole=False):
    """Resolve only covered samples. Store compact sums for the clothing and neck."""
    reduced = []
    for samples in _blocks(ob, size, chart, whole=whole):
        ids = samples[:,0].astype(np.int32)
        original = pixels[ids,:3]
        points = samples[:,1:4]
        normals = samples[:,4:7]
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True), 1.e-9)
        result = brush(original, points, normals, *samples[:,7:].T)
        if not np.isfinite(result).all():
            raise ValueError(f'Non-finite paint on {ob.name}')
        index, which, count = np.unique(ids, return_inverse=True, return_counts=True)
        totals = [np.bincount(which, weights=plane) for plane in result.T]
        reduced.append(np.column_stack((index,count,*totals)))
    merged = np.vstack(reduced)
    ids, which = np.unique(merged[:,0].astype(np.int32), return_inverse=True)
    counts, *amounts = [np.bincount(which, weights=x) for x in merged[:,1:].T]
    rgb = np.rint(255.*np.clip(np.column_stack(amounts)/counts[:,None],0.,1.))
    delta = np.any(rgb!=np.rint(pixels[ids,:3]*255.), axis=1)
    pixels[ids,:3] = rgb/255.
    ob['retinted_texels'] = int(delta.sum())
    return ids, ids[delta]


def _bleed(pixels, size, occupied, edited):
    """Fill the six-texel fringe of the packed eight-texel atlas gutters."""
    inside = np.zeros(size*size, bool)
    inside[np.concatenate(occupied)] = True
    front = np.concatenate(edited)
    for _ in range(6):
        edge = []
        for step in (-1,1,-size,size):
            neighbor = front+step
            mask = (neighbor>=0) & (neighbor<size*size)
            if abs(step)==1:
                mask &= front//size == neighbor//size
            src, dst = front[mask], neighbor[mask]
            new = ~inside[dst]
            dst = dst[new]
            pixels[dst,:3] = pixels[src[new],:3]
            inside[dst] = True
            edge.append(dst)
        front = np.concatenate(edge)


def blouse(rgb, points, normals, j):
    """White linen sweeps from the centre ruffle around the side of the shirt.

    Ignore the black limit formerly drawn at meridian 12. The dark wool
    backing now starts behind the turning contour, under the sleeve.
    """
    x,y,z = points.T
    edge = blouse14.linen_edge(z)
    turn = rise(j,10.,edge)
    key = normals @ np.array([-.235,-.813,.533])
    shade = .16+.42*rise(key,.65,-.18)+.17*turn
    # Casts under the cape and at the tucked-in waist, not a black side strip.
    shade += .26*rise(z,618.,639.) + .23*rise(z,593.,581.)
    shade += .12*np.exp(-((j-15.3)/1.75)**2)
    linen = [255.,253.,252.]-np.minimum(shade,1.)[:,None]*[47.,64.,43.]
    linen += np.exp(-((j-12.1)/1.4)**2)[:,None]*[7.,8.,5.]
    lap = (rise(j,8.8,10.9)*(1.-rise(j,edge-.11,edge+.15)))[:,None]
    return rgb*(1.-lap)+lap*(linen/255.)


def _bangs15(rgb, points, normals, s, v, h, key):
    """Do not carry a duplicate brow from old v012 atlases into v015.

    Re-evaluate the original silver undercoat only under its old footprint
    (0.88 nib + 0.49 feather + 2 units of resolve margin in the head chart).
    The current flat edition has its own full-island hair paint.
    """
    import filament
    import hair_dye15
    from complexion import BROW_LINE
    from master import M
    from proportions import STANDING
    from ruler14 import inverse
    q = STANDING.local(inverse(points))
    x, y = BROW_LINE[:, :2].T
    a = np.abs(q[:, 0])
    band = ((a > x[0]-2.) & (a < x[-1]+2.) & (q[:, 2] > 96.)
            & (np.abs(q[:, 1]-np.interp(a, x, y)) < 3.37))
    if band.any():
        u = np.where(h[band] < 0., 1.-.5*s[band], .5*s[band])
        rgb = rgb.copy()
        silver = np.empty_like(rgb[band])
        filament.PAINT['Bangs'](silver, 'hair', *M.sheet(q[band]).T, u, v[band])
        rgb[band] = silver
    return hair_dye15.shade('Bangs', rgb, points, normals, s, v, h, key)


def paint(scene, plan, pixels):
    size = 4096
    if pixels.shape!=(size*size,4):
        raise ValueError('The refit expects a single standing 4096-square atlas')
    axes = np.array(plan['finger_axes'])
    def hands(rgb, p, n):
        return glove_dye14.shade(rgb, p, n, axes)
    def dress(rgb, p, n, row, u):
        return drape_dye14.shade(rgb, p, n, row, u, plan['hem_edge_ring'])
    occupied, edited = [], []
    brushes = dict(Torso=blouse, Neck=neck_dye14.shade, Skirt=dress,
                   Hands=hands, Legs=foot_fit14.wash)
    charts = {}
    if plan.get('kinetic_version')==15:
        from functools import partial
        import couture_ink15, hair_dye15, yoke_fit15
        def linen(rgb,p,n,j):
            return couture_ink15.shade('Torso',blouse(rgb,p,n,j),p,n)
        brushes.update(Torso=linen, Neck=partial(yoke_fit15.shade,'Neck'))
        for key in ('Placket','Collar','Jabot','Cuffs','Sleeves'):
            brushes[key]=partial(couture_ink15.shade,key)
        for key in ('HairBack','HairFront','HairShell','HairSilk'):
            brushes[key]=partial(hair_dye15.shade,key)
        brushes['Bangs']=_bangs15
        charts={key:hair_dye15.chart(key) for key in ('HairBack','HairFront','Bangs')}
    whole=plan.get('atelier_edition')==16
    if whole:
        import surface16
        brushes,charts=surface16.separate(brushes,charts)
        surface16.ink_columns(scene.objects['HairBack'], charts['HairBack'])
    for key, brush in brushes.items():
        ids, changed = _apply(scene.objects[key],pixels,size,brush,charts.get(key),whole=whole)
        occupied.append(ids)
        edited.append(changed)
        print('LOCAL DYE',key,len(changed),'of',len(ids),'covered pixels',flush=True)
    _bleed(pixels,size,occupied,edited)
