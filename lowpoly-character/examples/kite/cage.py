"""Kite's chosen proportions and edge routing. NOT a generic face template.

Keep the sockets inside their two rectangular chart windows, or redesign
the windows. Both corners are shared; opposite lips meet without welding.
"""
import numpy as np

from charfit.marks import unpack
from charfit.volumes import loft, measure_sections, orbital_support
from charbuild.lidfit import blink_keys
from charbuild.orbit import socket, cup


def head(plan, sides=144, *, layout=None):
    rings, quads = loft(plan['design']['head_sections'],sides,subdivisions=3)
    y0, _, split, width, front, _ = measure_sections(rings).T
    height = y0[-1]-y0[0]

    is_cut=all(r.get('mode')=='recess' for r in plan['eyes'].values())
    uv_override={}

    from kite_lines import relief
    def nose(x,y):
        return relief(x,y,plan['design'].get('calibration'))

    def skin(x,y):
        w = np.interp(y,y0,.5*width)
        # Keep an immutable neutral profile. The nose is a local displacement,
        # never the forward radius for a whole latitude.
        high = np.interp(y,y0,split+front)
        z = high-np.interp(y,y0,front)*(1.-np.sqrt(np.maximum(0.,1.-(x/w)**2)))
        if 'brow_plane' in plan['design']:
            z+=np.interp(y,y0,front)*orbital_support(x/w,y,**plan['design']['brow_plane'])
        return z+nose(x,y)

    x,y,z = rings.transpose(2,0,1)
    z[:,:sides//4] += nose(x[:,:sides//4],y[:,:sides//4])
    z[:,-sides//4:] += nose(x[:,-sides//4:],y[:,-sides//4:])
    if 'brow_plane' in plan['design']:
        delta=orbital_support(x/(.5*width[:,None]),y,**plan['design']['brow_plane'])
        z+=front[:,None]*delta*(np.cos(np.arange(sides)*2*np.pi/sides)>1e-8)
    if 'ridge_field' in plan['design']:
        # The unposed drawing uses eye row 0 and the last inferior ring
        # as the chin station. Neither side profile nor sockets are re-cut.
        from charfit.ridges import shift
        spec=plan['design']['ridge_field']
        if spec['cheek']['band'][0]<-29./y0[0] or spec['jaw']['band'][0]<=0.:
            raise ValueError('Keep the measured orbital windows clear')
        rings=shift(rings,y0/y0[0],**spec)
    if 'cheek_revision' in plan['design']:
        # Deliberately separate from the fixed-front ridge study. Do this
        # after setting the original heights/depths, before the orbital cut.
        from charfit.ridges import cheek_band
        spec=plan['design']['cheek_revision']
        moved=cheek_band(rings,profile=np.c_[y0,.5*width],**spec)
        # Until the bottom cut is passed, only the skin *beyond* both
        # orbital windows may change. Keep even their boundary vertices.
        lock=(y0[:,None]>=-29.) & (np.abs((np.arange(sides)+sides//2)%sides-sides//2)<=26)
        if np.any(moved[lock]!=rings[lock]) or np.any(moved[y0>=0.]!=rings[y0>=0.]):
            raise ValueError('Keep the entire socket chart and forehead fixed')
        rings=moved
    points = [rings.reshape(-1,3)]
    ang = [np.tile(np.arange(sides)*2*np.pi/sides,len(rings))]
    # These chart limits are measured on Kite's cage, not on another head.
    if sides!=144:
        raise ValueError("Change the socket windows before retessellating this example")
    i0, im, i1 = [int(np.flatnonzero(y0==y)[0]) for y in (-29.,0.,32.)]
    j0,j1 = 3,26
    mask = np.ones((len(y0)-1,sides),bool)
    mask[i0:i1,j0:j1] = False
    mask[i0:i1,-j1:-j0] = False
    # Resolve the bridge and the small reflected lip on their own rail.
    # The two transition fans keep every vertex of the orbital cut intact.
    mask[i0:im,:j0]=False
    mask[i0:im,-j0:]=False
    faces = list(quads[mask.ravel()])
    for i in range(i0,im):
        cols=np.arange(-j0,j0+1)
        bottom=sides*i+cols%sides
        top=bottom+sides
        idx=[bottom]
        for t in (1./3.,2./3.):
            p=(1.-t)*points[0][bottom[1:-1]]+t*points[0][top[1:-1]]
            p[:,2]=skin(p[:,0],p[:,1])
            start=sum(map(len,points))
            idx.append(np.r_[bottom[0] if t<.5 else top[0],
                             np.arange(start,start+len(p)),
                             bottom[-1] if t<.5 else top[-1]])
            points.append(p)
            ang.append(cols[1:-1]*(2.*np.pi/sides))
        idx.append(top)
        for a,b in zip(idx,idx[1:]):
            for j in range(len(a)-1):
                faces.append(list(dict.fromkeys([a[j],a[j+1],b[j+1],b[j]])))
    materials = ['skin']*len(faces)
    spans = {}
    for name,record in plan['eyes'].items():
        eye,settings,_,_ = unpack(record)
        side = eye.side
        def corner(i,j):
            return sides*i+(j*side)%sides
        perimeter = ([corner(i,j0) for i in range(im,i1)] +
                     [corner(i1,j) for j in range(j0,j1)] +
                     [corner(i,j1) for i in range(i1,i0,-1)] +
                     [corner(i0,j) for j in range(j1,j0,-1)] +
                     [corner(i,j0) for i in range(i0,im)])
        bound = points[0][perimeter]
        n = len(bound)//2
        t = .5-.5*np.cos(np.linspace(0,np.pi,n+1))
        opened = eye.lids(t,**settings)
        closed = eye.lids(t,**settings,blink=1.)[0]
        levels,keys = blink_keys(*opened,closed,eye.center,eye.radius,
                                 margin=eye.margin,forward=(0.,0.,1.) if is_cut else eye.basis[:,2],steps=4)
        pin=(.16,.45)
        if plan['design'].get('calibration'):
            # The measured rear canthus is farther round the skull. A
            # uniform, short release folds the return under the temple.
            j=np.arange(2*n)/n
            t0=np.clip((j-.71)/.29,0.,1.)*np.clip((1.41-j)/.24,0.,1.)
            weight=t0*t0*(3.-2.*t0)
            pin=(.16+.14*weight,.45+.49*weight)
        fan=None
        if plan['design'].get('orbital_fan'):
            j=np.arange(2*n)/n
            # For a high outer ink stroke the outgoing spoke to y=0 can
            # cut back across the arc. Redirect only the local derivative.
            # The first rim, its corner vertices and last ring stay fixed.
            fan=np.zeros((len(keys),2*n,2))
            for ix,delta in ((0,np.minimum(j,2.-j)),(-1,j-1.)):
                fall=keys[:,0,ix,1]-bound[abs(ix)*n,1]
                fan[:,:,1]+=fall[:,None]*plan['design']['orbital_fan']*np.exp(-(delta/.235)**2)
        field, ff = socket(keys,bound,eye.center,eye.radius,skin,
                           side=side,guard=eye.margin,rows=14,pin=pin,fan=fan)
        # Paint the first strip of the same moving skin, not a floating lash.
        # Release toward the eyebrow, but keep the lash's relative thickness
        # when the upper lid travels a long way down. Do not pinch the corners.
        gate=np.sin(np.pi*t)**.65
        stretch=1.-.37*levels[:,None]*gate[None,:]
        base=field[:,:,:n+1].copy()
        for row in range(1,5):
            q=row*stretch
            lo=np.floor(q).astype(int)
            hi=lo+1
            i,j=np.indices(lo.shape)
            a=base[i,lo,j]
            field[:,row,:n+1]=a+(q-lo)[...,None]*(base[i,hi,j]-a)
        if 'paint_guard' in plan['design']:
            # Never advect the independent brow and cheek ink with the
            # eyelids. Use one continuous neutral height mask at ALL keys,
            # after reallocating the pressure band and before cutting UVs.
            hi,fade,lo=plan['design']['paint_guard']
            if not (hi>opened[0,:,1].max() and lo<opened[1,:,1].min() and fade>0.):
                raise ValueError('Stationary paint overlaps the eyelid aperture')
            ys=field[0,:,:,1]
            influence=np.clip(1.-np.maximum(ys-hi,lo-ys)/fade,0.,1.)
            factor=influence*influence*(3.-2.*influence)
            # A pressure strip is attached to the lip, not the brow.
            # Preserve its *full* motion up to its authored ink extent.
            factor[:2,:]=1.
            factor[2,:n+1]=1.
            factor[3,:n+1]=np.maximum(factor[3,:n+1],np.clip(1.80-abs(t-.69)/.21,0.,1.))
            field=field[:1]+(field-field[:1])*factor[None,:,:,None]
        start = sum(map(len,points))
        block = field[:,:-1].reshape(len(levels),-1,3)
        end = start+block.shape[1]
        indices = np.r_[np.arange(start,end),perimeter]
        points.append(block[0])
        # UV from the neutral cage only. Changing the pose never repaints it.
        xx, yy, _ = block[0].T
        s = xx/np.interp(yy,y0,width*.5)
        if np.max(abs(s)) >= 1.:
            raise ValueError("Socket crosses the profile; re-cut the orbital window")
        ang.append(np.arcsin(s))
        # The two lips share corner vertices. A closed slit needs the
        # corner -> neighbouring shoulder diagonal, not the reverse fan.
        for j in (n-1, 2*n-1):
            ff[j] = np.roll(ff[j],-1)
        # Freeze only the thin ink band. Leave the other rings editable as quads.
        for j,f in enumerate(indices[ff]):
            # The lower line occupies one row, the upper wing can use four.
            row,col=divmod(j,2*n)
            if row==0 or (row<4 and col<n):
                ci=ff[j]%(2*n)
                u=ci/(2*n)
                if np.ptp(u)>.5:
                    u[u<.5]+=1.
                chart=np.column_stack((u,.04+.92*(ff[j]//(2*n))/4))
                pieces=([0,1,2],[0,2,3]) if row==0 else ([0,1,2,3],)
                for subset in pieces:
                    uv_override[len(faces)]=chart[subset]
                    faces.append(f[subset])
                    materials.append('Lid ink')
            else:
                faces.append(f)
                materials.append('skin')
        if is_cut:
            # Form an inward-facing orbital bed. Its first row *is* the rim.
            phase=np.arange(2*n)*np.pi/n
            across,up,axis=eye.basis.T
            rays=-side*np.cos(phase)[:,None]*across+np.sin(phase)[:,None]*up
            wall,body,fan=cup(keys,eye.center,eye.radius,side=side,axis=axis,
                              clearance=eye.margin,directions=rays,
                              layers=plan['design'].get('calibration',{}).get('cup_layers',8),tail=14,
                              recession=plan['design'].get('calibration',{}).get('recession',2.))
            rail=wall[:,2*n:]
            points.append(rail[0])
            ang.append(np.zeros(rail.shape[1]))
            table=np.r_[np.arange(start,start+2*n),end+np.arange(rail.shape[1])]
            pole=wall.shape[1]-1
            for j,ix in enumerate([*body,*fan]):
                q=ix%(2*n)/(2*n)
                m=ix!=pole
                if np.ptp(q[m])>.5:
                    q[q<.5]+=1.
                q[~m]=q[m].mean()
                z=(ix//(2*n))/(pole//(2*n))
                v=(.04+.91*(ix//(2*n))) if j<n else (.002+.017*z)
                uv_override[len(faces)]=np.column_stack(((.02 if side<0 else .52)+.46*q,v))
                faces.append(table[ix])
                # The first fold belongs to the inside of the upper lid.
                materials.append('water_fold' if j<n else 'water')
            block=np.concatenate((block,rail),1)
            end+=rail.shape[1]
        spans[name]=(start,end,levels,block[1:]-block[0])
    # A compact polar fan closes each remaining skull boundary.
    poles = []
    for j0,flip in ((0,True),(len(y0)-1,False)):
        pivot = sum(map(len,points))
        poles.append(pivot)
        points.append(rings[j0].mean(0,keepdims=True))
        ang.append([0.])
        for j in range(sides):
            a,b = j0*sides+j,j0*sides+(j+1)%sides
            faces.append([pivot,b,a] if flip else [pivot,a,b])
            materials.append('skin')
    vertices = np.vstack(points)
    theta = np.concatenate(ang)
    u = (.5+theta/(2*np.pi))%1.
    v = .025+.95*(vertices[:,1]-y0[0])/height
    v[poles] = [0.,1.]
    uv = []
    for j,f in enumerate(faces):
        if j in uv_override:
            uv.append(uv_override[j])
            continue
        a = u[f].copy()
        cap = f[0] in poles
        part = a[1:] if cap else a
        if np.ptp(part)>.5:
            part[part<.5] += 1.
        if cap:
            a[0] = part.mean()
        uv.append(np.column_stack((a,v[f])))
    # Discard only the unused grid points inside the two windows.
    used = np.unique(np.concatenate(faces))
    new_id = np.full(len(vertices),-1)
    new_id[used] = np.arange(len(used))
    if layout is not None:
        # -1 identifies discarded chart vertices, not a wrapped array index.
        layout.update(rings=rings.copy(),ids=new_id[:len(rings)*sides].reshape(-1,sides))
    keys = {name:(new_id[start:end], levels, shifts)
            for name,(start,end,levels,shifts) in spans.items()}
    bind=vertices[used]
    if 'front_fit' in plan['design']:
        # Measure the neutral and every blink first. Only the skin rails move.
        # UV, aperture, cap, lodged cup and eye controls remain independent.
        from front_field import fitted
        bind=fitted(bind,plan['design']['front_fit'])
    return bind,[new_id[f] for f in faces],uv,materials,keys
