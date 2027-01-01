"""Split two orbital windows out of a measured head, with real returning lips.

No camera, actor-specific dimensions or per-view keys. The uncut loft uses
charfit.gates; the encapsulated globes and the scoring regions remain separate.
"""
from dataclasses import dataclass

import numpy as np

from charfit.gates import surface,front_depth
from charfit.marks import unpack
from .lidfit import blink_keys
from .orbit import socket, cup


@dataclass
class Cut:
    points: np.ndarray
    faces: list
    paint: list
    uv: list
    keys: dict
    rims: dict
    shell: np.ndarray
    coords: dict


def windows(plan):
    d=plan['design']
    table=np.asarray(d['skull'],float)
    opt=d['cut']
    n=opt['sides']
    a,b=opt['rails']
    y=table[:,0]
    limits=opt['levels']
    if not (0<a<b<n//4 and len(limits)==3 and np.all(np.diff(limits)>0)):
        raise ValueError('Pick top and bottom rails inside the anterior half of the cage')
    def where(h):
        ix=np.flatnonzero(abs(y-h)<1.e-7)
        if len(ix)!=1:
            raise ValueError('A cut window needs that exact horizontal ring in the chart')
        return int(ix[0])
    lo,mid,hi=map(where,limits)
    if hi-mid!=mid-lo:
        raise ValueError('Use the same number of upper and lower orbital rows')
    cage=surface(table,n)
    m=hi-lo+b-a
    grid=np.arange(len(y)*n).reshape(-1,n)
    keep=np.ones_like(grid[:-1],bool)
    keep[lo:hi,a:b]=keep[lo:hi,-b:-a]=False
    quads=np.stack([grid[:-1],np.roll(grid[:-1],-1,1),
                     np.roll(grid[1:],-1,1),grid[1:]],axis=2)[keep]
    point=[cage.reshape(-1,3)]
    angle=[np.tile(2*np.pi*np.arange(n)/n,len(y))]
    faces=list(quads)
    colors=['skin']*len(faces)
    charts={}
    mobile={}
    rim={}
    # Avoid a reverse hull across a growing eye opening. The mobile rim has
    # its own chart, the rest of the face keeps continuous cylindrical UVs.
    pressure=np.ones(grid.shape)
    xcover=np.r_[np.arange(a,b+1),np.arange(-b,-a+1)]
    pressure[lo:hi+1,xcover]=0.
    shell=[pressure.ravel()]
    t=(1-np.cos(np.linspace(0,np.pi,m+1)))*.5
    phi=np.arange(2*m)*np.pi/m
    u=np.arange(2*m)/m
    spread=np.minimum(abs(1.-u),1.)
    bed=lambda x,y:front_depth(table,x,y)
    names=set()
    for name,record in plan['eyes'].items():
        eye,lids,_,_=unpack(record)
        s=eye.side
        if s in names:
            raise ValueError('Duplicate orbital side')
        names.add(s)
        frame=np.r_[grid[mid:hi,a*s],grid[hi,np.arange(a,b)*s],
                    grid[np.arange(hi,lo,-1),b*s],grid[lo,np.arange(b,a,-1)*s],
                    grid[lo:mid,a*s]]
        mouth=point[0][frame]
        top,bot=eye.lids(t,**lids)
        close=eye.lids(t,**lids,blink=1.)[0]
        heights,keys=blink_keys(top,bot,close,eye.center,eye.radius,margin=eye.margin,
                               forward=(eye.basis[:,2] if opt.get('oblique_lift') else (0.,0.,1.)),steps=4)
        amount=np.exp(-(spread/.32)**4)
        sweep=np.zeros((len(keys),len(frame),2))
        for j,r in ((0,np.minimum(u,2-u)),(m,spread)):
            z=keys[:,0,0 if j==0 else -1,1]-mouth[j,1]
            sweep[:,:,1]+=z[:,None]*np.exp(-(r/.25)**2)
        fields,arches=socket(keys,mouth,eye.center,eye.radius,bed,side=s,guard=eye.margin,
                    rows=opt['rows'],pin=(.28+.44*amount,.76+.225*amount),fan=sweep)
        # The pen is in a material island on the actual rising lid. Dilute
        # stretch with an interior redistribution (no duplicate layer).
        if 'press' in opt:
            from .lash_transport import pressure_patch
            fields=pressure_patch(fields,heights,eye,bed,opt['press'],s)
        else:
            strip=opt['stroke_rows']
            if strip<2 or strip>=opt['rows']-1:
                raise ValueError('Keep a free transition outside the lash strip')
            base=fields[:,:,:m+1].copy()
            stretch=1.-.41*heights[:,None]*np.sin(np.pi*t)**.7
            for row in range(1,strip+1):
                q=row*stretch
                l=np.floor(q).astype(int)
                x,z=np.indices(q.shape)
                p=base[x,l,z]
                fields[:,row,:m+1]=p+(q-l)[...,None]*(base[x,l+1,z]-p)
            # A stationary forehead strip prevents a painted brow following
            # the blink. If it meets the aperture, topology needs more space.
            if 'eyebrow_floor' in opt:
                above,fall=opt['eyebrow_floor']
                r=np.clip((above-fields[0,:,:,1])/fall,0.,1.)
                r[:2]=1.
                r[2,:m+1]=1.
                fields=fields[:1]+(fields-fields[:1])*(r*r*(3.-2.*r))[None,:,:,None]
        patch=fields[:,:-1].reshape(len(keys),-1,3)
        start=sum(map(len,point))
        stop=start+patch.shape[1]
        table_ids=np.r_[np.arange(start,stop),frame]
        point.append(patch[0])
        sx,sy,_=patch[0].T
        ratio=sx/np.interp(sy,y,table[:,1])
        if np.max(abs(ratio))>=1.:
            raise ValueError('Eye at a profile tangent. Reconsider the aperture or guess of hidden width')
        angle.append(np.arcsin(ratio))
        # Force the two diagonals adjacent to a canthus to depart from
        # the corner. Opposite edges coincide at full closure, never welded.
        for j in (m-1,2*m-1):
            arches[j]=np.roll(arches[j],-1)
        for j,local in enumerate(arches):
            row,col=divmod(j,2*m)
            ids=table_ids[local]
            # Keep a single common chart for skin, lash, blush and cast.
            # A separate pressure island made its cut line visible on closure.
            for part in ([[0,1,2],[0,2,3]] if row==0 else [[0,1,2,3]]):
                faces.append(ids[part])
                colors.append('skin')
        ex,ey,ez=eye.basis.T
        rays=-s*np.cos(phi)[:,None]*ex+np.sin(phi)[:,None]*ey
        walls,body,caps=cup(keys,eye.center,eye.radius,side=s,axis=ez,directions=rays,
                      clearance=eye.margin,layers=opt['return_rows'],tail=opt['cap_steps'],
                      recession=opt['release'])
        table_ids=np.r_[start+np.arange(2*m),stop+np.arange(walls.shape[1]-2*m)]
        pole=walls.shape[1]-1
        for j,local in enumerate([*body,*caps]):
            use=local!=pole
            a0=local%(2*m)/(2*m)
            if np.ptp(a0[use])>.5:
                a0[a0<.5]+=1.
            a0[~use]=a0[use].mean()
            charts[len(faces)]=np.c_[.02+.94*a0,.02+.96*(local//(2*m))/(pole//(2*m))]
            colors.append(('shade.' if j<m else 'cup.')+name)
            faces.append(table_ids[local])
        point.append(walls[0,2*m:])
        angle.append(np.zeros(len(point[-1])))
        moving=np.concatenate([patch,walls[:,2*m:]],axis=1)
        shell.append(np.zeros(moving.shape[1]))
        mobile[name]=(start+np.arange(moving.shape[1]),heights,moving[1:]-moving[0])
        rim[name]=start+np.stack([np.arange(m+1),np.r_[0,np.arange(2*m-1,m-1,-1)]])
    if names!={1,-1}:
        raise ValueError('Two orbital apertures required')
    poles=[]
    for row in (0,len(grid)-1):
        index=sum(map(len,point))
        poles.append(index)
        point.append(cage[row].mean(0,keepdims=True))
        angle.append(np.array([0.]))
        shell.append(np.array([1.]))
        for j,k in zip(grid[row],np.roll(grid[row],-1)):
            faces.append([index,k,j] if row==0 else [index,j,k])
            colors.append('skin')
    P=np.vstack(point)
    if 'cheek' in d:
        from charfit.ridges import cheek_band
        moved=cheek_band(P,profile=table[:,:2],**d['cheek'])
        if any(np.any(moved[v]!=P[v]) for v,_,_ in mobile.values()):
            raise ValueError('Protected eye tissue moved')
        P=moved
    U=(.5+np.concatenate(angle)/(2*np.pi))%1.
    V=.025+.95*(P[:,1]-y[0])/np.ptp(y)
    V[poles]=[0.,1.]
    texture=[]
    for j,f in enumerate(faces):
        if j in charts:
            texture.append(charts[j])
            continue
        w=U[f]
        polar=f[0] in poles
        part=w[int(polar):]
        if np.ptp(part)>.5:
            part[part<.5]+=1.
        if polar:
            w[0]=part.mean()
        texture.append(np.c_[w,V[f]])
    used=np.unique(np.concatenate(faces))
    index=np.full(len(P),-1)
    index[used]=np.arange(len(used))
    return Cut(P[used],[index[f] for f in faces],colors,texture,
        {k:(index[f],h,d) for k,(f,h,d) in mobile.items()},
        {k:index[v] for k,v in rim.items()},np.concatenate(shell)[used],
        dict(meridians=index[grid],poles=index[poles]))
