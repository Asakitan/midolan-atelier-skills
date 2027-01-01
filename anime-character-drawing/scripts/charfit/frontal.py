"""Eye-line registration, censored frontal widths and a stationary-core warp.

Point readings are [[u,v], radius in pixels, label] or null. Deroll once.
Never confuse the visible hair-to-hair span with a skull diameter.
"""
import numpy as np


def frontal(record):
    marks=record['marks']
    def point(k):
        xy,r,*_=marks[k]
        if not np.isfinite(r) or r<=0. or np.shape(xy)!=(2,) or not np.isfinite(xy).all():
            raise ValueError('Invalid point or uncertainty for '+k)
        return np.asarray(xy,float)
    a,b=map(point,('pupil.R','pupil.L'))
    origin=(a+b)*.5
    D=np.linalg.norm(b-a)
    if not D>0.:
        raise ValueError('No observable eye ruler')
    u=(b-a)/D
    down=np.array([-u[1],u[0]])
    H=(point('chin')-origin)@down
    if not H>0. or u[0]<=0.:
        raise ValueError('Expected frontal +u right; verify anatomical R,L and chin')
    def normal(p):
        t=np.asarray(p[0])-origin
        return dict(x_D=t@u/D,q=t@down/H,radius_px=p[1],kind=p[2])
    stations=[]
    for item in record['rows']:
        row={'q':item['q']}
        for s in 'RL':
            row[s]=normal(item[s]) if item[s] else None
            if row[s] and abs((row[s]['q']-row['q'])*H)>row[s]['radius_px']+.1:
                raise ValueError('Station is off the registered eye line')
        if row['L'] and row['R']:
            w=row['L']['x_D']-row['R']['x_D']
            if w<=0.:
                raise ValueError('Reversed contour')
            row.update(width_H=w*D/H,width_D=w,eye_fraction=1./w,
                censored=any(row[s]['kind']!='skin' for s in 'RL'))
        stations.append(row)
    if np.any(np.diff([p['q'] for p in stations])<=0.):
        raise ValueError('Use increasing stations, missing sides explicitly null')
    obs={k:normal(v) for k,v in marks.items() if v}
    margins={}
    for name,sign in (('R',-1.),('L',1.)):
        bounds=[(p['q'],p[name]['x_D']) for p in stations if p[name]]
        for k in ['out.'+name,'lash.'+name]:
            if k not in obs or len(bounds)<2:
                continue
            q=obs[k]['q']
            i=np.searchsorted(np.array(bounds)[:,0],q)
            if not 0<i<len(bounds) or bounds[i][0]-bounds[i-1][0]>.24:
                continue
            edge=np.interp(q,*np.asarray(bounds).T)
            margins[k]=sign*(edge-obs[k]['x_D'])
    return dict(id=record['id'],D_px=D,H_px=H,D_over_H=D/H,roll=np.degrees(np.arctan2(u[1],u[0])),
                landmarks=obs,margin_D=margins,chin_tail_H=1.-obs['mouth']['q'] if 'mouth' in obs else None,
                rows=stations)


def warp(points,control):
    """Interpolate measured half-width, gap budget and protected core by Y.

    The same field applies to every XZ meridian; the caller supplies a
    signed displacement budget in native drawing units. This only transports
    X. Recheck the actual blink segments and all nearby parts after export.
    """
    p=np.array(points,float,copy=True)
    if p.ndim<1 or p.shape[-1]!=3 or not np.isfinite(p).all():
        raise ValueError('Use finite XYZ points')
    y,w,b,drop=np.asarray(control,float).T
    if (len(y)<2 or not np.all(np.diff(y)>0) or (w<=b).any() or (drop>=w-b).any()
        or (b<0).any() or not np.isfinite(control).all()):
        raise ValueError('Need monotone levels and positive free transverse room')
    width,core,dx=[np.interp(p[...,1],y,k) for k in (w,b,drop)]
    x=p[...,0]
    t=np.clip((abs(x)-core)/(width-core),0.,1.)
    p[...,0]=x-np.sign(x)*dx*t
    return p
