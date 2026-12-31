"""Normalize private drawing measurements. No model, network or automatic tracing.

Use raw pixel centres in the unrotated artwork. Pixel uncertainty is a working
reading radius. The source paths and annotated plots are private outputs.
"""
import argparse
from html import escape
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def normalize(view, root):
    k=view['id']
    if not isinstance(k,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',k):
        raise ValueError('Use a short portable view id')
    if view['role'] not in ('fit','test','mirror'):
        raise ValueError(k+': classify before fitting')
    source=Path(view['path'])
    if not source.is_absolute():
        source=root/source
    source=source.resolve(strict=True)
    with Image.open(source) as im:
        if im.getexif().get(274,1)!=1:
            raise ValueError(k+': record an upright reference before measuring')
        size=np.array(im.size)
    if size.tolist()!=view['size']:
        raise ValueError(k+': mismatched source dimensions')
    marks=view['marks']
    def point(q):
        a=np.asarray(q,float)
        if (a.shape[-1:]!=(2,) or not np.isfinite(a).all() or
                (a<-.5).any() or (a>size-.5).any()):
            raise ValueError(k+': check pixel centres and crop')
        return a
    def pair(names):
        if len(names)!=2 or not set(names)<=set(view['register']):
            raise ValueError(k+': the ruler must use two declared registration controls')
        return point([marks[tag][0] for tag in names])

    center=(pair(view['midpoint']).mean(axis=0) if 'midpoint' in view else point(view['origin_px']))
    if center.shape!=(2,):
        raise ValueError(k+': one 2D origin required')
    if 'baseline' in view:
        a,b=pair(view['baseline'])
        scale=float(np.linalg.norm(a-b))
    else:
        scale=float(view['ruler_px'])
    if not np.isfinite(scale) or scale<=0:
        raise ValueError(k+': check scale')
    def sigma(value):
        s=float(value)/scale
        if not np.isfinite(s) or s<=0:
            raise ValueError(k+': uncertainty must be positive')
        return s

    data={key:view[key] for key in ['id','role','pose','bounds','register']}
    data.update(ruler_px=scale,marks={},traces={})
    if 'closed' in view:
        data['closed']=bool(view['closed'])
    for key,v in marks.items():
        if v is None:
            continue
        xy,s,kind=v
        p=point(xy)
        if p.shape!=(2,):
            raise ValueError('One xy pair per landmark')
        data['marks'][key]=[((p-center)/scale).tolist(),sigma(s),kind]
    if not set(data['register'])<=data['marks'].keys():
        raise ValueError(k+': registration landmark missing or occluded')
    for name,curve in view.get('traces',{}).items():
        q=point(curve['xy'])
        if (q.ndim!=2 or len(q)<2 or not np.ptp(q,axis=0).any()
                or curve['kind'] not in ('skin','skin_minimum','weak_transition')):
            raise ValueError(k+': unknown trace type or empty observation')
        line=dict(xy=((q-center)/scale).tolist(),sigma=sigma(curve['sigma_px']),kind=curve['kind'])
        if 'effective' in curve:
            n=curve['effective']
            if not 0<n<=len(q):
                raise ValueError(k+': effective count exceeds measured samples')
            line['effective']=n
        data['traces'][name]=line
    if 'iris' in view:
        # Paired visible pigment limits on a row parallel to the pupil chord.
        # Keep the native image axes here. Rotate only at measurement time.
        a,b=pair(['pupil.R','pupil.L'])
        u=b-a
        d=float(np.linalg.norm(u))
        if d<=0. or not set(view['iris'])<={'R','L'}:
            raise ValueError(k+': check left and right iris controls')
        e=u/d
        n=e[::-1]*[-1.,1.]
        data['iris']={}
        for side,rows in view['iris'].items():
            if not len(rows):
                data['iris'][side]=[]
                continue
            values=point(rows)
            if values.ndim!=3 or values.shape[1:]!=(2,2):
                raise ValueError(k+': supply endpoint pairs for each ink reading')
            diff=values[:,1]-values[:,0]
            if np.any(diff@e<=0) or np.max(np.abs(diff@n))>.005*d:
                raise ValueError(k+': sample ordered chords parallel to the registered eyes')
            data['iris'][side]=((values-center)/scale).tolist()
    link=dict(path=str(source),size=size.tolist(),origin_px=center.tolist(),px_per_reference_d=scale,
              missing=[t for t,x in marks.items() if x is None])
    return data,link


def svg(view,item):
    """A local overlay, not an edited or embedded copy of the reference."""
    w,h=item['size']
    s=item['px_per_reference_d']
    center=np.asarray(item['origin_px'])
    unit=max(.45,s*.007)
    src=escape(Path(item['path']).as_uri(),quote=True)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="-.5 -.5 {w} {h}">',
         f'<image href="{src}" x="-.5" y="-.5" width="{w}" height="{h}"/>',
         f'<path d="M0 {center[1]}h{w}M{center[0]} 0v{h}" stroke="#528693" stroke-width="{unit*.45}"/>']
    for k,curve in view['traces'].items():
        p=center+s*np.asarray(curve['xy'])
        d=' '.join(f'{x:.3f},{y:.3f}' for x,y in p)
        ink='#068578' if curve['kind']=='skin' else '#ca8a22'
        out.append(f'<polyline stroke="{ink}" stroke-width="{unit}" fill="none" '
                   f'points="{d}"><title>{escape(k)}</title></polyline>')
    for k,(pt,sd,kind) in view['marks'].items():
        x,y=center+s*np.asarray(pt)
        ink='#1e67b3' if k in view['register'] else '#d13949'
        out.append(f'<circle cx="{x}" cy="{y}" r="{sd*s}" stroke="{ink}" '
                   f'stroke-width="{unit*.65}" fill="none"><title>{escape(k)} '
                   f'{escape(kind)} ±{sd*s:.2f}px</title></circle>')
        out.append(f'<circle cx="{x}" cy="{y}" r="{unit*.7}" fill="{ink}"/>')
    for rows in view.get('iris',{}).values():
        for row in rows:
            a,b=center+s*np.asarray(row)
            out.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" '
                       f'stroke="#7950a4" stroke-width="{unit*.52}"/>')
    return '\n'.join(out+['</svg>'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('observations',type=Path)
    cli.add_argument('--out',required=True,type=Path,help='New PRIVATE working folder')
    args=cli.parse_args()
    p=json.loads(args.observations.read_text(encoding='utf-8-sig'))
    if p.get('schema')!='art-pixels/1':
        cli.error('Expected art-pixels/1')
    views=[]
    sources={}
    used=set()
    for record in p['views']:
        v,s=normalize(record,args.observations.parent)
        key=v['id']
        if key.casefold() in used:
            cli.error('Duplicate view: '+key)
        used.add(key.casefold())
        views.append(v)
        sources[key]=s
    if not views:
        cli.error('No art measurements')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    # Explicit priors: never borrow the example character silently.
    if p.get('external',False):
        if any(r['role']!='test' for r in views):
            cli.error('External data must be reserved for testing')
        data=dict(schema='external-views/1',views=views)
    else:
        data=dict(schema='portrait-marks/1',views=views,priors=p['priors'],style=p['style'])
    for key,obj in [('observations',data),('sources-private',sources)]:
        (out/(key+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
                                       allow_nan=False)+'\n',encoding='utf8')
    for v in views:
        k=v['id']
        (out/('marks-'+k+'.svg')).write_text(svg(v,sources[k])+'\n',encoding='utf8')
    print(len(views),'views. Keep images, SVG overlays and sources-private.json local.')


if __name__=='__main__':
    main()
