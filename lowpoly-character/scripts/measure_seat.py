"""Measure neutral eye placement in a GLB with explicitly selected mesh surfaces.

Run from the paired distribution. Accept no character names or proportions by
default. This is NOT a visibility, gaze, animation or beauty certificate.
"""
import argparse
from html import escape
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'anime-character-drawing/scripts'))
from charfit.eyes import sphere_from_samples
from charbuild.delivery import read_scene
from charbuild.surfaces import closest_point
from charbuild.visibility import bed_profile, section


def normalized_mesh(scene, parts, axes, origin, unit, group):
    """Join selected primitives while retaining an address for each source triangle."""
    vertices,faces,source=[],[],[]
    count=0
    seen=set()
    for spec in group:
        key=spec['node']
        ids=[i for i in parts if (i==key if type(key) is int else
                                  scene.nodes[i][0].get('name')==key)]
        if len(ids)!=1:
            raise ValueError(f"Expected one mesh node: {key!r}. Use a glTF node index if ambiguous")
        node=ids[0]
        want=spec.get('primitives',list(range(len(scene.parts[node]))))
        if not want or any(type(i) is not int or not 0<=i<len(scene.parts[node]) for i in want):
            raise ValueError('Select one or more actual primitive indices')
        v,f=parts[node]
        # For this interface source face numbers are local to each primitive.
        sizes=[len(piece[1]) for piece in scene.parts[node]]
        base=np.cumsum([0]+sizes)
        for j in want:
            if (node,j) in seen:
                raise ValueError('Repeated primitive within a measurement set')
            seen.add((node,j))
            ids,local=np.unique(f[base[j]:base[j+1]],return_inverse=True)
            vertices.append((v[ids]-origin)@axes/unit)
            faces.append(local.reshape(-1,3)+count)
            count+=len(ids)
            source.extend((node,j,k) for k in range(sizes[j]))
    if not vertices:
        raise ValueError('Empty surface selection')
    return np.vstack(vertices),np.vstack(faces),source


def sheet(name,ref,tissue,ball,dome,values):
    """Two registered sections centred at C. All coordinates share one scale."""
    width=values['face_width']
    c=np.array(values['center'])
    pen=630./width
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1480" height="620" viewBox="0 0 1480 620">',
         '<rect width="1480" height="620" fill="#faf9f6"/>',
         '<g font-family="sans-serif" fill="#172135">',
         f'<text x="34" y="42" font-size="25">{escape(name)}   /   XZ + YZ   /   +Z up   /   W={width:.4g} U</text>',
         '<text x="34" y="77" font-size="17">Tissue: grey   /   Face: ink   /   Globe: blue   /   Shell: violet   /   Supports: gold</text>']
    for i,k in enumerate((1,0)):
        def xy(p):
            return (p[..., [i,2]]-c[[i,2]])*[pen,-pen]+[370+740*i,328]
        def path(segments,color,stroke):
            cmd=' '.join('M%.3f,%.3f L%.3f,%.3f'%tuple(row.ravel()) for row in xy(segments))
            out.append(f'<path d="{cmd}" fill="none" stroke="{color}" stroke-width="{stroke}"/>')
        out.append(f'<svg x="{740*i}" y="92" width="740" height="454" viewBox="{740*i} 92 740 454">')
        # Mark C and a scale of one tenth of the bare facial width.
        for j in range(-5,6):
            x=370+740*i+j*63
            y=328+j*63
            out.append(f'<path d="M{x},92 V546 M{740*i},{y}h740" stroke="#e5e2dc"/>')
        for body,color,w in ((tissue,'#859696',2),(ref,'#22243a',2.4),(ball,'#17749b',2),
                             (dome,'#982f87',1.6)):
            if body is not None:
                seg,_=section(*body[:2],np.eye(3)[k],c[k])
                path(seg,color,w)
        if i:
            path(np.array([values['secant_hits']]),'#bb7405',2.5)
        out.append(f'<circle cx="{370+740*i}" cy="328" r="5" fill="#96162c"/></svg>')
    out.append('<text x="34" y="585" font-size="19">C = (%.4g, %.4g, %.4g) U     /     R = %.4g U     /     grid = 0.1 W     /     globe to tissue = %+.4g U</text>'%
               (*c,values['radius'],values['min_signed_gap_u']))
    return '\n'.join(out+['</g></svg>'])


def measure(model, spec):
    if spec['schema']!='eye-seat/1':
        raise ValueError('Expected eye-seat/1')
    unit=float(spec['meters_per_unit'])
    frame=spec['frame']
    axes=np.asarray(frame['axes_world'],float)
    origin=np.asarray(frame['origin_m'],float)
    if (axes.shape!=(3,3) or origin.shape!=(3,) or not np.isfinite([*origin,unit]).all()
            or unit<=0 or not np.allclose(axes.T@axes,np.eye(3),atol=1.e-6,rtol=0.)
            or np.linalg.det(axes)<=0):
        raise ValueError('Specify a proper neutral head frame, world origin and positive physical scale')
    scene=read_scene(model)
    _,parts=scene.sample()
    def mesh(group):
        return normalized_mesh(scene,parts,axes,origin,unit,group)
    face=mesh(spec['reference'])
    tissue=mesh(spec['tissue'])
    w=float(np.ptp(face[0][:,0]))
    radius_tol=spec['max_radial_error_ratio']*w
    if not np.isfinite(radius_tol) or radius_tol<=0:
        raise ValueError("Provide the allowed radial residual relative to W")
    if not spec['eyes']:
        raise ValueError('No eyes assigned')
    report=dict(file=Path(model).name,meters_per_unit=unit,frame=frame,
                scope='File default pose; explicit head basis. No ray coverage or visual verdict.',
                warnings=scene.report['warnings'],measurements={},findings=list(scene.report['errors']))
    plots={}
    for j,(name,row) in enumerate(spec['eyes'].items()):
        ball=mesh(row['globe'])
        dome=mesh(row['shell']) if row.get('shell') else None
        c,r,rms,k=sphere_from_samples(ball[0])
        residual=float(np.max(np.abs(np.linalg.norm(ball[0]-c,axis=1)-r)))
        if residual>radius_tol:
            raise ValueError(f"{name}: sphere residual {residual:g} U; inspect selection, scale or asphericity")
        q=bed_profile(*face[:2],c,r,row['iris_radius_u'],row['paint_axis'],
                      np.asarray(row['bracket_ratio'],float)*w)
        nearest,dist,idx,_=closest_point(c[None,:],*tissue[:2])
        q.update(radial_max_u=residual,radial_rms_u=rms,fit_condition=k,
                 references=[face[2][i] for i in q['secant_triangles']],
                 nearest_face=tissue[2][idx[0]],nearest_point_u=nearest[0].tolist(),
                 min_signed_gap_u=float(dist[0]-r))
        extent=float(np.max(np.linalg.norm(ball[0]-c,axis=1)))
        if dome is not None:
            q['shell_front_z']=float(dome[0][:,2].max())
            extent=max(extent,float(np.linalg.norm(dome[0]-c,axis=1).max()))
        q['outer_ball_gap_u']=float(dist[0]-extent)
        q['ranges']={}
        for key,bounds in row.get('ranges',{}).items():
            if key not in ('outer_ball_gap_u','min_signed_gap_u','front_excess_ratio',
                           'profile_gap_ratio','cap_rise_ratio','center_setback'):
                raise ValueError(f"Unknown range: {key}")
            lo,hi=bounds
            if not np.isfinite([lo,hi]).all() or lo>hi:
                raise ValueError(f"Invalid range: {key}")
            q['ranges'][key]={'interval':bounds,'within':bool(lo<=q[key]<=hi)}
            if not q['ranges'][key]['within']:
                report['findings'].append(f'{name}/{key}: {q[key]:.6g} outside {bounds}')
        q['section']=f'section-{j+1:02d}.svg'
        report['measurements'][name]=q
        plots[q['section']]=sheet(name,face,tissue,ball,dome,q)
    return report,plots


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("glb",type=Path)
    cli.add_argument("config",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    try:
        data=json.loads(args.config.read_text('utf-8-sig'))
        result,views=measure(args.glb,data)
        args.out.mkdir(parents=True,exist_ok=False)
        for name,svg in views.items():
            (args.out/name).write_text(svg,encoding='utf8')
        (args.out/'seat.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,
            indent=2,default=lambda value:value.item())+'\n',encoding='utf8')
    except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        cli.error(str(exc))
    print('Measured',len(views),'eyes;',len(result['findings']),'range findings')
    for row in result['findings']:
        print(row)
    raise SystemExit(int(bool(result['findings'])))


if __name__=='__main__':
    main()
