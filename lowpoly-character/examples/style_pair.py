"""Style rulers derived from delivered meshes, not the design tables.

M = existing Midolan v016b. G = existing Gen/Gentian, 'as drawn' before the
separate cheek experiment. R = existing Reen (Yuji). Optional --glm FILE adds
Z = GLM v002b. Read-only models. No reference art embedded.
Run this on the paired skills; the originals may be external to the repo.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[1]
sys.path[:0]=[str(PAIR/'anime-character-drawing/scripts'),str(PAIR/'lowpoly-character/scripts'),str(HERE)]
from charfit.camera import rotation
from charfit.eyes import sphere_from_samples
from charbuild.delivery import read_scene
from charbuild.observatory import Edition,layout,read,save
from glm_edition import GLM_UNIT,GLM_ORIGIN,verify_glm
from charbuild.visibility import section,front_map
from charbuild.surfaces import closest_point

Q=(-.30,-.16,0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)
VIEWS=[(a,0.,0.) for a in (0,-30,30,-45,45,-60,60,-90,90,180)]
VIEWS+=[(0.,-20.,0.),(0.,20.,0.),(35.,13.,-11.)]


def adjacency(p,t):
    return coo_matrix((np.ones(t.size),(t.ravel(),np.roll(t,1,axis=1).ravel())),
                      shape=(len(p),len(p))).tocsr()


def legacy_openings(p,t):
    # This atlas has split cup islands plus a single front island. Extract
    # actual UV seam neighbours in bind XYZ, not a hand-placed ellipse.
    count,ids=connected_components(adjacency(p,t),directed=False)
    source=p[ids==np.bincount(ids).argmax()]
    groups={}
    for i in range(count):
        q=p[ids==i]
        if len(q)>=len(source) or np.ptp(q[:,0])>np.ptp(source[:,0])*.5:
            continue
        seam=q[cKDTree(source).query(q)[0]<.001]
        if len(seam)==72:
            groups['L' if seam[:,0].mean()>0 else 'R']=seam
    if count!=7 or len(groups)!=2:
        raise ValueError('This adapter is only for the original v016b atlas')
    return groups


def glm_openings(p,t):
    """Recover each 64-point skin/cup seam after UV vertex splitting."""
    count,ids=connected_components(adjacency(p,t),directed=False)
    sizes=np.bincount(ids)
    source=p[ids==sizes.argmax()]
    index=cKDTree(source)
    rims={}
    for i in range(count):
        # GLM-v002b has five islands: face, back, two cups and the mouth.
        if sizes[i]!=1104:
            continue
        dist,hit=index.query(p[ids==i])
        seam=source[np.unique(hit[dist<.001])]  # remove the split meridian
        if len(seam)==64:
            rims['L' if seam[:,0].mean()>0 else 'R']=seam
    if count!=5 or len(rims)!=2:
        raise ValueError('Missing GLM orbital seams')
    return rims


def glm_limbus(p,t):
    """In this export the artwork assigns row six to the iris boundary.

    Use the actual 40 meridians incident on the anterior pole. Fit the
    chord from that ring; its offset is not the optical axis of the rig.
    """
    poles=np.flatnonzero(np.bincount(t.ravel())==40)
    if len(poles)!=2:
        raise ValueError('Expected both GLM eye poles')
    pole=poles[p[poles,2].argmax()]
    hops=dijkstra(adjacency(p,t),indices=pole,directed=False,unweighted=True)
    ring=p[hops==6]
    if len(ring)!=40:
        raise ValueError('Expected the original GLM iris ring')
    c,_,_,_=sphere_from_samples(p)
    center=ring.mean(0)
    offset=center-c
    radial=np.linalg.norm(ring-center,axis=1)
    if np.ptp(radial)>.001 or abs(offset[1])>.001 or offset[2]<=0.:
        raise ValueError('GLM limbus is not on the expected plane')
    return radial.mean(),np.linalg.norm(offset),np.degrees(np.arctan2(offset[0],offset[2]))


def profile(face,facial,surround,h,d,*,q=Q,density=4096):
    """+Y up, centred on the eye line. Sample real foreground, not an oval."""
    center=round(density*2.2)
    scale=density/d
    visible=layout(*(facial+surround))
    rows=[]
    for amt in q:
        y=-amt*h
        piece,_=section(*face,[0.,1.,0.],y)
        end=piece.reshape(-1,3)
        bare=end[[np.argmin(end[:,0]),np.argmax(end[:,0])]]
        raw=front_map(*visible,(2*center+1,1),scale,[center,y*scale])[0][0]
        face_ids=np.flatnonzero((raw>0)&(raw<10))
        if not len(face_ids):
            raise ValueError('Missing face; do not infer width behind the hair')
        edge=(np.array([face_ids.min()-.5,face_ids.max()+.5])-center)/scale
        # An isolated patch of cheek outside a lock is not the facial field.
        # Start within the eye column; if it too is hidden, return null.
        limits=[]
        for i,sg in enumerate((-1,1)):
            j=center+sg*int(round(scale*min(.6*abs(bare[i,0]),.5*d)))
            if not 0<raw[j]<10:
                break
            run=raw[j::sg]
            end=np.flatnonzero((run==0)|(run>=10))[0]
            limits.append((j+sg*(end-.5)-center)/scale)
        rows.append(dict(q=amt,bare_U=bare[:,0],depth_U=bare[:,2],framed_U=edge,
                         connected_H=(limits[1]-limits[0])/h if len(limits)==2 else None,
                         bare_H=np.ptp(bare[:,0])/h,visible_H=np.ptp(edge)/h,
                         visible_D=np.ptp(edge)/d,visible_fraction=d/np.ptp(edge)))
    return rows


def eye(p,t,iris,distance,yaw,seam,sign,skin,declared_center=None,relief=None):
    theta=np.radians(yaw)
    normal=np.array([np.sin(theta),0.,np.cos(theta)])
    support=p if relief is None else p[(p-declared_center)@normal<distance-.001]
    c,r,err,_=sphere_from_samples(support)
    if declared_center is not None and np.linalg.norm(c-declared_center)>.001:
        raise ValueError('Eye pivot mismatch')
    rise=np.max((p-c)@normal)-distance
    if relief is not None and abs(rise-relief)>.001:
        raise ValueError('Not the declared pigment relief')
    center=c+distance*normal
    ring=p[abs((p-center)@normal)<.001]
    if len(ring)<12 or abs(np.hypot(iris,distance)-r)>.001:
        raise ValueError('Cannot identify the original limbus')
    near,dist,_,_=closest_point(c[None],*skin)
    return dict(center_U=c,radius_U=r,iris_U=iris,standoff_U=distance,paint_yaw_deg=yaw,
                chord_center_U=center,sphere_rms_U=err,limbus_n=len(ring),relief_U=rise,
                pigment_pole_U=center+rise*normal,
                rim_n=len(seam),inner_U=seam[(sign*seam[:,0]).argmin()],
                outer_U=seam[(sign*seam[:,0]).argmax()],rim_minmax_Y_U=[seam[:,1].min(),seam[:,1].max()],
                rim_gap_U=np.linalg.norm(seam-c,axis=1).min()-r,near_U=near[0],
                globe_skin_gap_U=dist[0]-r)


def opening_owner(parts,eyes,old):
    """Restore iris caps in the actual triangulation (clear coat excluded).

    Test both facing directions. Some production surfaces are double-sided.
    Treat every opaque accessory as a real blocker, not just the cheeks.
    """
    layers=[]
    samples=[]
    for i,side in enumerate('RL'):
        name=('EyeLeft' if i==0 else 'EyeRight') if old else 'Globe.'+side
        p,t=parts[name]
        e=eyes[side]
        n=(e['chord_center_U']-e['center_U'])/e['standoff_U']
        coord=(p-e['chord_center_U'])@n
        cap=np.min(coord[t],axis=1)>=-.001
        if not 0<cap.sum()<len(cap):
            raise ValueError('Unresolved limbus')
        layers.append((p,t,10*(i+1)+cap.astype(int)))
        samples.append(p)
    for key,(p,t) in parts.items():
        if key.startswith(('Cornea.','Stroke.','Globe.')) or key in ('EyeLeft','EyeRight'):
            continue
        layers.append((p,t,1))
    return layout(*layers),np.vstack(samples)


def observed_eye(owner,matrix,d,centers,*,density=640):
    """Pixel support of the exposed physical globe and the seated iris.

    No inference from ink or pupil brightness. A zero count is an occluded
    surface, not a zero-size iris. Width below is a span, not a chord length.
    """
    (v,t,labels),cloud=owner
    xy=(cloud@matrix.T)[:,:2]*[density/d,-density/d]
    base=2-np.floor(xy.min(0))
    size=tuple(map(int,np.ceil(xy.max(0))+base+3))
    mask=front_map(v@matrix.T,t,labels,size,density/d,base)[0]
    def extent(sel):
        y,x=np.nonzero(sel)
        if not len(x):
            return dict(pixels=0,width_D=0.,height_D=0.)
        return dict(pixels=len(x),width_D=(np.ptp(x)+1)/density,height_D=(np.ptp(y)+1)/density)
    results={}
    for side,code in [('R',10),('L',20)]:
        results[side]=dict(globe=extent((mask==code)|(mask==code+1)),
                           iris=extent(mask==code+1),white_pixels=int(np.count_nonzero(mask==code)))
    delta=centers[0,2]-centers[1,2]
    near=None if abs(delta)<.001*d else ('R' if delta>0 else 'L')
    widths={s:results[s]['globe']['width_D'] for s in 'RL'}
    ratio=None
    if near and widths[near]:
        ratio=widths['L' if near=='R' else 'R']/widths[near]
    return dict(density_px_D=density,near=near,visible=results,far_near_globe=ratio)


def measure(glb,gen_plan=None):
    old=gen_plan is None
    third=not old and gen_plan['id']=='Reen'
    unit=.00165 if third else .002
    scene=read_scene(glb)
    doc=scene.source.doc
    parts=scene.sample()[1]
    nodes={scene.nodes[k][0]['name']:scene.nodes[k][0] for k in parts}
    org=np.zeros(3)
    label='Head' if old else 'Face'
    if old:
        org[1]=nodes[label]['extras']['eye_line_m']/unit
        if len(doc['skins'][0]['joints'])!=175 or len(parts)!=21:
            raise ValueError('Use the v016b final with the original head and atlas')
    else:
        if (gen_plan['id'] not in ('Gentian','Reen') or gen_plan['meters_per_unit']!=unit
                or 'cheek' in gen_plan['design']):
            raise ValueError('Use the original, not the separate cheek experiment')
        edition=Edition(gen_plan,glb)
    meshes={scene.nodes[k][0]['name']:(v/unit-org,t)for k,(v,t)in parts.items()}
    raw=meshes[label]
    p,t=raw
    seams=legacy_openings(*raw) if old else {k:p[np.unique(ix)] for k,ix in edition.rims.items()}
    eyes={}
    face=[(*raw,1)]
    included={label}
    for s,sign in [('R',-1),('L',1)]:
        name=('EyeLeft' if sign<0 else 'EyeRight') if old else 'Globe.'+s
        included.add(name)
        face.append((*meshes[name],2 if s=='R' else 3))
        if old:
            spec=nodes[name]['extras']
            a,b,c=spec['iris_radius']/unit,spec['iris_distance']/unit,spec['rest_cant_deg']
            center=None
        else:
            rec=gen_plan['eyes'][s]
            n=rec['globe']['mount']
            a=rec['iris']
            b=np.sqrt(rec['globe']['radius']**2-a**2)
            c=np.degrees(np.arctan2(n[0],n[2]))
            center=rec['globe']['center']
        eyes[s]=eye(*meshes[name],a,b,c,seams[s],sign,raw,center,
                    gen_plan['design'].get('iris_relief') if not old else None)
    if old:
        face.append((*meshes['Lashes'],4))
        included.add('Lashes')
    crown=max(meshes[k][0][:,1].max() for k in
              (('HairFront','Bangs','HairShell') if old else (('Cap.Crown',) if third else ('Coif.Crown',))))
    return summarize(doc,meshes,unit,org,raw,face,included,eyes,crown,old,
                     'Midolan-v016b' if old else ('Yuji-Reen' if third else 'Gen-as-drawn'),
                     nodes[label]['extras']['ink_width_grid'] if old else gen_plan['design']['line'])


def measure_glm(path):
    """GLM v002b: measured in the same local chart as M, G and R."""
    scene=read_scene(path)
    parts=scene.sample()[1]
    verify_glm(scene,parts)
    meshes={}
    for k,(p,t) in parts.items():
        name=scene.nodes[k][0]['name']
        if name.startswith('Pen.') or name in ('Tail.Ink','head.Contour'):
            name='Stroke.'+name
        elif name.startswith('head.Eye.'):
            name='Globe.'+name[-1]
        meshes[name]=(p/GLM_UNIT-GLM_ORIGIN,t)
    raw=meshes['head.Face']
    rims=glm_openings(*raw)
    eyes={}
    face=[(*raw,1)]
    for code,s,sign in [(2,'R',-1),(3,'L',1)]:
        globe=meshes['Globe.'+s]
        face.append((*globe,code))
        eyes[s]=eye(*globe,*glm_limbus(*globe),rims[s],sign,raw)
    # The explicit silhouette shell has variable pressure. Measure its
    # nominal offset only at the uncut temples, not over the mouth or rims.
    shell=meshes['Stroke.head.Contour'][0]
    band=shell[(abs(shell[:,0])>43)&(shell[:,1]>18)&(shell[:,1]<50)]
    pen=np.median(cKDTree(raw[0]).query(band)[0])
    crown=meshes['Hair.Hairline'][0][:,1].max()
    return summarize(scene.source.doc,meshes,GLM_UNIT,GLM_ORIGIN,raw,face,
                     {'head.Face','Globe.L','Globe.R'},eyes,crown,False,'GLM-v002b',pen)


def summarize(doc,meshes,unit,org,raw,face,included,eyes,crown,old,edition_id,pen):
    p,t=raw
    surround=[(*q,10) for k,q in meshes.items() if k not in included
              and not k.startswith(('Stroke.','Cornea.')) and q[0][:,1].max()>p[:,1].min()]
    pair=np.array([eyes[s]['chord_center_U'] for s in 'RL'])
    h=-p[:,1].min()
    d=float(np.linalg.norm(np.diff(pair[:,:2],axis=0)))
    rows=profile(raw,face,surround,h,d)
    floor=min(v[:,1].min()for k,(v,_) in meshes.items() if not k.startswith('Stroke.'))
    cranial=p[:,1].max()
    stages={}
    owner=opening_owner(meshes,eyes,old)
    for yaw,pitch,roll in VIEWS:
        matrix=rotation(yaw,pitch,roll)
        xyz=p@matrix.T
        key='%+d,%+d,%+d'%(yaw,pitch,roll)
        pupil=pair@matrix.T
        steps=[]
        for q in (0.,.2,.4,.6,.8):
            seg,_=section(xyz,t,[0,1,0],pupil[:,1].mean()-q*h)
            x=seg.reshape(-1,3)[:,0]
            steps.append([x.min()/d,x.max()/d] if len(x)else None)
        stages[key]=dict(chord_U=pupil,skin_intervals_D=steps,
                         first_hit=observed_eye(owner,matrix,d,pupil))
    return dict(id=edition_id,unit_m=unit,eye_datum_U=org,
                spacing_chord_U=d,lower_height_U=h,cap_to_sole_U=crown-floor,
                top_skin_to_sole_U=cranial-floor,heads_with_cap=(crown-floor)/(crown+h),
                heads_bare=(cranial-floor)/(cranial+h),eyes=eyes,rows=rows,projections=stages,
                bones=len(doc['skins'][0]['joints']),meshes=len(meshes),face_triangles=len(t),
                triangles=sum(len(t) for p,t in meshes.values()),
                physical_triangles=sum(len(t) for k,(_,t) in meshes.items() if not k.startswith('Stroke.')),
                animations=[a['name'] for a in doc['animations']],
                materials=len(doc['materials']),textures=len(doc['images']),
                unlit=sum('KHR_materials_unlit' in mat.get('extensions',{}) for mat in doc['materials']),
                face_pen_U=pen)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('midolan',type=Path)
    cli.add_argument('gen_directory',type=Path)
    cli.add_argument('reen_directory',type=Path)
    cli.add_argument('--glm',type=Path,metavar='FILE',help='Add GLM v002b as ruler Z')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    m=measure(args.midolan)
    g=measure(args.gen_directory/'Gentian.glb',read(args.gen_directory/'plan.json'))
    r=measure(args.reen_directory/'Reen.glb',read(args.reen_directory/'plan.json'))
    if r['id']!='Yuji-Reen' or g['id']!='Gen-as-drawn':
        cli.error('Check character roles')
    models=dict(M=m,G=g,R=r)
    if args.glm:
        models['Z']=measure_glm(args.glm)
    result=dict(schema='style-rulers/1',**models,notes=[
        'Head frame, +X right +Y up +Z near; glTF neutral, eye line at Y=0, dimensions in U.',
        'Bare is horizontal section support. Framed is outermost facial first-hit span without shell ink.',
        'Angles in degrees. Projected skin sections at q=0,.2,.4,.6,.8 below projected eye midpoint.',
        'Unclipped chord centres are not measurements of visible pupil pixels. Exclude horns, plume and curls.',
        'First-hit width covers the exposed globe and iris, not the entire eyelid drawing. No Stroke.* or clear coat.',
        'White pixels are geometric non-iris globe ownership, not a test of albedo or eyelid ink.',
        'Rim gap measures rim vertices. Closest triangle gap covers the neutral globe, not motion or clear shell.'])
    if args.glm:
        result['notes'].append('Z: Hair.Hairline crown. Exclude Pen.*, head.Contour and Tail.Ink. Pen estimate at uncut temples.')
    save(args.out,result)
    for t in models.values():
        print(t['id'],'D/H in U',t['spacing_chord_U'],t['lower_height_U'],
              'bare heads',t['heads_bare'],'framed at eye height',t['rows'][2]['visible_H'])


if __name__=='__main__':
    main()
