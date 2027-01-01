"""F1 frontal stations in the delivered mesh's head frame. No fitted camera.

python -B front_edges.py PLAN GLB --out NEW.json
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from reproject import Study, neutral, read, save
from charbuild.visibility import front_map, section
from audit import EYE

Q = (-.30, -.16, 0., .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
SCALE = 16384
SIDES = (('R', -1), ('L', 1))


def classify(name):
    item = name.removeprefix('Stroke.').split('.')[0]
    if item in {'Face','Globe'}:
        return 'facial field'
    if item in {'Hook','Temple','Tuck','Plume','Tail','Flick'}:
        return 'side hair'
    if item in {'Wing','Wave','Wisp','Sail','Curl','Lift','Gust','Pinion','Pennant'}:
        return 'front hair'
    if item in {'Crown','Nape','Swell','Quill','Under','Bob','Slip','Wake','Scud','Streamer'}:
        return 'crown/back hair'
    if item == 'Ear':
        return 'ear'
    return item


def merge(rows):
    xyz, faces, tags = [], [], []
    n = 0
    for i, (p, f) in rows:
        xyz.append(p)
        faces.append(f+n)
        tags.append(np.full(len(f), i+1))
        n += len(p)
    return np.vstack(xyz), np.vstack(faces), np.concatenate(tags)


def measure(study):
    O, D = neutral(study)
    _, _, raw = study.get(1)
    if study.errors:
        raise ValueError(study.errors)
    names = {i: study.scene.nodes[i][0]['name'] for i in raw}
    names[-1] = 'background'
    face_id = study.face_id
    P = {i: ((v-O)/D, f) for i, (v, f) in raw.items()}
    face, tri = P[face_id]
    H = -face[:, 1].min()
    mats = study.scene.source.doc['materials']
    solids, strokes = [], []
    for i, part in P.items():
        p, f = part
        if p[:,1].max() < -max(Q)*H or p[:,1].min() > -min(Q)*H:
            continue
        contracts = {(mats[info['material']].get('alphaMode','OPAQUE'),
                      mats[info['material']].get('doubleSided', False))
                     for *_, info in study.scene.parts[i]}
        if names[i].startswith('Cornea.') and contracts == {('BLEND', False)}:
            continue
        pen = names[i].startswith('Stroke.')
        if contracts != {('OPAQUE', not pen)}:
            raise ValueError('Unrecognized material contract: '+names[i])
        (strokes if pen else solids).append((i,part))
    body, hull = merge(solids), merge(strokes)
    v, t, tags = study.panels(raw)[0]
    facial = (v-O)/D, t, tags
    ears = merge([(study.ids['Ear.'+s],P[study.ids['Ear.'+s]]) for s,_ in SIDES])
    eye_ids = [face_id, *study.globe_types]
    half = int(np.ceil(SCALE * max(np.max(abs(p[:,0])) for p in (body[0], hull[0])))) + 3
    names_seen = set()
    def x(i):
        return float((i-half)/SCALE)

    def isolate(q):
        y = -q*H
        def scan(layer, cull=False):
            owner, depth = front_map(*layer,(half*2+1,1),SCALE,[half,y*SCALE],front_only=cull)
            return owner[0],depth[0]
        base, depth = scan(body)
        pen, pdepth = scan(hull,True)
        front = np.where(pdepth > depth, pen, base)-1
        base -= 1
        ear = scan(ears)[0]-1
        head, head_z = scan(facial)
        opening = np.isin(front,eye_ids)
        naked = np.isin(base,eye_ids)
        names_seen.update(np.unique(front).tolist())
        names_seen.update(np.unique(base).tolist())
        # Exact, uncropped section on the outer Face, excluding the orbital cups.
        outer = np.flatnonzero(~study.wall)
        cut, support = section(face,tri[outer],[0.,1.,0.],y)
        contour = cut.reshape(-1,3)
        changes = np.r_[0,np.flatnonzero(np.diff(front))+1,len(front)]
        runs = [[x(i-.5),x(j-.5),int(front[i])] for i,j in zip(changes[:-1],changes[1:])
                if front[i]!=-1 and x(i)<=1.2 and x(j-1)>=-1.2]

        def side_row(side, sign):
            order = np.arange(half,half+sign*(half+1),sign)
            def outermost(mask):
                ids = np.flatnonzero(mask[order])
                return int(order[ids[-1]]) if len(ids) else None
            def count(ids):
                return {names[int(k)]:n/SCALE for k,n in Counter(ids.tolist()).items()}
            # The outermost facial run is deliberate: a small fringe can cross
            # the brow before the actual lateral cut, especially above the eye.
            j = outermost(naked)
            k = outermost(opening)
            if j is None or k is None:
                return None
            pick = int(np.argmax(sign*contour[:,0]))
            bare = float(contour[pick,0])
            uninked = x(j+.5*sign)
            visible = x(k+.5*sign)
            adjacent = int(front[k+sign])
            name = names[adjacent]
            pen_span = 0.
            if name.startswith('Stroke.'):
                seq = front[k+sign::sign]
                pen_span = float(np.flatnonzero(seq!=adjacent)[0]/SCALE)
            edge = visible + sign*.5*pen_span
            blocked = sign*(bare-uninked)>1./SCALE
            kind = 'skin'
            if blocked or (name.startswith('Stroke.') and name!='Stroke.Face' and 'hair' in classify(name)):
                kind = 'hair' if 'hair' in classify(name) else classify(name)
            e = outermost((head>=EYE[side]) & (head<EYE[side]+4))
            face_only_x = e if e is None else x(e+.5*sign)
            p0 = outermost(head>0)
            owner_at_bare = names[int(front[p0])]
            z_offset = float(max(depth[p0],pdepth[p0])-head_z[p0])
            # Ear support is measured only where the actual isolated mesh has a hit.
            ear_i = study.ids['Ear.'+side]
            at_ear = ear==ear_i
            ear_report = None
            if at_ear.any():
                ii = np.flatnonzero(at_ear)
                ear_report = dict(x_D=[x(ii[0]-.5),x(ii[-1]+.5)],owners_D=count(front[ii]))
            # Distinguish a backed hair mass from a true cut into the cheek.
            covered = (head>0) & ~opening
            by = count(front[order][covered[order]])
            return dict(bare_D=bare,bare_z_D=float(contour[pick,2]),bare_triangle=int(outer[support[pick//2]]),
                        bare_U=bare*D,uninked_D=uninked,visible_D=visible,edge_D=edge,
                        radius_D=sign*edge,cut_D=sign*(bare-edge),kind=kind,
                        surface_censored=blocked,body_adjacent=names[int(base[j+sign])],
                        adjacent=name,role=classify(name),line_width_D=pen_span,
                        front_at_bare=owner_at_bare,front_minus_face_z_D=z_offset,occluded_span_by_node_D=by,
                        aperture_x_D=face_only_x,
                        visible_margin_D=None if e is None else sign*(edge-face_only_x),
                        ear=ear_report)
        row = dict(q=q,y_D=float(y),y_U=float(y*D+O[1]),
                   **{side:side_row(side,sign) for side,sign in SIDES})
        if all(row[s] is not None for s,_ in SIDES):
            for label in ('bare','uninked','visible','edge'):
                row[label+'_width_D'] = row['L'][label+'_D']-row['R'][label+'_D']
        row['front_runs_D'] = runs
        return row

    rows = [isolate(q) for q in Q]
    corners = {}
    for side,sign in SIDES:
        idx = int(study.aperture[side][0,-1])
        xy = face[idx]
        line = isolate(-xy[1]/H)
        owner = line[side]
        corners[side] = dict(outer_face_row=idx,xyz_D=xy.tolist(),q=line['q'],
            edge_D=owner['edge_D'],kind=owner['kind'],adjacent=owner['adjacent'],
            clear_to_edge_D=sign*(owner['edge_D']-xy[0]),clear_to_bare_D=sign*(owner['bare_D']-xy[0]))
    return dict(frame=1,origin_U=O.tolist(),D_U=D,H_U=H*D,H_D=H,step_D=1./SCALE,
        nodes={str(k):dict(name=names[k],role=classify(names[k])) for k in sorted(names_seen)},
        notes=[
            'F1 delivered mesh. Head X right, Y up; q increases down from the neutral corneal chord midpoint toward the lowest Face Y. R is screen left, L screen right.',
            'Side values are signed X relative to origin in measured frontal D, except radius_D, cut_D, margins and widths. bare_U is relative X in native U; y_U is absolute.',
            'bare: exact Face Y-section extremum without ears, neck, eyes, or hair. uninked: first-hit surface edge including occluders before outlines. visible: last facial pixel edge with one-sided ink. edge: midpoint of the adjoining outline, if present.',
            'Class hair denotes an occluded boundary; surface_censored requires a physical occluder before the outlines. Positive cut_D means inward of the naked edge. A negative value can be the outer half-width of the ink.',
            'Eye whites, globes and Face count as one facial field. Transparent cornea excluded. Outer lateral edge, not inner fringe. aperture_x_D is outermost unoccluded cup or globe hit in the head-only pass. Ear owners are first hits over its separately sampled projected extent.',
            'front_runs_D: [left edge, right edge, GLB node index], opaque and front-facing ink, intersecting the +/-1.2 D inspection band. Unseen internal strips are not measured as a width reduction.',
            'An X sample is 1/16384 D. Width estimates on visible masks use outer cell edges; no assertion about sub-grid strands. No registration or shape fitting.'
        ],outer_corners=corners,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    result=measure(Study(read(args.plan),args.glb))
    save(args.out,result)
    for r in result['rows']:
        print(r['q'],r.get('bare_width_D'),r.get('edge_width_D'),*(r[s]['adjacent'] if r[s] else None for s,_ in SIDES))
