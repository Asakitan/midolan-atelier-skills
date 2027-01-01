"""Gentian: fixed-scale rear and facing-right garment checks on actual F1 triangles.

python -B shape_check.py PLAN.json Gentian.glb verification.json --out NEW.json
One registered horizontal shift per view; no fitting, raster threshold or rescaling.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(PAIR/'anime-character-drawing/scripts'),str(PAIR/'lowpoly-character/scripts')]
from charbuild.observatory import Edition, layout, read, save, rotation
from charbuild.visibility import section


ROWS=(246,316,390,475,635,733,842)
LIMITS=dict(boundary_rms_H=.012,boundary_p95_H=.025,anchors_rms_H=.018,sole_U=1.5)
PARTS={'puff':('Puff.',),'waist':('Bodice.','Corset.'),'skirt':('Tier.',),
       'calf':('Calf.',),'boot':('Boot.','Buckle.')}
PARTS.update(puff_sleeves=PARTS['puff'],waistband=PARTS['waist'],
             calves=PARTS['calf'],boots=PARTS['boot'])


def ranges(start,end):
    """Vectorized (row, column) for all half-open integer runs."""
    count=end-start
    i=np.repeat(np.arange(len(count)),count)
    return i,np.arange(len(i))+(end-np.cumsum(count))[i]


def layers(seg,tag,nbody):
    """Exact 1-D depth envelope of triangle cuts. Last labels are hair.

    Sort all endpoints AND all interior intersections between depth lines.
    A midpoint then identifies the nearest owner throughout its open interval.
    """
    order=np.argsort(seg[:,:,0],axis=1)
    left,right=seg[np.arange(len(seg))[:,None],order].transpose(1,0,2)
    keep=np.flatnonzero(right[:,0]-left[:,0]>1.e-9)
    ix=keep[np.argsort(left[keep,0])]
    if not len(ix):
        raise ValueError('No triangle cut at the requested station')
    (x,z),(r,w),tag=left[ix].T,right[ix].T,tag[ix]
    slope=(w-z)/(r-x)
    # Pairs overlap where j starts to the right of i but before i ends.
    i,j=ranges(np.arange(1,len(x)+1),np.searchsorted(x,r))
    ok=(tag[i]!=tag[j]) & (slope[i]!=slope[j])
    i,j=i[ok],j[ok]
    t=x[j]+(z[j]-z[i]-slope[i]*(x[j]-x[i]))/(slope[i]-slope[j])
    cuts=np.unique(np.r_[x,r,t[(x[j]<t)&(t<np.minimum(r[i],r[j]))]])
    mid=(cuts[1:]+cuts[:-1])*.5
    i,j=ranges(np.searchsorted(mid,x),np.searchsorted(mid,r))
    depth=z[i]+slope[i]*(mid[j]-x[i])
    def owners(eligible):
        top=np.full(len(mid),-np.inf)
        np.maximum.at(top,j[eligible],depth[eligible])
        visible=eligible&(depth==top[j])
        label=np.zeros(len(mid),int)
        label[j[visible]]=tag[i[visible]]
        return label
    return cuts,owners(tag[i]<=nbody),owners(np.ones(len(i),bool))


def runs(edges,mask):
    """Keep gaps between calves, openings under the boot and arm occlusions."""
    changes=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    lines=[]
    for u,v in edges[changes].reshape(-1,2):
        if v-u<=1.e-7:
            continue
        if lines and u-lines[-1][1]<=1.e-7:
            lines[-1][1]=v
        else:
            lines.append([u,v])
    return lines


def ends(r):
    return [r[0][0],r[-1][1]] if r else [None,None]


def low(p,eps):
    """Extreme height and centre of the *projected* contact interval."""
    h=p[:,1].max()
    x=p[p[:,1]>=h-eps,0]
    return [(x.min()+x.max())*.5,h]


class View:
    def __init__(self,ed,frame,book,rear,v0):
        self.rear,self.v0,self.eps=rear,v0,ed.epsilon
        self.yaw=180 if rear else 90
        self.sheet=book['P3' if rear else 'P4b']
        self.marks=self.sheet['marks']
        rot=rotation(self.yaw)
        if rear:
            name='sole_mid'
            ref=self.marks[name][0]
            point=np.mean([low((frame['Boot.Heel.'+s][0]@rot.T)*[1,-1,1],self.eps)
                           for s in 'LR'],axis=0)
        else:
            name='P4.pupil.R'
            ref=book['P4']['marks']['pupil.R'][0]
            point=(ed.centres['R']@rot.T)[:2]*[1,-1]
        self.offset=ref[0]-point[0]
        self.control=dict(name=name,source=ref,projected=point+[self.offset,v0],
                          vertical_residual_only=point[1]+v0-ref[1])
        # The decorative inverted hull is not a second garment.
        # Retain the actual puff, appliques, raised seams and projecting ties.
        body=sorted(k for k in frame if not k.startswith('Stroke.') and ed.carrier(k)=='Base')
        self.nbody=len(body)
        self.names=['']+body+ed.hair
        self.points={k:(frame[k][0]@rot.T)*[1,-1,1]+[self.offset,v0,0] for k in self.names[1:]}
        self.p,self.f,self.tag=layout(*[(self.points[k],frame[k][1],i)
                                         for i,k in enumerate(self.names[1:],1)])

    def cut(self,at,axis=1):
        q,ix=section(self.p,self.f,np.eye(3)[axis],at)
        seg=q[:,:,[1-axis,2]]
        return layers(seg,self.tag[ix],self.nbody)

    def select(self,prefix):
        return np.array([k.startswith(prefix) for k in self.names])

    def row(self,row):
        x,body,all_hits=self.cut(row['v'])
        named=self.select(PARTS[row['part']])
        want=named[body] if self.rear else body!=0
        actual=runs(x,want)
        full=named[all_hits] if self.rear else (all_hits>0)&(all_hits<=self.nbody)
        exposed=runs(x,full)
        pred=ends(actual)
        residual=[None if u is None or target is None else float(u-target)
                  for u,target in zip(pred,row['outer'])]
        label=[]
        for j,q in enumerate(pred):
            if q is None:
                label.append(None)
            else:
                i=np.searchsorted(x,q)-j
                label.append(self.names[body[i]])
        named_spans=runs(x,named[body])
        source=row['segments']
        paired=(np.subtract(named_spans,source).tolist() if len(named_spans)==len(source) else None)
        both=all(e is not None for e in residual)
        return dict(v=row['v'],part=row['part'],radius_px=row['radius'],
               n_read=sum(e is not None for e in residual),
               midpoint_shift_U=np.mean(residual) if both else None,
               width_error_U=residual[1]-residual[0] if both else None,
               source_outer=row['outer'],model_outer=pred,owner=label,delta_u=residual,
               source_named=source,visible_named=named_spans,named_delta_u_if_paired=paired,
               visible_dressed=runs(x,body>0),with_hair_occlusion=exposed,
               visible_trim=runs(x,self.select(('Brooch.','Button.','Pearls.'))[body]))

    def piping(self):
        """Read a sewn line at the observation column, not the hidden waist."""
        u=self.marks['waist_bottom'][0][0]
        y,body,_=self.cut(u,axis=0)
        spans=runs(y,self.select('Corset.Hem')[body])
        return [u,np.mean(spans[0])] if len(spans)==1 else None

    def extreme(self,prefix,side=None):
        """Read the exact low support, then verify visibility just inside it."""
        p=np.vstack([q for k,q in self.points.items() if k.startswith(prefix)])
        if side:
            p=p[p[:,0]<self.offset] if side=='L' else p[p[:,0]>self.offset]
        u,v=low(p,self.eps)
        # The tangent itself may cover zero area. The probe is not the score.
        x,body,_=self.cut(v-2*self.eps)
        exposed=runs(x,self.select(prefix)[body])
        return [u,v] if any(a-self.eps<=u<=b+self.eps for a,b in exposed) else None

    def anchors(self):
        predicted={'waist_bottom':self.piping(),'hem':self.extreme('Tier.Lining')}
        extra={}
        if self.rear:
            for s in 'LR':
                predicted['fingertip.'+s]=self.extreme('Glove.'+s)
                predicted['sole.'+s]=self.extreme('Boot.Heel.'+s)
                extra['hem.'+s]=self.extreme('Tier.Lining',s)
            u=self.marks['hem.center'][0][0]
            y,body,_=self.cut(u,axis=0)
            spans=runs(y,self.select('Tier.Lining')[body])
            extra['hem.center']=[u,spans[-1][1]] if spans else None
        else:
            predicted['fingertip']=self.extreme('Glove.')
            predicted['sole']=self.extreme('Boot.Last.')
            extra['heel']=self.extreme('Boot.Heel.')
        def compare(points):
            out={}
            for name,xy in points.items():
                obs=self.marks.get(name)
                target=None if obs is None else obs[0]
                d=None if target is None or xy is None else np.subtract(xy,target)
                out[name]=dict(source=target,model=xy,delta_uv=d,
                               radius_px=None if obs is None else obs[1])
            return out
        return compare(predicted),compare(extra)


def distribution(errors,H):
    values=np.abs([v for v in errors if v is not None])
    result=dict(n=len(values),missing=len(errors)-len(values))
    for name,value in [('rms',lambda a:np.sqrt(np.mean(a*a))),
                       ('p95',lambda a:np.percentile(a,95)),('max',np.max)]:
        result[name+'_U']=value(values) if len(values) else None
        result[name+'_H']=result[name+'_U']/H if len(values) else None
    return result


def score(rows,anchors,H):
    samples=[(r['v'],side,r['owner'][j],err) for r in rows
             for j,(side,err) in enumerate(zip(('left','right'),r['delta_u']))
             if r['source_outer'][j] is not None]
    boundary=distribution([s[-1] for s in samples],H)
    boundary['unreadable']=2*len(rows)-len(samples)
    worst=max((s for s in samples if s[-1] is not None),key=lambda s:abs(s[-1]),default=None)
    if worst:
        boundary['largest']=dict(zip(('v','edge','owner','delta_U'),worst))
    dv={k:None if a['delta_uv'] is None else a['delta_uv'][1] for k,a in anchors.items()}
    heights=distribution(list(dv.values()),H)
    heights['largest']=max((k for k,v in dv.items() if v is not None),
                           key=lambda k:abs(dv[k]),default=None)
    sole=distribution([v for k,v in dv.items() if k.startswith('sole')],H)
    flags=[]
    if boundary['missing'] or heights['missing']:
        flags.append('missing')
    for key,x in [('boundary_rms_H',boundary['rms_H']),('boundary_p95_H',boundary['p95_H']),
                  ('anchors_rms_H',heights['rms_H']),('sole_U',sole['max_U'])]:
        if x is None or x>LIMITS[key]:
            flags.append(key)
    return dict(boundary=boundary,anchor_v=heights,sole_peak_U=sole['max_U'],flags=flags)


def measure(view,H):
    if (tuple(row['v'] for row in view.sheet['fixed'])!=ROWS or
            any(len(row['outer'])!=2 for row in view.sheet['fixed'])):
        raise ValueError('Missing or reordered fixed stations')
    rows=[view.row(q) for q in view.sheet['fixed']]
    anchors,extra=view.anchors()
    rule='visible named part' if view.rear else 'all dressed including attachments'
    return dict(yaw=view.yaw,u0=view.offset,v0=view.v0,horizontal_only=view.control,
                outer_rule=rule,rows=rows,anchors=anchors,diagnostics=extra,
                **score(rows,anchors,H))


def support(ed,parts):
    d=ed.plan['design']
    plane=d['axes']['v0']-d['floor']
    contacts={}
    for side in 'LR':
        for item in ('Heel','Last'):
            k='Boot.'+item+'.'+side
            p,f=parts[k]
            dy=p[:,1]-plane
            on=abs(dy)<=ed.epsilon
            tri=p[f[on[f].all(axis=1)]]
            u,v,w=tri.transpose(1,0,2)
            area=.5*abs(np.cross(v-u,w-u)[:,1]).sum()
            contacts[k]=dict(gap_U=dy.min(),area_U2=area,n_triangles=len(tri),
                contact_xz_U=[p[on][:,[0,2]].min(0),p[on][:,[0,2]].max(0)] if on.any() else None)
    lowest=min(p[:,1].min() for p,f in parts.values())
    ok=(lowest>=plane-ed.epsilon and
        all(abs(c['gap_U'])<=ed.epsilon for c in contacts.values()))
    return dict(ok=ok,plane_y_U=plane,float_epsilon_U=ed.epsilon,
                minimum_gap_U=lowest-plane,contacts=contacts,
                actual_height_U=parts['Coif.Crown'][0][:,1].max()-lowest)


def inspect(plan,glb,book):
    ed=Edition(plan,glb)
    parts=ed.frame(1)
    if plan['id']!='Gentian' or any(len(np.unique(f))!=len(p) for p,f in parts.values()):
        raise ValueError('Expected the referenced Gentian meshes')
    if any(book[k]['id']!=k for k in ('P3','P4','P4b')):
        raise ValueError('Verify the rear and right-profile sheet IDs')
    if np.max(abs(parts['Globe.R'][0]-ed.rest['Globe.R'][0]))>ed.epsilon:
        raise ValueError('F1 must carry the neutral right iris used for registration')
    d=plan['design']
    H=d['floor']-d['cap']
    feet=support(ed,parts)
    if H<=0:
        raise ValueError('Invalid cap-to-sole ruler')
    feet['ruler_delta_U']=feet['actual_height_U']-H
    feet['ok']=feet['ok'] and abs(feet['ruler_delta_U'])<=ed.epsilon
    views,alt={},{}
    for key in ('P3','P4b'):
        rear=key=='P3'
        front,side=d['axes']['v0'],d['axes']['side_v0']
        primary,other=(front,side) if rear else (side,front)
        views[key]=measure(View(ed,parts,book,rear,primary),H)
        alt[key]=measure(View(ed,parts,book,rear,other),H)
    ok=feet['ok'] and not any(v['flags'] for v in views.values())
    return dict(schema='gentian-shape/1',ok=ok,height_U=H,limits=LIMITS,support=feet,
        views=views,alternate_vertical=alt,notes=[
        'One sheet pixel per U. Signed residuals are model minus original, u right and v down.',
        'F1 triangle sections, no outline hull. First hit resolves garment overlap. Hair is excluded; its occlusion is separately reported.',
        'Row score uses the two observed outer endpoints only. Named segments preserve holes; unmatched segment sets are not paired.',
        'Height score uses visible belt piping at the marked u, lowest glove tips, lowest blue hem and heel/fore-sole contacts.',
        'Anchor u is diagnostic. Global hem minima can swap scallops and sole contacts are intervals.',
        'Ground clearance uses the physical plane on the front scale. Only GLB transport epsilon is allowed.',
        'P95 is the linearly interpolated percentile of absolute errors. Read radii do not discount errors.',
        'alternate_vertical exchanges the frozen front and side heights only; it never determines a pass.'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('verification',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.out.exists():
        cli.error('Choose a new report path')
    out=inspect(read(args.plan),args.glb,read(args.verification))
    save(args.out,out)
    for key,v in out['views'].items():
        print(key,'edge RMS, P95:',v['boundary']['rms_U'],v['boundary']['p95_U'],
              'anchor RMS:',v['anchor_v']['rms_U'],'sole max:',v['sole_peak_U'],v['flags'])
        print('largest row error:',v['boundary'].get('largest'),'largest height error:',
              v['anchor_v']['largest'])
    print('ground clearance:',out['support']['minimum_gap_U'],'U',out['support']['ok'])
    return int(not out['ok'])


if __name__=='__main__':
    raise SystemExit(main())
