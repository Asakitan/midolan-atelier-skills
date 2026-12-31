"""Evidence for Kite only: check the delivered animation, not the input recipe.

python -B audit.py PATH/plan.json PATH/Kite.glb --out NEW_FOLDER
Uses NumPy, SciPy, Numba and Pillow. No Blender or web connection.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
PAIR=HERE.parents[2]
sys.path[:0]=[str(HERE),str(PAIR/'lowpoly-character/scripts'),str(PAIR/'anime-character-drawing/scripts'),
              str(PAIR/'anime-character-drawing/examples')]
from charfit.camera import rotation
from charfit.eyes import aim, sphere_from_samples
from charfit.marks import unpack
from charbuild.delivery import read_scene
from charbuild.lidfit import morph_tracks, projected_area_minimum, triangle_bounds
from charbuild.surfaces import first_hit, closest_point
from charbuild.visibility import aperture_strip, bed_profile, front_map, closed_surface, head_window
from cage import head
from windows import targets, closure


# Style targets are reference proportions, not physical safety limits. Allow
# one tenth of THIS design's canthus span on depth. See the paired study.
PROFILE, EXCESS, RISE = .0849, -.0132, .0317
VIEWS=[(a,0,0) for a in (0,-30,30,-45,45,-60,60,-90,90)]+[(0,21,0),(0,-21,0),(29,13,-12)]
POSES=(1,7,9,18,26,29,31,35,43,55,67,79,91)
# Nearest body tag. The tissue of the socket continues to the back of each globe.
SKIN,INK,HAIR=1,2,3
EYE={'R':10,'L':20}  # +0 cup, +1 exposed globe white, +2 iris, +3 pupil


def style_check(rec,span,limits=None):
    if limits is not None:
        def within(name):
            lo,hi=limits[name]
            return lo<=rec[name]<=hi
        return dict(profile=within('profile_gap_ratio'),seat=within('front_excess_ratio'),
                    curved_cap=within('cap_rise_ratio'))
    allowed=.10*span/rec['face_width']
    return dict(profile=abs(rec['profile_gap_ratio']-PROFILE)<=allowed,
                seat=abs(rec['front_excess_ratio']-EXCESS)<=allowed,
                curved_cap=abs(rec['cap_rise_ratio']/RISE-1.)<=.23)


def _tags(scene,node):
    materials=scene.source.doc['materials']
    return np.concatenate([np.full(len(f),materials[info['material']]['name'])
                           for _,f,_,_,info in scene.parts[node]])


def _pose_cloud(world,parts,head_id,neutral,unit):
    # Compare in the head's own coordinates, not the world frame of the turn.
    h=world[head_id]@np.linalg.inv(neutral[head_id])
    inv=np.linalg.inv(h)
    return h,{i:((v@inv[:3,:3].T+inv[:3,3])/unit,f) for i,(v,f) in parts.items()}


class Study:
    """The name map and reference measurements below belong to this rig alone."""
    def __init__(self,plan,path):
        self.plan=plan
        self.diagonals=plan['design'].get('diagonals')
        self.settle=plan['design'].get('settle',0.)
        self.poses=sorted((*POSES,52,70)) if self.diagonals else POSES
        if self.settle:
            self.poses=sorted((*self.poses,49))
        self.scene=read_scene(path)
        self.unit=plan['meters_per_unit']
        self.limits=plan['design'].get('calibration',{}).get('eye_ranges')
        self.ids={v[0]['name']:k for k,v in self.scene.nodes.items()}
        self.neutral,self.rest=self.scene.sample()
        self.face_id=self.ids["Face"]
        self.head_id=self.ids["Head"]
        x,self.tri=self.rest[self.face_id]
        self.xyz=x/self.unit
        self.width=float(np.ptp(self.xyz[:,0]))
        self.eps=3.e-5*self.width     # float transport, not a style test
        self.errors=list(self.scene.report['errors'])
        self.material_check()
        self.base,_,_,_,self.spans=head(plan)
        err,self.bind=cKDTree(self.base).query(self.xyz)
        if err.max()>self.eps or len(np.unique(self.bind))!=len(self.base):
            raise ValueError("Face bind differs from plan or export dropped vertices")
        self.ordered=np.empty(len(self.base),int)
        self.ordered[self.bind]=np.arange(len(self.bind))
        tags=_tags(self.scene,self.face_id)
        self.material=tags
        self.wall=np.isin(tags,['water','water_fold'])
        self.bits=np.where(tags=='Lid ink',INK,SKIN)
        self.cage=closed_surface(self.bind[self.tri],len(self.base))
        if self.cage['unpaired'] or self.cage['euler']!=2 or self.cage['unused']:
            self.errors.append('Broken or unexpected head topology at bind')
        self.poles={}
        self.eyes={}
        self.aperture={}
        self.globe_types={}
        for name,record in plan['eyes'].items():
            eye,lids,ri,rp=unpack(record)
            self.eyes[name]=eye
            gid=self.ids['Globe.'+name]
            p,f=self.rest[gid]
            p=p/self.unit
            self.poles[name]=int(np.argmax((p-eye.center)@eye.mount))
            c,r,rms,_=sphere_from_samples(p)
            if np.linalg.norm(c-eye.center)>self.eps or abs(eye.radius-r)>self.eps or rms>self.eps:
                raise ValueError("Exported globe does not fit the specified sphere")
            distances=(p[f].mean(1)-c)@eye.mount
            self.globe_types[gid]=EYE[name]+np.where(distances>=np.sqrt(r*r-rp*rp),3,
                                           np.where(distances>=np.sqrt(r*r-ri*ri),2,1))
            ix,_,_=self.spans[name]
            incident=np.isin(self.bind[self.tri],ix).any(1)
            self.bits[self.wall & incident]=EYE[name]
            # The true shared opening consists of the edges between the outer
            # skin/ink and the cup; no angle- or screenshot-dependent threshold.
            edge=set(self.bind[self.tri[self.wall & incident]].ravel())
            edge.intersection_update(self.bind[self.tri[~self.wall]].ravel())
            loop=np.array([j for j in ix if j in edge])
            if len(loop)<6 or len(loop)%2 or not np.array_equal(loop,ix[:len(loop)]):
                raise ValueError("Unexpected rim topology")
            n=len(loop)//2
            self.aperture[name]=self.ordered[np.stack((loop[:n+1],np.r_[loop[0],loop[:n-1:-1]]))]
        if not np.array_equal(self.bits>=10,self.wall):
            raise ValueError("Unmapped socket surface")

    def material_check(self):
        doc=self.scene.source.doc
        for m in doc['materials']:
            if 'KHR_materials_unlit' not in m.get('extensions',{}):
                self.errors.append(m['name']+': not delivered unlit')
            if m['name']=='Tint':
                alpha=m['pbrMetallicRoughness']['baseColorFactor'][3]
                if m.get('alphaMode')!='BLEND' or not 0.<alpha<.05 or m.get('doubleSided'):
                    self.errors.append('Kite shell lost its tint or backface culling')
            elif m.get('alphaMode','OPAQUE')!='OPAQUE':
                self.errors.append(m['name']+': unintended transparency')

    def get(self,frame):
        world,parts=self.scene.sample(0,frame/24.)
        h,local=_pose_cloud(world,parts,self.head_id,self.neutral,self.unit)
        return world,h,local

    def shell(self,name,rec):
        """Check the second surface independently from the painted sphere."""
        e=self.eyes[name]
        iris=rec['iris_radius']
        cap=self.rest[self.ids['Cornea.'+name]][0]/self.unit
        globe=self.rest[self.ids['Globe.'+name]][0]/self.unit
        offset=cap-e.center
        norm=np.linalg.norm(offset,axis=1)
        base=e.center+e.radius*offset/norm[:,None]
        dist,idx=cKDTree(globe).query(base)
        level=np.sqrt(e.radius**2-iris**2)
        axis=(base-e.center)@e.mount
        edge=np.abs(axis-level)<=self.eps
        thickness=norm-e.radius
        intended=self.plan['design']['cornea_u']
        error=thickness-intended*np.clip((axis-level)/(e.radius-level),0.,1.)**2
        if (axis.min()<level-self.eps or not np.any(edge) or np.max(abs(thickness[edge]))>self.eps
                or np.max(dist)>self.eps or np.max(abs(error))>self.eps
                or abs(thickness.max()-intended)>self.eps or intended<=self.eps):
            self.errors.append(f'{name}: inspect the corneal roll and rim')
        if np.linalg.norm(globe[self.poles[name]]-globe[idx[np.argmax(axis)]])>self.eps:
            self.errors.append(name+': mismatched coloured and clear poles')
        rec.update(corneal_thickness_u=float(thickness.max()),
                   corneal_front_z=cap[:,2].max(),ring_join_error_u=max(abs(thickness[edge])),
                   corneal_pole_u=cap[thickness.argmax()].tolist(),
                   shell_profile_gap_u=rec['profile_z']-cap[:,2].max(),
                   shell_excess_u=cap[:,2].max()-rec['reference_z'],
                   pigment_front_z_mesh=float(globe[idx,2].max()))

    def within_profile(self,gap,span):
        if self.limits is None:
            return abs(gap/self.width-PROFILE)<=.10*span/self.width
        lo,hi=self.limits['profile_gap_ratio']
        return lo<=gap/self.width<=hi

    def geometry(self):
        """Check signed triangle distances, rim travel and placement."""
        rec={}
        for name,e in self.eyes.items():
            iris=self.plan['eyes'][name]['iris']
            width=abs(e.corners[1,0]-e.corners[0,0])
            # Exclude the recessed wall when bracketing the cheek and forehead.
            q=bed_profile(self.xyz,self.tri[~self.wall],e.center,e.radius,iris,e.mount,[.12*self.width]*2)
            self.shell(name,q)
            q['style']=style_check(q,width,self.limits)
            q['style']['outer_profile']=self.within_profile(q['shell_profile_gap_u'],width)
            if not all(q['style'].values()):
                self.errors.append(f'{name}: revisit orbital depth')
            ix,levels,deltas=self.spans[name]
            moves=np.isin(self.bind[self.tri],ix).any(1)
            outside=self.tri[moves & ~self.wall]
            samples=[]
            # At F27..31 the upper and lower lid travel through every corrective knot.
            for k in range(len(levels)):
                _,_,p=self.get(27+4*levels[k])
                samples.append(p[self.face_id][0])
            low=high=area=np.inf
            for a,b in zip(samples,samples[1:]):
                lo,hi=triangle_bounds(a,b,self.tri,e.center,e.radius,steps=16)
                low=min(low,lo.min())
                high=min(high,hi.min())
                area=min(area,projected_area_minimum(a,b,outside)[0].min())
            ends=np.stack([a[self.aperture[name]] for a in samples])
            edge_gaps=np.linalg.norm(ends-e.center,axis=-1)-e.radius
            shut=np.linalg.norm(ends[-1,0]-ends[-1,1],axis=-1)
            agreement=np.linalg.norm(ends[:,0,[0,-1]]-ends[:,1,[0,-1]],axis=-1)
            q.update(signed_mesh_clearance_interval_u=[low,high],min_chart_area_u2=area,
                     rim_distance_u=[edge_gaps.min(),edge_gaps.max()],max_shut_gap_u=shut.max(),
                     corner_gap_u=agreement.max(),canthi_u=ends[0,0,[0,-1]].tolist(),
                     corner_dy_u=(ends[-1,0,[0,-1],1]-ends[0,0,[0,-1],1]).tolist(),
                     rim_open_u=ends[0].tolist(),rim_closed_u=ends[-1].tolist())
            # A rotating cap never leaves the concentric containing ball.
            # Subtract its full height, not merely the dot product with +Z.
            q['cap_clearance_lower_u']=low-q['corneal_thickness_u']-self.eps
            if (q['cap_clearance_lower_u']<=0 or area<=0 or max(shut.max(),agreement.max())>self.eps
                    or np.any(np.array(q['corner_dy_u'])>=0.)):
                self.errors.append(f'{name}: uncertain eyelid clearance, fold or closure gap')
            pt,dist,face,_=closest_point(e.center[None],self.xyz,self.tri)
            q['nearest_face_at_rest']=int(face[0])
            q['nearest_point_at_rest_u']=pt[0].tolist()
            q['nearest_signed_gap_at_rest_u']=float(dist[0]-e.radius)
            rec[name]=q
        return rec

    def motion(self):
        """Evaluate actual GLB half ticks, keeping the bind correspondence."""
        max_skin=max_pivot=max_orbit=max_axis=max_chart=max_shell=0.
        count=0
        for f in np.arange(1.,97.01,.5):
            world,h,local=self.get(f)
            ref=self.base.copy()
            for name,e in self.eyes.items():
                joint=self.ids['Eye.'+name]
                center=world[joint][:3,3]/self.unit
                expected=h[:3,:3]@e.center+h[:3,3]/self.unit
                max_pivot=max(max_pivot,np.linalg.norm(center-expected))
                globe=local[self.ids['Globe.'+name]][0]
                max_orbit=max(max_orbit,abs(np.linalg.norm(globe-e.center,axis=1)-e.radius).max())
                turn=world[joint]@np.linalg.inv(self.neutral[joint])
                relative=h[:3,:3].T@turn[:3,:3]
                chart=globe[self.poles[name]]-e.center
                max_chart=max(max_chart,np.linalg.norm(chart-e.radius*(relative@e.mount)))
                dome=local[self.ids['Cornea.'+name]][0]
                rest=self.rest[self.ids['Cornea.'+name]][0]/self.unit-e.center
                max_shell=max(max_shell,np.linalg.norm((dome-e.center)-rest@relative.T,axis=1).max())
                idx,levels,deltas=self.spans[name]
                alpha=closure(f,name,self.settle)
                ref[idx]+=np.tensordot(morph_tracks(levels,alpha),deltas,axes=1)
                # Test both finite fixation and head-local stop commands at their keys.
                if f in (1,9,18,26,31,35,49,55,67,79,91,97) or (self.diagonals and f in (52,70)):
                    ray=turn[:3,2]
                    goal=(aim(center,target=self.plan['design']['target_head_u']) if 18<=f<=35
                          else h[:3,:3]@rotation(*targets(f,self.diagonals))[:,2])
                    angular=np.arctan2(np.linalg.norm(np.cross(ray,goal)),ray@goal)
                    max_axis=max(max_axis,float(np.degrees(angular)))
            max_skin=max(max_skin,np.linalg.norm(local[self.face_id][0]-ref[self.bind],axis=1).max())
            count+=1
        if max(max_skin,max_orbit,max_pivot,max_chart,max_shell)>self.eps or max_axis>.02:
            self.errors.append('Exported keys, pivot or gaze direction differ from the design')
        return dict(half_ticks=count,max_skin_error_u=max_skin,max_pivot_error_u=max_pivot,
                    max_radius_error_u=max_orbit,peak_aim_error_deg=max_axis,
                    max_pigment_pole_error_u=max_chart,max_cornea_error_u=max_shell)

    def panels(self,part):
        """Assemble real body triangles and diagnostic-only aperture strips."""
        groups=[[],[],[],[],[]]  # skull & globes; virtual doors; clothing/hair; hulls; clear layer
        face=part[self.face_id][0]
        labels=self.bits.copy()
        centers=face[self.tri].mean(1)
        labels[(labels==SKIN)&(abs(centers[:,0])<.088*self.width)&(centers[:,2]>0)]=4
        groups[0].append((face,self.tri,labels))
        for name,eye in self.eyes.items():
            gid=self.ids['Globe.'+name]
            groups[0].append((*part[gid],self.globe_types[gid]))
            a,b=face[self.aperture[name]]
            if np.linalg.norm(a-b,axis=-1).max()>self.eps:
                grid,tri=aperture_strip(a,b)
                groups[1].append((grid,tri,np.full(len(tri),EYE[name])))
        for i,(p,f) in part.items():
            k=self.scene.nodes[i][0]['name']
            if k.startswith('Cornea.'):
                groups[4].append((p,f,np.full(len(f),EYE[k[-1]])))
            elif k.startswith('Stroke.'):
                groups[3].append((p,f,np.full(len(f),5)))
            elif i!=self.face_id and i not in self.globe_types:
                groups[2].append((p,f,np.full(len(f),HAIR)))
        def join(q):
            if not q:
                return None
            offset=np.cumsum([0]+[len(p) for p,_,_ in q[:-1]])
            return (np.vstack([p for p,_,_ in q]),np.vstack([obj[1]+u for obj,u in zip(q,offset)]),
                    np.concatenate([tags for _,_,tags in q]))
        return [join(group) for group in groups]

    def visibility(self, frames=POSES, views=VIEWS, *, per_eye=152, labels=None):
        """First-hit maps in a head-relative calibrated window. No display hull may hide a leak."""
        rows=[]
        if labels is not None:
            from PIL import Image
            labels.mkdir()
        span=np.mean([e.width for e in self.eyes.values()])
        scale=float(per_eye/span)
        size=(int(np.ceil(self.width*scale*1.13)),int(np.ceil(span*scale*1.72)))
        for frame in frames:
            _,_,part=self.get(frame)
            groups=self.panels(part)
            for view_id,(yaw,pitch,roll) in enumerate(views):
                r=rotation(yaw,pitch,roll)
                origin=np.array([0.,0.,np.mean([e.center[2] for e in self.eyes.values()])])
                def draw(index):
                    p,f,label=groups[index]
                    return front_map((p-origin)@r.T,f,label,size,scale,front_only=index in (3,4))
                raw,depth=draw(0)
                door,dd=draw(1) if groups[1] else (np.zeros_like(raw),np.full_like(depth,-np.inf))
                cover,hd=draw(2)
                pen,pd=draw(3)
                clear,cd=draw(4)
                seen=np.where(hd>depth,cover,raw)
                seen=np.where(pd>np.maximum(depth,hd),pen,seen)
                if labels is not None:
                    im=Image.fromarray(seen.astype(np.uint8))
                    im.save(labels/f'eye-{frame:02d}-{view_id:02d}.png')
                for name,e in self.eyes.items():
                    tag=EYE[name]
                    exposed=raw//10==tag//10
                    allowed=(door==tag)&(dd>=depth-self.eps)
                    leak=int((exposed&~allowed).sum())
                    shell=(clear==tag)&(cd>depth)
                    outside_shell=int((shell&~((door==tag)&(dd>=cd-self.eps))).sum())
                    count=np.bincount(seen.ravel(),minlength=24)[tag:tag+4]
                    is_shut=frame==31 or frame==(9 if name=='L' else 43)
                    if leak or outside_shell or (is_shut and (exposed.any() or shell.any())):
                        self.errors.append(f"F{frame} {yaw,pitch,roll} {name}: {leak} body / {outside_shell} shell outside")
                    if abs(yaw)==90 and yaw*e.side>0 and exposed.any():
                        self.errors.append(f"F{frame} {name}: exposed far eye at profile")
                    if frame==1 and yaw*e.side>0 and abs(yaw)==60 and not ((raw==4)&(door==tag)).any():
                        self.errors.append(f"{name}: recheck nasal overlap at 60 degrees")
                    if not is_shut and yaw*e.side<=0 and count[2:].sum()==0:
                        self.errors.append(f"F{frame} {yaw,pitch,roll} {name}: no colour in the near eye")
                    # Rays through a geometrically projected door that first meet the bridge.
                    bridge=int(((door==tag)&(raw==4)&(depth>dd)).sum())
                    rows.append(dict(frame=frame,yaw=yaw,pitch=pitch,roll=roll,eye=name,
                        bare=int(exposed.sum()),outside=leak,bridge=bridge,
                        clear_hits=int(shell.sum()),outside_shell=outside_shell,
                        hidden_by_foreground=int(((hd>depth)&exposed).sum()),
                        cup=int(count[0]),sclera=int(count[1]),iris_only=int(count[2]),pupil=int(count[3]),
                        white_fraction=float(sum(count[:2])/sum(count)) if sum(count) else None))
        return dict(px_per_unit=scale,size=list(size),views=len(views),frames=list(frames),rows=rows)

    def counterexample(self,records):
        """Move only the globes +9% W, in memory. Perfect 2D marks, bad seat."""
        origin=np.array([0.,0.,np.mean([e.center[2] for e in self.eyes.values()])])
        _,_,pieces=self.get(1)
        for name in self.eyes:
            for label in ('Globe.','Cornea.'):
                gid=self.ids[label+name]
                p,t=pieces[gid]
                pieces[gid]=p+[0.,0.,.09*self.width],t
        body,seal,*_=self.panels(pieces)
        def stamp(part):
            xyz,f,tags=part
            return front_map(xyz-origin,f,tags,(632,298),3.5)
        raw,depth=stamp(body)
        door,d=stamp(seal)
        out={}
        for name,e in self.eyes.items():
            q=records[name]
            shifted=e.center+[0.,0.,.09*self.width]
            _,dist,_,_=closest_point(shifted[None,:],self.xyz,self.tri)
            seat=bed_profile(self.xyz,self.tri[~self.wall],shifted,e.radius,
                             q['iris_radius'],e.mount,[.12*self.width]*2)
            checks=style_check(seat,abs(e.corners[1,0]-e.corners[0,0]),self.limits)
            leaks=(raw//10==EYE[name]//10)&~((door==EYE[name])&(d>=depth-self.eps))
            hit=int(leaks.sum())
            gap=float(dist[0]-e.radius)
            out[name]=dict(dz_u=float(.09*self.width),front_xy_change_u=0.,style=checks,
                           front_excess_ratio=seat['front_excess_ratio'],outside=hit,
                           signed_gap_u=gap)
            if hit==0 or gap>=0 or checks['seat'] or checks['profile']:
                self.errors.append(f'{name}: failed to reject positive-Z fault')
        return out

    def stops(self,profiles):
        rows=[]
        for f in self.poses:
            world,h,parts=self.get(f)
            for name,e in self.eyes.items():
                joint=self.ids['Eye.'+name]
                turn=world[joint]@np.linalg.inv(self.neutral[joint])
                r=h[:3,:3].T@turn[:3,:3]
                cap=parts[self.ids['Cornea.'+name]][0]
                iris=parts[self.ids['Globe.'+name]][0]
                pigment=(iris-e.center)@(r@e.mount)>=e.radius-profiles[name]['cap_rise']-self.eps
                margin=profiles[name]['profile_z']-cap[:,2].max()
                if not self.within_profile(margin,e.width):
                    self.errors.append(f'F{f} {name}: corneal silhouette is outside the intended profile')
                rows.append(dict(eye=name,frame=f,aim=r[:,2].tolist(),pigment_axis=(r@e.mount).tolist(),
                                 pigment_front_z_u=iris[pigment,2].max(),corneal_front_z_u=cap[:,2].max(),
                                 profile_setback_u=margin))
        return rows

    def proof_windows(self,visible):
        """One real GLB view per head-relative diagnostic, with identical pixel centres."""
        out=[]
        origin=np.array([0.,0.,np.mean([e.center[2] for e in self.eyes.values()])])*self.unit
        size=visible['size']
        span=max(size)*self.unit/visible['px_per_unit']
        for f in visible['frames']:
            _,h,_=self.get(f)
            for i,view in enumerate(VIEWS):
                target=rotation(*view)
                anchor,(a,b,c)=head_window(h,origin,target)
                if not np.allclose(rotation(a,b,c)@h[:3,:3],target,atol=2.e-6):
                    raise ValueError("Head-relative camera decomposition failed")
                out.append(dict(name=f'eye-{f:02d}-{i:02d}',t=f/24.,clip=0,
                                yaw=a,pitch=b,roll=c,anchor=anchor.tolist(),span=span,size=size))
        return out

    def brow(self):
        """Compare a registered skin curve with and without foreground geometry."""
        _,_,part=self.get(1)
        body,_,other,_,_=self.panels(part)
        v=np.vstack((body[0],other[0]))
        f=np.vstack((body[1],other[1]+len(body[0])))
        counts={}
        for name,e in self.eyes.items():
            i,o=e.surface(e.corners)
            t=np.linspace(.05,.95,101)
            y=17.9+self.plan['design'].get('brow_lift',0.)+2.3*t+4.*t*(1.-t)*(3.15+.45*t)+.26*e.side
            origin=np.column_stack((i[0]+t*(o[0]-i[0]),y,np.full_like(t,v[:,2].max()+self.width)))
            d=np.broadcast_to([0.,0.,-1.],origin.shape)
            _,first,_=first_hit(origin,d,v,f)
            _,base,bary=first_hit(origin,d,*body[:2])
            skin=(first>=0)&(first<len(self.tri))
            occluded=first>=len(body[1])
            counts[name]=dict(revealed=int(skin.sum()),hidden=int(occluded.sum()),
                              xy=origin[:,:2].tolist(),on_skin=skin.tolist())
            if 'paint_guard' in self.plan['design']:
                # Follow the SAME material samples through closure in head space.
                # Re-casting the original rays would find new points on the skin
                # and could pass while the printed eyebrow drags down the cheek.
                if not ((base>=0)&(base<len(self.tri))).all():
                    raise ValueError('A brow sample was never supported on the face')
                ids=self.tri[base]
                def locations(x):
                    return np.einsum('ij,ijk->ik',bary,x[ids])
                rest=locations(part[self.face_id][0])
                errors=[]
                for fno in (28,29,30,31):
                    x=self.get(fno)[2][self.face_id][0]
                    errors.append(float(np.linalg.norm(locations(x)-rest,axis=1).max()))
                counts[name]['blink_drift_u']=errors
                if max(errors)>self.eps:
                    self.errors.append(f'{name}: brow dragged with eyelid')
            if (not skin.any() or not occluded.any() or not (skin|occluded).all() or
                    not ((base>=0)&(base<len(self.tri))).all()):
                self.errors.append(f'{name}: check brow and parting')
        return counts

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan',type=Path)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--renders',type=Path,help='Also assemble the named, unscaled Blender windows')
    cli.add_argument('--labels',action='store_true',help='Save first-hit ID plates for proof.py')
    cli.add_argument('--density',type=int,default=152,help='Grid centres per nominal eye width')
    args=cli.parse_args()
    if args.density<64:
        cli.error("Use at least 64 samples across this example's aperture")
    plan=json.loads(args.plan.read_text('utf8'))
    if plan.get('id')!='Kite' or plan.get('schema')!='charfit.plan/1':
        cli.error("This example checks the Kite topology only")
    study=Study(plan,args.glb)
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(model=args.glb.name,units='U; head-local, +X right, +Y up, +Z anterior',
                reference_ranges=study.limits,cage=study.cage,meters_per_unit=study.unit,body_epsilon_u=study.eps,geometry=study.geometry(),
                brow=study.brow(),motion=study.motion(),visibility=study.visibility(
                    frames=study.poses,per_eye=args.density, labels=args.out/'labels' if args.labels else None),
                errors=study.errors,warnings=study.scene.report['warnings'])
    result['stops']=study.stops(result['geometry'])
    result['positive_z_fault']=study.counterexample(result['geometry'])
    view_list=study.proof_windows(result['visibility'])
    (args.out/'eye-views.json').write_text(json.dumps(view_list,indent=2)+'\n',encoding='utf8')
    result['scope']=('Motion: key and half ticks. Visibility: discrete first-hit grid, no AA. '
                     'Bounds: piecewise-linear, rigid head frame, sphere vs orbital tissue only. '
                     'A passing result still requires looking at the actual pictures.')
    result['ok']=not study.errors
    (args.out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False,
                                      default=lambda x:x.item())+'\n',encoding='utf8')
    from plates import cut_plate,renders
    cut_plate(study,result['geometry'],args.out)
    if args.renders:
        renders(args.renders,args.out)
    for key,g in result['geometry'].items():
        print(f"{key}: side setback {100*g['profile_gap_ratio']:.2f}% W, "
              f"minimum clearance bound including shell {g['cap_clearance_lower_u']:.4f} U")
    print('Pose checks:',result['motion']['half_ticks'],'visibility rows:',len(result['visibility']['rows']))
    for error in study.errors:
        print(error)
    raise SystemExit(int(not result['ok']))


if __name__=='__main__':
    main()
