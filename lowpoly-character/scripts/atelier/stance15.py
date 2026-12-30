"""Keep a planted sole on the floor *between* the 30 Hz main poses.

Linear ankle motion is not the forward evaluation of interpolated hip/knee
quaternions. Re-solve just the support chain at eight intervals per tick.
Drive Blender's curves and the glTF channels from the same local keys.
"""
import json
from math import radians
import struct

from mathutils import Matrix, Quaternion, Vector
import numpy as np

import kinetic15 as K
import leg_rig
from lowpoly import SCALE
import motion_plan as M

SUBDIVISIONS=8
KEYS=('Root','Pelvis',*(part+'.'+side for side in K.SIDES for part in leg_rig.LINKS))


def curves(rig,clip,names,poses):
    """Return fractional keys indexed by (bone, Blender data property)."""
    if clip not in K.MOVES:
        return {}
    ticks=np.arange(M.PERIOD*SUBDIVISIONS+1,dtype=float)/SUBDIVISIONS
    refs={n:rig.data.bones[n] for n in KEYS}
    bases={n:b.matrix_local.to_quaternion() for n,b in refs.items()}
    pivot=np.asarray(refs['Pelvis'].head_local[:])/SCALE
    chains={side:[n+'.'+side for n in leg_rig.LINKS] for side in K.SIDES}
    legs={s:np.array([refs[n].head_local[:] for n in chain[:3]])/SCALE
          for s,chain in chains.items()}
    shifts=np.empty((len(ticks),3))
    q={n:np.empty((len(ticks),4)) for n in KEYS}
    for j,f in enumerate(ticks):
        if j%SUBDIVISIONS==0:
            sample=poses[j//SUBDIVISIONS]
            for n in q:
                q[n][j]=sample[names.index(n),3:7]
            shifts[j]=sample[names.index('Pelvis'),:3]
            continue
        s=K.stride(clip,f)
        body=Matrix(M.rxyz(*s['tilt'])).to_quaternion()
        root=Quaternion((0.,0.,1.),radians(s['heading']))
        for n,rot in (('Pelvis',body),('Root',root)):
            basis=bases[n]
            q[n][j]=(basis.inverted() @ rot @ basis).normalized()
        shifts[j]=bases['Pelvis'].inverted() @ (Vector(s['p'])*SCALE)
        for side,chain in chains.items():
            rest=legs[side]
            hip=pivot+s['p']+np.array(body.to_matrix())@(rest[0]-pivot)
            links=[bases[n] for n in chain]
            rotations=leg_rig.angles(side,links,rest,body,hip,*s['feet'][side][:3])
            for n,rotation in zip(chain,rotations):
                q[n][j]=rotation
    result={('Pelvis','location'):(ticks+1.,shifts)}
    for n,a in q.items():
        if n=='Root' and clip!='Turn':
            continue
        # Lift the rotations continuously, including -identity at the last turn.
        sign=np.cumprod(np.where((a[1:]*a[:-1]).sum(1)<0.,-1.,1.))
        a[1:]*=sign[:,None]
        result[n,'rotation_quaternion']=ticks+1.,a
    return result


def _native(strip,rig):
    """Use the actual saved action, not a second analytic reconstruction."""
    bag=strip.action.layers[0].strips[0].channelbags[0]
    paths={(c.data_path,c.array_index):c for c in bag.fcurves}
    result={}
    for n in KEYS:
        for prop,width in (('rotation_quaternion',4),('location',3)):
            path=rig.pose.bones[n].path_from_id(prop)
            curve=paths.get((path,0))
            if curve is None or len(curve.keyframe_points)<=M.PERIOD+1:
                continue
            rows=[]
            for axis in range(width):
                keys=paths[path,axis].keyframe_points
                data=np.empty(2*len(keys),'f')
                keys.foreach_get('co',data)
                if axis==0:
                    times=(data[::2]-1.)/M.RATE
                elif not np.array_equal(times,(data[::2]-1.)/M.RATE):
                    raise ValueError(f'{strip.name}: uneven {n} key times')
                rows.append(data[1::2])
            if len(times)!=M.PERIOD*SUBDIVISIONS+1:
                raise ValueError(f'{strip.name}: review the support timebase for {n}')
            result[n,'rotation' if width==4 else 'translation']=times,np.column_stack(rows)
    return result


def preserve(rig,path):
    """Reinsert the native fractionals omitted by integral-frame glTF sampling.

    All geometry, materials, skins and ordinary animation channels come from
    Blender. Compare the reconstructed local basis at *every* original key;
    reject rather than publishing if the conversion no longer agrees.
    """
    from motion_glb import Motion
    motion=Motion(path)
    doc=motion.doc
    original=motion.glb
    blob=bytearray(original.binary)
    def buffer(a):
        blob.extend(b'\0'*(-len(blob)%4))
        data=np.ascontiguousarray(a,dtype='<f4').tobytes()
        view=dict(buffer=0,byteOffset=len(blob),byteLength=len(data))
        blob.extend(data)
        doc['bufferViews'].append(view)
        return len(doc['bufferViews'])-1
    def append(data,kind):
        entry=dict(bufferView=buffer(data),componentType=5126,count=len(data),type=kind)
        if kind=='SCALAR':
            entry.update(min=[float(data.min())],max=[float(data.max())])
        doc['accessors'].append(entry)
        return len(doc['accessors'])-1

    times_id=None
    count=0
    for take in rig.animation_data.nla_tracks:
        label=take.name
        if label not in K.MOVES:
            continue
        tracks=_native(take.strips[0],rig)
        clip=next(c for c in doc['animations'] if c['name']==motion.sources[label])
        channels=clip['channels']
        for channel in channels:
            dst=channel['target']
            i,prop=dst['node'],dst['path']
            n=doc['nodes'][i]['name']
            if (n,prop) not in tracks:
                continue
            times,local=tracks.pop((n,prop))
            if times_id is None:
                common=times
                times_id=append(times,'SCALAR')
            if not np.array_equal(times,common):
                raise ValueError('Expected common sub-frame knots')
            rotation=motion.tracks[label][i,'rotation']
            basis=Quaternion(np.roll(rotation.values[0],1)).normalized()
            exported=motion.tracks[label][i,prop].values
            if prop=='translation':
                dense=exported[0]+local@np.array(basis.to_matrix()).T
            else:
                dense=np.roll(np.stack([(basis@Quaternion(x)).normalized()[:] for x in local]),-1,1)
            integer=dense[::SUBDIVISIONS]
            if prop=='rotation':
                integer=np.where(((integer*exported).sum(1)<0)[:,None],-integer,integer)
            if np.abs(integer-exported).max()>.00002:
                raise ValueError(f'{label}/{n} {prop}: check exported rest basis')
            idx=channel['sampler']
            if sum(c['sampler']==idx for c in channels)!=1:
                raise ValueError('Support channels must have dedicated samplers')
            sampler=clip['samplers'][idx]
            sampler.update(input=times_id, output=append(dense,'VEC4' if prop=='rotation' else 'VEC3'))
            count+=1
        if tracks:
            raise ValueError(f'{label}: missed support channels {list(tracks)}')
    if count!=31:
        raise ValueError(f'Expected 3 x (hips + eight links) and the turning root, got {count}')
    doc['buffers'][0]['byteLength']=len(blob)
    payload=json.dumps(doc,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')
    payload+=b' '*(-len(payload)%4)
    hdr=struct.pack('<4sIII4s',b'glTF',2,len(payload)+28+len(blob),len(payload),b'JSON')
    path.write_bytes(hdr+payload+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
    print('SUPPORT',count,'dense local channels at',M.RATE*SUBDIVISIONS,'Hz')
