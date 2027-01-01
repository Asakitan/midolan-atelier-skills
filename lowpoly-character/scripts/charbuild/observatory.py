"""Exported two-eye setting study: assigned gate, topology and actual visibility.

This adapter targets bench.Atelier contracts, not arbitrary glTF node names.
Lengths are chart units. Mesh UV seams are remapped to the editable bind cage.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from charfit.camera import rotation
from charfit.marks import _serial,unpack
from .delivery import read_scene
from .faceplate import windows
from .visibility import closed_surface,front_map,section

EYE={'R':10,'L':20}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,packet):
    with Path(path).open('x',encoding='utf8',newline='\n') as fp:
        json.dump(_serial(packet),fp,ensure_ascii=False,allow_nan=False,indent=1)
        fp.write('\n')


def layout(*bits):
    points,faces,labels=[],[],[]
    n=0
    for p,f,c in bits:
        points.append(p)
        faces.append(f+n)
        n+=len(p)
        labels.append(np.broadcast_to(c,(len(f),)))
    return np.vstack(points),np.vstack(faces),np.concatenate(labels)


def draw(parts,angles,scale,size,at):
    p,f,mask=parts
    return front_map(p@rotation(*angles).T,f,mask,size,scale,at)


class Edition:
    def __init__(self,plan,glb):
        self.plan=plan
        self.u=plan['meters_per_unit']
        self.D=plan['design']['axes']['spacing']
        self.scene=read_scene(glb)
        self.ids={v[0]['name']:i for i,v in self.scene.nodes.items()}
        if len(self.ids)!=len(self.scene.nodes):
            raise ValueError('Ambiguous node names')
        self.names={i:k for k,i in self.ids.items()}
        self.meshes={self.names[i] for i in self.scene.parts}
        self.book=windows(plan)
        self.rest=self.frame()
        self.p,self.tri=self.rest['Face']
        gap,self.bind=cKDTree(self.book.points).query(self.p)
        self.epsilon=.00001*self.D
        if gap.max()>self.epsilon or len(np.unique(self.bind))!=len(self.book.points):
            raise ValueError('Wrong mesh or face recipe')
        self.back=np.empty(len(self.book.points),int)
        self.back[self.bind]=np.arange(len(self.bind))
        self.topology=closed_surface(self.bind[self.tri],len(self.back))
        self.rims={k:self.back[v] for k,v in self.book.rims.items()}
        mats=self.scene.source.doc['materials']
        data=self.scene.parts[self.ids['Face']]
        labels=np.concatenate([np.full(len(f),mats[q['material']]['name']) for _,f,_,_,q in data])
        self.skin=np.full(len(labels),1,np.int32)
        self.ink={}
        self.centres={}
        self.mobile={}
        for key,tag in EYE.items():
            e,_,ri,rp=unpack(plan['eyes'][key])
            self.skin[np.isin(labels,('shade.'+key,'cup.'+key))]=tag
            self.mobile[key]=self.back[self.book.keys[key][0]]
            g,j=self.rest['Globe.'+key]
            # Both pigment edges are real longitude rings. Classify triangles
            # from their bind orientation, carry labels with actual animation.
            local=g-e.center
            z=local@e.mount
            cut=np.sqrt(e.radius**2-ri**2)
            ring=g[abs(z-cut)<self.epsilon]
            if len(ring)<8:
                raise ValueError('Physical limbus missing')
            self.centres[key]=ring[np.unique(np.round(ring/self.epsilon),axis=0,
                                             return_index=True)[1]].mean(0)
            cap=np.min(z[j],axis=1)>=cut-self.epsilon
            self.ink[key]=tag+1+cap.astype(np.int32)
            if not cap.any() or np.linalg.norm(self.centres[key]-e.center-cut*np.asarray(e.mount))>self.epsilon:
                raise ValueError('Iris centre disagrees with measured rim')
            common=set(self.bind[self.tri[self.skin==tag]].ravel())&set(self.bind[self.tri[self.skin==1]].ravel())
            if common!=set(self.book.rims[key].ravel()):
                raise ValueError('The mouth of the socket is not shared by head and cup')
        if np.any((labels!='Complexion') & (self.skin==1)):
            raise ValueError('Unregistered face layer')
        self.hair=sorted(n for n in self.meshes if n not in ('Face',) and
              not n.startswith(('Stroke.','Cornea.','Globe.')) and self.carrier(n)=='Head')

    def carrier(self,label):
        k=self.ids[label]
        skin=self.scene.nodes[k][0]['skin']
        bones=self.scene.skins[skin][0]
        use=set()
        for _,_,pair,_,_ in self.scene.parts[k]:
            j,w=pair
            use.update(j[w>0].ravel())
        if len(use)!=1:
            raise ValueError('Expected rigid parts in this study')
        return self.names[bones[int(next(iter(use)))]]

    def frame(self,f=None):
        _,parts=self.scene.sample(None if f is None else 0,0. if f is None else f/24.)
        return {self.names[i]:(p/self.u,t) for i,(p,t) in parts.items()}

    def panel(self,parts,*,hair=True):
        bits=[(*parts['Face'],self.skin)]
        bits.extend((*parts['Globe.'+k],self.ink[k]) for k in EYE)
        if hair:
            bits.extend((*parts[k],3) for k in self.hair)
        return layout(*bits)

    def skin_lines(self,angles,size,scale,offset):
        cut=self.tri[self.skin==1]
        return draw((self.p,cut,np.ones(len(cut),int)),angles,scale,size,offset)[0]

    def latitude(self,y,yaw=0.):
        seg,_=section(self.p,self.tri[self.skin==1],(0.,1.,0.),y)
        if not len(seg):
            raise ValueError('Unsupported facial section')
        xs=seg.reshape(-1,3)@rotation(yaw)[0]
        return np.array([xs.min(),xs.max()])
