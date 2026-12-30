"""Couple the 56 cloth carriers and 10 hair guides to one 30 Hz performance.

Transforms are Blender world space in 2 mm units. The actor turns in place in
the export. Restore the missing translation only for inertial loads, never for
the saved poses. The same code is packaged in the Blender text editor.
"""
import json

import bpy
import numpy as np

from cloth_motion import Take, NAMES, SPLIT, SCALE, PERIOD, RATE, embed
import cuff_dynamics
import hem_dynamics
import hair_dynamics15

HAIR = ['HairNape','HairUpper','HairMiddle','HairTail','HairSweep.L','HairTip.L',
        'HairSweep.R','HairTip.R','HairTemple.L','HairTemple.R']
CARRIERS = NAMES + HAIR
BRANCH = [-1]*len(NAMES) + [-1,56,57,58,57,60,57,62,-1,-1]


class Coupled(Take):
    """Capture the external driver once. Preserve the edited local rest bases."""
    def __init__(self,rig,route):
        super().__init__(rig)
        self.route = route
        self.travel = np.zeros((PERIOD+1,3))
        self.travel[:,1] = -np.array(route['travel'])
        self.moving = bool(self.travel[-1,1] or route['heading'][-1])
        self.drape = np.empty_like(self.hem)
        self.hair = np.empty((PERIOD+1,len(HAIR),3))
        self.axes = np.empty(self.hair.shape+(3,))
        bones = rig.data.bones
        self.cut = np.array([bones[k].tail_local[:] for k in HAIR])/SCALE
        for i,key in enumerate(HAIR,len(NAMES)):
            parent=BRANCH[i]
            if bones[key].use_connect or (parent>=0 and bones[key].parent.name!=CARRIERS[parent]):
                raise ValueError('Disconnected or reparented guide: '+key)

    def read(self,frame):
        super().read(frame)
        p = self.rig.pose.bones
        body = self.rig.matrix_world
        waist = body @ p['Pelvis'].matrix @ p['Pelvis'].bone.matrix_local.inverted()
        self.drape[frame] = self.origins@self.parent[frame,0].T+np.array(waist.translation)/SCALE
        for j,key in enumerate(HAIR):
            link = p[key]
            up = link.parent
            matrix = body @ up.matrix @ up.bone.matrix_local.inverted() @ link.bone.matrix_local
            self.axes[frame,j] = matrix.to_3x3()
            self.hair[frame,j] = np.array(body @ link.tail)/SCALE

    def unbake(self,frame,base):
        # Invert the *current* parent bases. An edited pose changes them.
        p=self.rig.pose.bones
        previous=(np.array([p[n].location[:] for n in CARRIERS])-base)/SCALE
        axes=self.parent[frame,0]@np.linalg.inv(self.inverse[:len(HEM)])
        world=np.einsum('nij,nj->ni',axes,previous[:len(HEM)])
        self.hem[frame]-=world.reshape(3,8,3)
        # Cuff sampling uses the forearm and bind ring, never the solved rim.
        travel=np.einsum('nij,nj->ni',self.axes[frame],previous[len(NAMES):])
        for j,parent in enumerate(BRANCH[len(NAMES):]):
            if parent>=0:
                travel[j]+=travel[parent-len(NAMES)]
        self.hair[frame]-=travel

    def _wool(self):
        if not self.moving:
            return 1.32*hem_dynamics.simulate(self.origins,self.hem,RATE)
        # The planted knee imposes a moving constraint, not a second pelvic
        # velocity. Transmit only the compliant part of the pressure pulse.
        moving=self.drape+.25*(self.hem-self.drape)+.18*self.travel[:,None,None,:]
        raw=hem_dynamics.simulate(self.origins,moving,RATE)
        turn=self.parent[:,0]
        local=.48*np.einsum('fabs,fsj->fabj',raw,turn)
        # A lined skirt cannot drift through the wrapped lower legs.
        # Keep one smooth tension field from the upper course to the return.
        limit=np.array([.27,.66,1.])[None,:,None,None]*np.array([13.,8.8,6.4])
        local=limit*np.tanh(local/limit)
        chord=.455*local[:,0]+.545*local[:,2]
        local[:,1]=chord+.32*(local[:,1]-chord)
        return np.einsum('fabj,fsj->fabs',local,turn)

    def _wrist(self,d):
        """Thumb-side stop in the two *forearm* frames, with a free hem.

        Fit the sewn opening around the wrist. A moving cuff can travel farther
        towards the back of the fingers than into the thenar. Use the centroid
        of the free rim so the individual pleats can buckle independently.
        """
        rotation=self.parent[:,1:]
        tip=d[:,:,2].mean(2)
        local=np.einsum('fsi,fsij->fsj',tip,rotation)
        # The rim extends 7.4 units beyond the neutral thumb saddle. Leave
        # clearance for its flexed excursion, rounded return and skin weights.
        normal=np.array([[.43,.903,0.],[-.43,.903,0.]])
        advance=np.einsum('fsj,sj->fs',local,normal)
        limit=np.where(advance>0.,2.55,10.)
        ratio=advance/limit
        k=np.tanh(ratio)/np.where(np.abs(ratio)>1.e-7,ratio,1.)
        k=np.where(np.abs(ratio)>1.e-7,k,1.)
        return d*k[:,:,None,None,None]

    def solve(self):
        hem=self._wool()
        sleeves=self.cuff+self.travel[:,None,None,None,:]
        cuff=np.stack([cuff_dynamics.simulate(self.seam[i],sleeves[:,i],RATE)
                       for i in (0,1)],axis=1)
        if self.moving:
            cuff=self._wrist(cuff)
        if np.any(cuff[:,:,0]):
            raise ArithmeticError('Sewn white/black boundary moved')
        hair=hair_dynamics15.hair_simulate(self.cut,self.hair+self.travel[:,None,:],RATE)
        guide=np.concatenate([self._pack(self.hem,self.cuff),self.hair],1)
        shift=np.concatenate([self._pack(hem,cuff),hair],1)
        if not np.isfinite(shift).all() or np.any(shift[[0,-1]]):
            raise ArithmeticError('Invalid secondary displacement or loop closure')
        # PB.location is in the animated parent basis. Child translations
        # compose with their parents, hence difference first, then rotate.
        axes=self.inverse[None] @ np.linalg.inv(self.parent)[:,SPLIT]
        basis=np.concatenate([axes,np.linalg.inv(self.axes)],1)
        sources=np.flatnonzero(np.array(BRANCH)>=0)
        difference=shift.copy()
        difference[:,sources]-=shift[:,np.array(BRANCH)[sources]]
        local=np.einsum('fnij,fnj->fni',basis,difference)*SCALE
        return local,guide,shift


def record(name,slot,raw,bones):
    local,guide,world=slot.solve()
    keys=[bones.index(k) for k in CARRIERS]
    base=raw[:,keys,:3].copy()
    raw[:,keys,:3]+=local
    length=np.linalg.norm(world,axis=-1)*2.
    peaks=[round(float(length[:,i:j].max()),3) for i,j in ((0,24),(24,40),(40,56),(56,66))]
    print('FABRIC',name,'mm, hem/L/R/hair',*peaks,flush=True)
    return guide,world,base,slot.route


def store(path,ledger):
    data=dict(schema='midolan.fabric/2',fps=RATE,bones=CARRIERS,parents=BRANCH,
              units='standing 2 mm grid; X right Y back Z up; yaw applied, travel separate',
              guide={},moves={},travel={},heading={},plant={})
    for name,(guide,shift,_,route) in ledger.items():
        data['guide'][name]=np.round(guide,6).tolist()
        data['moves'][name]=np.round(shift,6).tolist()
        for k in route:
            data[k][name]=route[k]
    path.with_name(path.stem+'_cloth.json').write_text(
        json.dumps(data,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
