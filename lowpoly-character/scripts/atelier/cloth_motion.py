"""Integrate a shaped skirt and two hanging cuffs and bake the additive tracks.

The keyed performance provides contact-guides. The skinning solver never
integrates the guide offsets a second time. All carriers are siblings of
the other particles in their patch, so world-space increments add linearly.
"""
import json

import bpy
import numpy as np

import cuff_cage
import cuff_dynamics
import hem_dynamics
from lowpoly import SCALE
from motion_plan import RATE, PERIOD
from skirt_rig import _SECTORS, _TIERS

HEM = [tier+'.'+sector for tier,*_ in _TIERS for sector,*_ in _SECTORS]
BANDS = [name for side in cuff_cage._SIDES for name,*_ in cuff_cage._controls(side)]
NAMES = HEM+BANDS
PARENTS = ('Pelvis','Forearm.L','Forearm.R')
SPLIT = np.repeat([0,1,2],[24,16,16])


class Take:
    """One read of each independent FK sample. Start fresh for every take."""
    def __init__(self, rig):
        self.rig = rig
        bones = rig.data.bones
        for i, name in enumerate(NAMES):
            b = bones[name]
            if b.use_connect or b.parent.name != PARENTS[SPLIT[i]]:
                raise ValueError('Cloth carrier must be a free sibling: '+name)
        self.seam = np.array([v.co[:] for v in bpy.data.objects['Cuffs'].data.vertices])
        self.seam = self.seam.reshape(2,12,40,3)[:,[0,5,9],::5]/SCALE
        self.origins = np.array([bones[n].tail_local[:] for n in HEM]).reshape(3,8,3)/SCALE
        self.inverse = np.linalg.inv([np.array(bones[n].matrix_local)[:3,:3] for n in NAMES])
        self.hem = np.empty((1+PERIOD,3,8,3))
        self.cuff = np.empty((1+PERIOD,2,3,8,3))
        self.parent = np.empty((1+PERIOD,3,3,3))

    def read(self, frame):
        rig = self.rig
        b = rig.pose.bones
        body = np.array(rig.matrix_world)
        m = np.array([np.array(b[n].matrix @ b[n].bone.matrix_local.inverted()) for n in PARENTS])
        m = body @ m
        self.parent[frame] = m[:,:3,:3]
        ends = np.array([b[n].tail[:] for n in HEM])@body[:3,:3].T + body[:3,3]
        self.hem[frame] = ends.reshape(3,8,3)/SCALE
        self.cuff[frame] = (np.einsum('sij,suvj->suvi',m[1:,:3,:3],self.seam)
                            + m[1:,None,None,:3,3]/SCALE)

    @staticmethod
    def _pack(hem, sleeve):
        return np.concatenate([hem.reshape(len(hem),24,3),sleeve[:,:,1:].reshape(len(hem),32,3)],axis=1)

    def solve(self):
        """Return local metre translations and a sheet-space comparison track."""
        hem = 1.32*hem_dynamics.simulate(self.origins,self.hem,RATE)
        cuff = np.stack([cuff_dynamics.simulate(self.seam[i],self.cuff[:,i],RATE)
                         for i in (0,1)],axis=1)
        if np.any(cuff[:,:,0]):
            raise ArithmeticError('Sewn sleeve rim moved')
        guide = self._pack(self.hem,self.cuff)
        shift = self._pack(hem,cuff)
        if not np.isfinite(shift).all() or np.any(shift[[0,-1]]):
            raise ArithmeticError('Cloth join failed')
        # PB.location is below the bone rest basis and the animated parent.
        # A direction must not receive the affine translation of the pivot.
        axes = self.inverse[None] @ np.linalg.inv(self.parent)[:,SPLIT]
        local = np.einsum('fnij,fnj->fni',axes,shift)*SCALE
        return local,guide,shift


def record(name, slot, raw, bones):
    delta,guide,world = slot.solve()
    slots=[bones.index(k) for k in NAMES]
    base=raw[:,slots[:len(HEM)],:3].copy()
    raw[:,slots,:3] += delta
    peak = np.linalg.norm(world,axis=-1)
    print('FABRIC', name, 'mm, hem/L/R', *(round(2.*np.max(peak[:,SPLIT==i]),4)
                                          for i in range(3)),flush=True)
    return guide,world,base


def store(path, ledger):
    data = {'schema':'midolan.fabric/1','fps':RATE,'bones':NAMES,
            'units':'standing 2 mm grid; X right Y back Z up',
            'guide':{},'moves':{}}
    for name,(guide,shift,_) in ledger.items():
        data['guide'][name]=np.round(guide,6).tolist()
        data['moves'][name]=np.round(shift,6).tolist()
    path.with_name(path.stem+'_cloth.json').write_text(
        json.dumps(data,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')


def embed(rig, ledger):
    """A portable, manual re-solve in the Blender Text Editor. No handler."""
    import inspect
    from pathlib import Path
    motion=rig.get('kinetic_version')==15
    bases={k:np.round(v[2],10).tolist() for k,v in ledger.items()}
    if motion:
        import dynamics15, hair_dynamics15
        bases={k:dict(base=v,route=ledger[k][3]) for k,v in bases.items()}
    payload=bpy.data.texts.new('Midolan · cloth guides.json')
    payload.write(json.dumps(bases,separators=(',',':')))
    script=bpy.data.texts.new('米多岚 · 重算衣料.py')
    script.use_module=False
    script.write("""# 只重算当前动作。先退出 NLA 调整模式，停在对应片段，再运行。
# ArmGuide 自定义属性 Hem response（裙）、Sleeve response（袖）：0 无跟动，1 原强度。
# 仅替换本段的辅助骨位移，保留上一动作。片长、帧率、原始衣料采样点须保持不变。
# 在内存中计算；不写磁盘，不注册常驻脚本。手工大改动作后仍须检查穿插。
import bpy, numpy as np
""")
    for k in ('SCALE','RATE','PERIOD','HEM','BANDS','NAMES','PARENTS'):
        script.write(f'{k}={globals()[k]!r}\n')
    script.write('SPLIT=np.repeat([0,1,2],[24,16,16])\n')
    script.write(inspect.getsource(hem_dynamics).replace('def simulate(', 'def _hem(')+'\n')
    script.write(inspect.getsource(cuff_dynamics).replace('def simulate(', 'def _cuff(')+'\n')
    code=inspect.getsource(Take).replace('hem_dynamics.simulate','_hem')
    code=code.replace('cuff_dynamics.simulate','_cuff').replace('cuff_cage._SIDES',"('L','R')")
    script.write(code+'\n')
    if motion:
        script.write('# Hair response：外卷、后发、两鬓；0 恢复引导位置，1 原强度。\n')
        for k in ('HAIR','CARRIERS','BRANCH'):
            script.write(f'{k}={getattr(dynamics15,k)!r}\n')
        script.write(inspect.getsource(hair_dynamics15)+'\n')
        code=inspect.getsource(dynamics15.Coupled).replace('hem_dynamics.simulate','_hem')
        code=code.replace('cuff_dynamics.simulate','_cuff').replace('hair_dynamics15.hair_simulate','hair_simulate')
        script.write(code+'\n')
    source=Path(__file__).with_name('cloth_rebake.py').read_text(encoding='utf8')
    script.write('import json\n\ndef recalculate():'+source.split('def recalculate():',1)[1])
    compile(script.as_string(),script.name,'exec')
    knobs=['Hem response','Sleeve response']
    if motion:
        knobs.append('Hair response')
    for name in knobs:
        rig[name]=1.
        rig.id_properties_ui(name).update(min=0.,max=1.,description='运行重算衣料后应用于当前动作')
