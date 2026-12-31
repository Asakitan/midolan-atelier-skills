"""Measure the actual animated glTF socket and white lash in head-local space.

python -B eyeline16.py MODEL.glb --out FILE.json
Only uses the shipped reader, raw neutral geometry and the recorded head chart.
No Blender indices, UV order, blink solver, camera projection or screenshot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_glb import Motion, FPS, SCALE


STATIONS = np.array([45.5, 96.125, 146.75])
SIDES = {'L':1, 'R':-1}
PARTS = ('Head', 'Lashes')


def landmarks(face, lashes, side):
    """Find the actual corners and both middle lips, then the outer ribbon rail."""
    head = []
    for x in STATIONS:
        i = np.flatnonzero((abs(side*face[:,0]-x) < .004) & (face[:,2] > 80))
        # Both middle lips share the same rest longitude. A UV cut can split
        # any geometric point, including an eye corner, into multiple copies.
        for rows in ([i[face[i,1] < 0],i[face[i,1] > 0]] if x == STATIONS[1] else [i]):
            if not len(rows) or np.max(np.ptp(face[rows],axis=0)) > .005:
                raise ValueError(f'Unresolved Head meridian {side*x:g}')
            head.append(rows)
    # Station by longitude, not exported vertex ID. At the downward edge
    # prefer the front white enamel over the hidden black return.
    u = side*lashes[:,0]
    ids = np.flatnonzero(u>0)
    ids = ids[np.argsort(u[ids])]
    groups = np.split(ids,np.flatnonzero(np.diff(u[ids])>.005)+1)
    rail = []
    for group in groups:
        rows = group[lashes[group,1] > np.max(lashes[group,1])-.002]
        rail.append(rows[np.argmax(lashes[rows,2])])
    if u[rail[0]] > STATIONS[0] or u[rail[-1]] < STATIONS[2]:
        raise ValueError('Lash does not cover both socket stations')
    return head,np.asarray(rail),u[rail]


class Ruler:
    def __init__(self,path):
        m = self.motion = Motion(path)
        rest, q = m.sample(parts=PARTS)
        index, skin = m.parts['Head'][:2]
        md = m.doc['nodes'][index]['extras']
        if abs(md['drawing_ipd']-176.) > .01:
            raise ValueError('Requires the D176 eye master')
        joints = {m.doc['nodes'][j]['name']:j for j in m.skins[skin][0]}
        self.head = joints['Head']      # not the mesh also called Head
        self.lids = {s:joints['LidUpper.'+s] for s in SIDES}
        self.bind = rest[self.head]
        self.unit = md['sphere_radius_m']/205.
        self.origin = np.array(md['cranium_origin_m'])
        self.origin[1] = md['eye_line_m']
        self.eye_y = (md['cranium_origin_m'][1]-self.origin[1])/self.unit
        self.neutral = self.local(rest,q)
        def chart(p):
            x,v,z = p.T
            meridian = x*np.sqrt((205.**2-self.eye_y**2) /
                                 np.maximum(205.**2-(self.eye_y+v)**2,1.e-9))
            return np.column_stack([meridian,v,z])
        self.pick = {s:landmarks(*(chart(self.neutral[n]) for n in PARTS),side)
                     for s,side in SIDES.items()}
        self.rest = self.measure(self.neutral)

    def local(self,world,points):
        # Motion.sample has already applied skinning, hierarchy and morphs.
        # Undo the current complete Head transform, including root motion.
        t = self.bind @ np.linalg.inv(world[self.head])
        out = {}
        for name,p in points.items():
            xyz = p[:,[0,2,1]]*[SCALE,SCALE,-SCALE]
            out[name] = (xyz @ t[:3,:3].T+t[:3,3]-self.origin)*[1.,-1.,1.]/self.unit
        return out

    def measure(self,local):
        record = {}
        for s,side in SIDES.items():
            rows,rail,u = self.pick[s]
            inner,upper,lower,outer = [np.mean(local['Head'][ids,1]) for ids in rows]
            h = np.array([inner,upper,outer])
            foot = local['Lashes'][rail,1]
            # Reference the same rest arc in all samples, including I00 where
            # the dedicated morph also slides this ribbon along its longitude.
            lash = np.interp(STATIONS,u,foot)
            actual = np.r_[h,lash]
            max_delta = []
            for n in PARTS:
                mask = side*self.neutral[n][:,0] > 0
                lengths = np.linalg.norm((local[n]-self.neutral[n])[mask],axis=1)
                max_delta.append(lengths.max())
            record[s] = dict(head=h, aperture=lower-upper, lash=lash, cap=foot[[0,-1]],
                             seam_mid=.5*(upper+lower),
                             seam_sag=.5*(upper+lower-inner-outer),
                             mid_minus_ends=actual[[1,1,4,4]]-actual[[0,2,3,5]],
                             sag=[upper-.5*(inner+outer), lash[1]-.5*(lash[0]+lash[2])],
                             max_3D=np.array(max_delta))
        return record

    def at(self,clip,f):
        world,p = self.motion.sample(clip,f/FPS,parts=PARTS)
        obs = self.measure(self.local(world,p))
        for s in SIDES:
            for key in ('head','lash','cap'):
                obs[s][key+'_drop'] = obs[s][key]-self.rest[s][key]
        return obs

    def events(self):
        """Discover actual control pulses; measure positions on the meshes."""
        m = self.motion
        for clip in m.takes:
            tracks = [m.tracks[clip][j,'translation'] for j in self.lids.values()]
            def drive(f):
                return max(np.linalg.norm(a.sample(m.starts[clip]+f/FPS)-m.local[j,:3,3])
                           for a,j in zip(tracks,self.lids.values()))
            amplitude = np.array([drive(f) for f in range(round(FPS*m.clips[clip])+1)])
            runs = np.flatnonzero(np.diff(np.r_[False, amplitude > 2.e-6, False])).reshape(-1,2)
            for begin,end in runs:
                a = amplitude[begin:end]
                # Equal hold keys can differ by a few ulps after export.
                peak = int(begin + np.flatnonzero(a >= a.max()-1.e-6)[0])
                if begin==0 or end==len(amplitude):
                    raise ValueError(f'{clip}: blink does not have two open endpoints')
                # Solve a half-control sample even between exported keys.
                def half(opened):
                    lo,hi = float(opened),float(peak)
                    for _ in range(18):
                        t = (lo+hi)*.5
                        if drive(t) < .5*amplitude[peak]:
                            lo = t
                        else:
                            hi = t
                    return .5*(lo+hi)
                yield clip,[int(begin)-1,half(begin-1),peak,half(end),int(end)]


def report(path):
    ruler = Ruler(path)
    result = {
        'file':path.name, 'mm_per_master_unit':ruler.unit*1000.,
        'units':'D176 master, +down. L anatomical +X. head and lash: inner, middle, outer. '
                'head follows upper socket lip. aperture=lower minus upper; negative = overlap.',
        'fields':'cap = two physical lash ends. drop = downward change from exported rest. '
                 'sag = middle minus corner mean [Head,Lashes]. mid_minus_ends = '
                 '[Head MI, Head MO, lash MI, lash MO]. max_3D = max displacement of all '
                 'same-side vertices after Head unpose [Head,Lashes].',
        'closure':'seam_mid = mean of the two centre lips; seam_sag subtracts the mean '
                  'corner height. peak_corner_drop = [Head I, Head O, lash I, lash O].',
        'stations':STATIONS, 'rest':ruler.rest, 'events':{}, 'detail':{},
        'event_order':'Elapsed frames: open, half close, peak, half release, restored. '
                      'Max control amplitude chooses times only; all values are mesh samples.'}
    for clip,frames in ruler.events():
        obs = [ruler.at(clip,f) for f in frames]
        key = f'{clip}@{frames[2]}'
        summary = {'frames':frames}
        for s in SIDES:
            peak = obs[2][s]
            summary[s] = dict(peak_corner_drop=np.r_[peak['head_drop'][::2],peak['lash_drop'][::2]],
                              sag=peak['sag'], seam_sag=peak['seam_sag'], aperture=peak['aperture'],
                              half_error=max(abs(o[s][key2]-.5*peak[key2]).max()
                                             for o in obs[1::2] for key2 in ('head_drop','lash_drop')),
                              endpoint_max=max(o[s]['max_3D'].max() for o in obs[::4]))
        result['events'][key] = summary
        if clip=='Idle' or (clip=='Peace' and frames[0]<=65<=frames[-1]):
            result['detail'][key] = obs
    for clip in ruler.motion.holds:
        result['detail'][clip] = ruler.at(clip,0.)
    wink = [ruler.at('Peace',f)['R'] for f in np.arange(62.,71.01,.5)]
    result['peace_62_71_half_step'] = {
        'samples':len(wink),'R_max_3D':np.max([a['max_3D'] for a in wink],axis=0),
        'R_min_aperture':min(a['aperture'] for a in wink)}
    # A central lip contact is insufficient if the canthi remain pinned.
    # Distances are measured in the drawing frame and off the real primitives.
    errors = []
    for key,row in result['events'].items():
        for s in SIDES:
            e = row[s]
            if e['half_error']>.02 or e['endpoint_max']>.02:
                errors.append(f'{key} {s}: asymmetric ramp or incomplete release')
            if key=='Peace@65' and s=='R':
                continue
            if abs(e['seam_sag']-7.85)>.1 or e['aperture']>0.:
                errors.append(f'{key} {s}: check the meeting arc')
            h = e['peak_corner_drop']
            if not np.allclose(h[:2],[25.81,19.15],rtol=0,atol=.04) or min(h[2:])<19.:
                errors.append(f'{key} {s}: pinned corner or detached lash')
    if len(result['events'])!=10 or 'Peace@65' not in result['events']:
        errors.append('Expected nine paired blinks and one single wink')
    if max(result['peace_62_71_half_step']['R_max_3D'])>.02:
        errors.append('Wink moving the opposite eyelids')
    result['errors']=errors
    return result


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(np.ndarray,list,tuple)):
        return [clean(v) for v in x]
    return round(float(x),6) if isinstance(x,(float,np.floating)) else x


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('glb',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    data=report(args.glb)
    args.out.write_text(json.dumps(clean(data),allow_nan=False)+'\n',encoding='utf8')
    print('Measured',len(data['events']),'blinks and winks:',data['errors'])
    if data['errors']:
        raise SystemExit(1)
