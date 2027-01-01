"""Read-only temporal ablation on v016b contact transfers, not an exported fix.

Predict from two existing key heights. Evaluate *different* times on the real
GLB skin, including the other foot. Never assume the player applies the offset.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sole_motion import LowerChain, FPS, SUB, TOL, BAND, RAMPS, pose, UNIT
from sole_views import label
from charbuild.motion import foot_report, support_bridge, transfer_times, ramp_travel
from charbuild.observatory import read, save


def events(data):
    intervals = {}
    for name, clip in data['clips'].items():
        for side, foot in clip['feet'].items():
            if 'stage_linear_240' not in foot:
                continue
            entry = foot.get('ramp_240', foot['stage_linear_240'])
            for a,b in entry['unshared_intervals_F']:
                if not np.isclose((b-a)*SUB, 1.):
                    raise ValueError('Use consecutive native foot keys')
                intervals.setdefault((name, a, b), []).append(side)
    return intervals


def bracket(cage, name, chan, begin, end, wanted, limit):
    plant = np.array(cage.plan['plant'][name], dtype=bool)
    loaded = plant[int(np.floor(begin))] & plant[int(np.ceil(end))]
    feet = {s: cage.feet[s][0] for s in 'LR'}
    active = [s for s, yes in zip('LR', loaded) if yes]
    if not set(wanted) <= set(active):
        raise ValueError('A transition touches an undeclared support window')
    ids = np.concatenate([feet[s] for s in active])
    def actual(u):
        t = (begin+u*(end-begin))/FPS
        _, p = pose(cage.nodes, cage.scene.defaults, cage.skins, cage.parts, chan, t)
        xyz = p[cage.key][0]/UNIT
        if name in RAMPS:
            speed, ramps = RAMPS[name]
            xyz[:, 2] += ramp_travel(t, speed*FPS, np.asarray(ramps)/FPS)
        return xyz
    # Freeze a single scalar law for both legs BEFORE reading interior samples.
    h0, h1 = actual(0.)[ids,1], actual(1.)[ids,1]
    cache = {}
    def trial(u):
        if u not in cache:
            dy = float(support_bridge(h0,h1,u))
            xyz = actual(u)
            cache[u] = ({s: xyz[i]+[0.,dy,0.] for s,i in feet.items()},dy)
        return cache[u][0]
    uniform = np.linspace(0.,1.,65)
    for u in uniform:
        trial(u)
    for s in active:
        gaps = [(u,v) for u,v in zip(uniform,uniform[1:])
                if disjoint(trial(u)[s], trial(v)[s])]
        transfer_times(gaps,lambda t:trial(t)[s],tolerance=TOL,contact_band=BAND,max_depth=10)
    phases = np.array(sorted(cache))
    times = (begin+phases*(end-begin))/FPS
    offsets = np.array([cache[t][1] for t in phases])
    findings = []
    if offsets[0] != 0. or offsets[-1] != 0. or abs(offsets.min()) >= limit:
        findings.append('offset')
    scores = {}
    for s in feet:
        q = np.stack([trial(u)[s] for u in phases])
        load = np.full(len(phases),s in active)
        score = foot_report(times,q,load,tolerance=TOL,contact_band=BAND)
        if score['penetration'] > TOL or (s in active and score['status'] != 'pass'):
            findings.append('check '+s)
        if s not in active:
            score['status'] = 'floor only'
        corrected = q[:,:,1].min(1)
        raw = corrected-offsets
        score.update(original_peak_U=max(raw),corrected_peak_U=max(corrected))
        if s in wanted:
            score['plot'] = [np.interp(uniform,phases,val) for val in (raw,corrected)]
        scores[s] = score
    return dict(clip=name, interval_F=[begin,end], support=active, observed=wanted, samples=len(phases),
                max_step_down_U=-offsets.min(), feet=scores, findings=findings)


def disjoint(a,b):
    def ids(p):
        y=p[:,1]
        if abs(y.min())>TOL:
            return set()
        return set(np.flatnonzero(y<=y.min()+BAND))
    return not ids(a).intersection(ids(b))


def plate(rows,path):
    im = Image.new('RGB',(1470,920),'#f8f7f4')
    d = ImageDraw.Draw(im)
    label(d,(38,26),'M    /    MATERIAL-POINT TRANSFER',33)
    label(d,(38,76),'Peak sampled support gap per take.  Same GLB joint interpolation.  No keys changed.  Red: original    Teal: endpoint proposal',19)
    cases = list(dict.fromkeys(r['clip'] for r in rows))
    for i,clip in enumerate(cases):
        peak,row,s = max(((r['feet'][s]['original_peak_U'],r,s) for r in rows
                          if r['clip']==clip for s in r['observed']), key=lambda v:v[0])
        x=76+715*(i%2)
        y=208+362*(i//2)
        info=row['feet'][s]
        a,b=row['interval_F']
        label(d,(x,y-57),f'{clip}  .{s}     /     {a:.3f} - {b:.3f} F',21)
        label(d,(x+605,y-56),f'{len([r for r in rows if r["clip"]==clip])} brackets',16,anchor='ra')
        for h in (-.01,0.,.025,.05):
            line=y+183-3200*h
            d.line((x,line,x+605,line),'#b66c54' if h==TOL else '#c5c4c4',2)
            label(d,(x-5,line),f'{h:.3f}',14,anchor='rm')
        for seq,color in zip(info['plot'],('#b33e32','#00716d')):
            d.line([(x+t*605,y+183-3200*v) for t,v in zip(np.linspace(0.,1.,len(seq)),seq)],color,4)
        label(d,(x,y+242),'Max Y   %.5f to %.5f U   /   max root descent %.5f U'%(
            peak,info['corrected_peak_U'],row['max_step_down_U']),17)
    label(d,(38,869),'Horizontal: phase within 1/240 s. Vertical: ground gap in U (2 mm). Orange: +0.05 U. Sub-key measurement, not engine playback.',17)
    im.save(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',type=Path)
    cli.add_argument('motion',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    cage=LowerChain(args.model)
    data=read(args.motion)
    if (not cage.plan or not data['has_schedule'] or data['sampling_hz']!=FPS*SUB
            or data['contact_tolerance_U']!=TOL or data['tie_band_U']!=BAND):
        cli.error('Use the same v016b source, travel and contact parameters')
    limit=.001*min(np.ptp(cage.points[v[0],2]) for v in cage.feet.values())
    times=events(data)
    if not times or len({k[0] for k in times})>4:
        cli.error('Use the original v016b step, walk, run and turn brackets')
    channels={a['name']:cage.channels(a) for a in cage.scene.source.doc['animations']
              if a['name'] in {k[0] for k in times}}
    rows=[bracket(cage,k,channels[k],a,b,s,limit) for (k,a,b),s in times.items()]
    errors=[(r['clip'],r['interval_F'],r['findings']) for r in rows if r['findings']]
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'transfer.json',dict(schema='sole-bridge/1',cases=len(rows),cap_U=limit,
         tolerance_U=TOL,tie_band_U=BAND,failures=errors,results=rows,
         scope='Known travel law, endpoint-only proposal. 65 samples per bracket plus necessary subdivisions. '
               'In-memory root delta for BOTH feet; never changes source. Not jerk or continuity certification.'))
    plate(rows,args.out/'bridge.png')
    print(len(rows),'key intervals. Findings:',errors[:6])
    return int(bool(errors))


if __name__=='__main__':
    raise SystemExit(main())
