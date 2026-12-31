"""Measure the two independent held drawings on both exported and native skins."""
import numpy as np
import comb15
from cel16 import CELS,FRAMES


def read(api,scene,graph,motion,native,web,mapping):
    out={}
    ok=True
    # Construct both contact neighbourhoods in bind, not in the folded pose.
    scene.frame_set(1)
    native.sample()
    web.positions=motion.vertices()
    web.sample()
    raw,exchange=api.stats(native),api.stats(web)
    native.comb=comb15.Sweep(native,raw)
    web.comb=comb15.Sweep(web,exchange)
    for name,start in zip(CELS,FRAMES):
        worst=(0.,'',0.)
        poses=[]
        for tick in (0.,.5,1.):
            scene.frame_set(start+int(tick),subframe=tick%1.)
            web.playback(name,tick)
            a,b=native.sample(),web.sample()
            if tick==0.:
                first=api.planted(native),api.planted(web)
            for audit,stats,step,baseline in zip((native,web),(raw,exchange),(a,b),first):
                api.add(audit,stats,step,name,tick,baseline)
            for part,p in web.positions.items():
                q=api.vertices(scene.objects[part],graph)
                ids,back=mapping[part]
                error=2.*max(float(np.linalg.norm(p-q[ids],axis=1).max()),
                             float(np.linalg.norm(q-p[back],axis=1).max()))
                worst=max(worst,(error,part,tick))
            poses.append(dict(tick=tick,feet_native=a['foot_min_z_mm'],feet_glb=b['foot_min_z_mm']))
        out[name]=dict(frame=start,max_difference_mm=worst[0],part=worst[1],samples=poses)
        ok=ok and worst[0]<.02
    for row in (raw,exchange):
        ok=ok and not row['contacts'] and not row['numeric_problems'] and not row['locks']['flagged_frames']
    return dict(ok=ok,poses=out,blender=raw,exported=exchange)
