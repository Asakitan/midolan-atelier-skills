"""White-lid studies for I00 and I04. Pass gaze(name) to visage.visage."""
import numpy as np

from master import (BROW, FRECKLES, ellipse, LASH_IN, LASH_OUT, M, OPEN_IN, OPEN_OUT, TIP_X,
                    blade, eyes, lids, orbital)
from ink_eyes16 import closed_ribbon, blink_ribbon, meet as meet_line
from ring import clip_front
from visage import break_at_rim, eye, smooth_band


def gaze(name, look, blink):
    """Look is the shared head-local (yaw, pitch) in degrees; down is positive."""
    return dict(paint_eye=_paint, closed=name=='I00', look=look, blink=1. if name=='I00' else blink)


def _paint(p, band, side, mat, gaze, clips, near):
    blink = 0. if side<0 and gaze.get('wink') else gaze['blink']
    t = .5-.5*np.cos(np.linspace(0.,np.pi,97))
    def orbit(x,h):
        return orbital(M.band(),np.column_stack((side*x,h)))

    if blink<1.:
        # The opening moves in the head chart. Intersect it with the existing
        # globe and bridge clips; a fully shut eye never paints an iris.
        x = OPEN_IN+(OPEN_OUT-OPEN_IN)*t
        y,arch = meet_line(t)
        meet = orbit(x,y)
        meet[:,2] += 4.4*arch
        upper,lower,_ = eyes(M.band(),side,t)
        rim = [((1.-blink)*u+blink*meet)@mat.T for u in (upper,lower)]
        lid = clip_front(np.vstack([rim[0],rim[1][::-1]]))
        if len(lid)>2:
            ray = np.r_[np.tan(np.radians(gaze['look'])),1.]
            aim = mat@(M.centre(side)+1000.*ray)
            eye(p,band,side,mat,dict(follow=True,target=aim),[*clips,p.clip(lid)],near,aperture_only=True)

    # Carry the two marks with the lower seam, not the moving iris.
    for x0,v0 in FRECKLES:
        station=(x0-OPEN_IN)/(OPEN_OUT-OPEN_IN)
        _,_,low,_=lids(station)
        shift=blink*(meet_line(station)[0]-low)
        mark=clip_front(orbital(band,ellipse(x0,v0+shift,2.,2.,24)*[side,1]))
        if len(mark)>2:
            p.fill(35,12,mark,'#1f181f',clip=clips)
    x = np.unique(np.r_[LASH_IN+(LASH_OUT-LASH_IN)*t,45.,52.4,90.,91.,92.,93.,94.,TIP_X])
    x,low,high = blade((x-LASH_IN)/(LASH_OUT-LASH_IN))
    _,arch = meet_line(np.clip((x-OPEN_IN)/(OPEN_OUT-OPEN_IN),0.,1.))
    def edge(v):
        if gaze['closed']:
            q = orbit(*closed_ribbon(x,v))
        else:
            q = (1.-blink)*orbit(x,v)+blink*orbit(*blink_ribbon(x,v))
        q[:,2] += 1.42+blink*(.74+4.8*arch)
        return q@mat.T
    foot,crest = edge(low),edge(high)
    loop = np.vstack([foot,crest[::-1],foot[:1]])
    white = clip_front(loop)
    if len(white)>2:
        p.fill(38,15,white,'#fffefd',clip=clips)
        i = np.searchsorted(x,52.5)
        bead = clip_front(np.vstack([crest[:i],foot[:i][::-1]]))
        p.fill(38,16,bead,'#8d2530',clip=clips)
        break_at_rim(p,38,18,loop,'#3a2133',3.45,(1.,.82,.80,.78,.69,.87,.82,.85,1.),clip=clips)
    brow = smooth_band(BROW,side,band)
    break_at_rim(p,42,20,brow,'#483451',1.62,(.04,.86,.97,.05),alpha=.64,clip=clips)
