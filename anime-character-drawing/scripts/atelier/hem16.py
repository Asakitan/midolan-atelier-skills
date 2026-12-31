"""Paper drape in sewn coordinates: the outside and its own thin return.

Use a rising side arc rather than adding the *projected* side drop to every
azimuth. The pitch and the depth of the bell account for some of the drop.
"""
import numpy as np

import drape14
from ruler14 import rise


def shape(points):
    source = np.asarray(points,dtype=float)
    q = source.reshape(20,80,3).copy()
    a = np.arange(80)*np.pi/40.
    s = np.sin(a)**2
    # The lower two scallop wavelengths ride on one long lifting meridian.
    lift = 5.5*s+8.3*s*s + 1.47*np.cos(16.*a+.13*np.sin(4.*a)) - .68
    t = rise(drape14.T[10:18,None],.55,1.)
    q[10:18,:,2] += t*lift
    # A hem turns in to the dark lining, not back upward as a padded roll.
    # Settle the wide course and release most of its underturn at the lip.
    widths = np.array([-.2,-.7,-.35,.7,1.65,3.2,4.5,4.5])[:,None]
    q[10:18,:,0] += widths*np.sin(a)
    q[10:18,:,1] -= .68*widths*np.cos(a)
    # Recut the two inner stays up the same cone. At shallow angles the
    # small return and its dark wall remain continuous behind the scallops.
    q[18:,:,2] += 14.+5.*s
    q[18:,:,0] *= .924
    q[18:,:,1] = (q[18:,:,1]+1.8)*.925-1.8
    q=return_arc(q,a,s)
    return recut(flare(q)).reshape(source.shape)


def design():
    return shape(drape14.design())


def return_arc(q, a, s):
    """Apply to fitted hem16.shape's 20 x 80 grid before the final reshape."""
    bias=np.sin(2.*a)**2
    outline=q[13:15,:,:2]
    lo,hi=outline.min((0,1)),outline.max((0,1))
    c=(hi+lo)*.5
    span=(hi-lo)*.5
    # A millimetric shoulder at the widest course, no repeated flat extrema.
    crest=q[13,:,:2]
    mid=(crest.max(0)+crest.min(0))*.5
    axis=(crest-mid)/(np.ptp(crest,axis=0)*.5)
    # Compress the last course only; the forward quadrants clear the moving knee.
    lip=np.stack([np.sin(a),-np.cos(a)],axis=-1)
    lip[:,0]*=78.5+32.*(1.-s)
    lip[:,1]*=(70.+21.*rise(np.cos(a),.19,.93))*(1.+.412*s)
    rim=c+lip
    # Front centre stays at the same apparent height on the fitted 4° sheet.
    mark=q[16,0,2]+np.tan(np.deg2rad(4.))*(q[16,0,1]-rim[0,1])
    lift=1.82*bias
    turn=16.*a+.15*np.sin(4.*a)
    wave=1.54*(np.cos(turn)-1.)*(1.-s)**4-1.36*s**5-.74*s**2*np.sin(5.*a)**2
    edge=mark+lift+wave
    q[12,:,:2]=c+.994*axis*span
    q[12,:,2]=292.6+.16*wave+.25*lift
    q[13,:,:2]=c+axis*span
    q[13,:,2]=286.5+.21*wave+.35*lift
    for row,drop,retreat in ((14,.28,.091),(15,.692,.467),(16,1.,1.)):
        q[row,:,:2]=(1.-retreat)*q[13,:,:2]+retreat*rim
        q[row,:,2]=(1.-drop)*q[13,:,2]+drop*edge
    # Keep both lips paired. The stay opens slightly over the outer thigh.
    q[17]=q[16]
    q[17,:,:2]-=1.55*lip/np.linalg.norm(lip,axis=1)[:,None]
    q[17,:,2]+=.57
    q[18:,:,:2]*=1.+.056*(.4+.6*s[None,:,None])
    return q


def flare(q):
    """Preserve the hand and sleeve channel. Expand the sides, not the hair pocket."""
    a=np.arange(80)*np.pi/40.
    fore=np.cos(a)
    # The folded drawing opens farther than standing. Reserve that difference
    # for the pose; this is the common cut under all seven existing clips.
    width=np.array([.3,3.2,10.8,20.5,18.55,22.6,24.5,23.,18.,14.,14.])
    cuff=.025+.24*rise(fore,.14,-.10)+.735*rise(fore,-.10,-.42)
    side=np.ones((11,80))
    side[:4]=cuff
    side[4]=.075+.925*rise(fore,.54,-.08)
    rear=1.-.94*rise(fore,-.39,-.77)
    p=q.copy()
    p[7:18,:,0]+=width[:,None]*np.sin(a)*side*rear
    # Lower the lip and its return together. The length increment begins
    # below the fingers. Keep the rear calf clear during toe-off.
    p[11:18,:,2]-=np.array([3.6,11.5,13.5,17.5,22.,25.4,25.4])[:,None]
    p[14:18,:,1]-=np.array([1.2,3.7,6.2,6.2])[:,None]*rise(fore,.24,.86)
    p[14:18,:,1]+=np.array([1.6,10.2,20.5,20.5])[:,None]*rise(fore,-.38,-.9)
    return p


def recut(q):
    """Shape the side seam and the scallop on the flared skirt, before lifting the waist."""
    p=q.copy()
    a=np.arange(80)*np.pi/40.
    s,c=np.sin(a),np.cos(a)
    # A little more binding, with the blouse seat untouched.
    p[4:7,:,2]-=np.array([5.25,5.25,4.1])[:,None]
    # In front the widest course is 13; in profile it is two courses later.
    p[12:16,:,0]-=np.array([3.25,0.,.7,2.8])[:,None]*s**3
    p[12:16,:,1]-=np.array([-3.6,-2.,1.25,8.55])[:,None]*c**3
    p[13,:,2]-=4.4+2.35*s*s
    # Both lips turn together. The lowest standing station is invariant.
    low=p[16,:,2]
    edge=.56*(low-low.min())+.74*(1.-np.cos(12.*a+.16*np.sin(2.*a)))+.52*np.sin(5.*a+.2)**2
    delta=low.min()+edge-edge.min()-low
    p[15:18,:,2]+=np.array([.4,1.,1.])[:,None]*delta
    return _scallops(p)


def _scallops(q):
    p=q.copy()
    # One short bias near the advancing side; leave a level return on the other.
    j=np.arange(-20,60)
    d=np.interp(j,[-20,-18,-13,-10,-7,-4,0,3,5,7,10,13,16,20,23,27,33,40,48,56,59],
                  [0.,0.,2.4,.1,2.4,.4,2.6,-1.1,-.5,2.5,.75,2.7,.7,2.6,1.6,1.2,.5,.7,.4,0.,0.])
    d=np.roll((np.roll(d,1)+2.*d+np.roll(d,-1))*.25,-20)
    # Leave room for a few uneven pressure scallops on the free front.
    a=np.arange(80)*np.pi/40.
    ripple=1.7*np.cos(15.*a-1.35)*np.maximum(np.cos(a),0.)**1.5
    d=np.clip(d+ripple,q[16,:,2].min()-q[16,:,2],2.8)
    # Carry the underside with the visible edge; no change to a guide or sewn gap.
    p[15,:,2]+=.40*d-1.1*np.sin(a)**6
    p[16:18,:,2]+=d
    return p
