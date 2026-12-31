"""Three-dimensional folded leaves. All lengths use 2 mm standing grids."""
import numpy as np
from ruler14 import rise
from hair_dye15 import chart


# Start, full change, centre spline, basal half span and relief, canted rim.
LEAVES = {
    1: (.70,.87, ((67,-7,721),(69,-8,699),(78,-12,677),(56,-19,666)),10.4,3.8,.58),
    2: (.52,.74, ((65,-15,782),(76,1,758),(89,3,740),(110,13,743)),11.2,5.9,.31),
    3: (.60,.78, ((67,9,720),(75,9,695),(91,20,684),(106,41,695)),12.2,4.4,.53),
    4: (.47,.65, ((67,7,715),(79,6,693),(83,11,676),(62,21,664)),9.8,3.4,.56)
}


def _rib(j,v,a,h):
    """Frenet section: cubic spine, continuous transverse cant, vanishing tip.

    v is normalised arc length on the parent sweep. a and h are signed
    cross-arc and relief. A secondary inner leaf ends inside the lower
    return; neither the tip nor its outline splits in oblique views.
    """
    if j==5:
        centre,_=_rib(4,.23+.72*v,.58*a,.52*h)
        return centre,rise(v,.28,.57)
    if j==10:
        # Only the distal side-silk lifts off the mantle in a profile turn.
        taper=1.-.45*rise(v,.70,1.)
        centre,_=_rib(1,.601+.35*v,.13+.20*taper*a,.56+.24*taper*h)
        return centre,rise(v,.23,.51)
    start,full,guides,width,depth,cant=LEAVES[j]
    t=np.clip((v-start)/(1.-start),0.,1.)
    r=1.-t
    p=np.asarray(guides,float)
    centre=np.stack((r**3,3.*t*r*r,3.*r*t*t,t**3),1) @ p
    dx,dy,dz=(np.stack((r*r,2.*r*t,t*t),1)@np.diff(p,axis=0)).T
    scale=np.hypot(dx,dz)
    lip=width*(1.-t**(2.7 if j<4 else 2.3))
    thickness=depth*(1.-t*t)
    normal=np.stack((-dz/scale,np.full_like(dx,cant),dx/scale),1)
    return centre+(a*lip)[:,None]*normal+(h*thickness)[:,None]*np.array([.53,-1.,-.11]),rise(v,start,full)


def reshape(name,p,key=None):
    """One signed v016 front sweep with key, or all neutral chart rows."""
    out=np.array(p,dtype=float,copy=True)
    q=out.reshape(-1,3)
    if name=='HairFront':
        c=chart(name)
        if key is not None:
            c=c[c[:,3]==key]
        u,v,h,k=c.T
        for j in (1,2,3,4,5,10):
            mask=abs(k)==j
            if mask.any():
                a=(2.*u[mask]-1.)*np.sign(k[mask])
                target,w=_rib(j,v[mask],a,h[mask])
                target[:,0]*=np.sign(k[mask])
                q[mask]+=(target-q[mask])*w[:,None]
        # Bury the inner lip where it joins the cheek. No movement at the
        # visible ear tip; keep exactly the same cut in the shadow caster.
        outer=np.where(k>0,u,1.-u)
        roll=(abs(k)==1)*rise(outer,.55,.05)*rise(v,.795,.929)*rise(v,.981,.942)
        q[:,0]-=1.5*np.sign(k)*roll
        q[:,2]+=1.1*roll
    elif name=='HairSilk':
        # Same leaves as silk.paths: mantle (two strands per side), ear-wing,
        # low-wing and turn. A strand has 12 quad rows then its two poles.
        # Move the section centre along the parent, not the four wall normals.
        for i,j in enumerate((1,1,1,1,2,2,3,3,4,4)):
            s=q[i*50:i*50+50]
            phase=np.r_[np.repeat(np.arange(1,13)/13.,4),0.,1.]
            v=.45+.433*phase if i in (1,3) else .34+.66*phase
            # Carry the turn strand past the inner lip of leaf 5; the
            # tucked underleaf reaches only .58 of the mother span.
            across,relief=(.70,.20) if j==4 else (.46,.34)
            centre,gain=_rib(j,v,across,relief)
            centre[:,0]*=np.sign(s[:,0])
            local=s.copy()
            rings=local[:48].reshape(12,4,3)
            rings-=rings.mean(1,keepdims=True)
            local[48:]=0.
            s+=(centre+local-s)*gain[:,None]
    return out
