"""Drawing first: the calf, foot wedge and fabric meridians as plane curves.

Only angular samples and physical stations. No topology or 3-D file input.
When a longer toe is approved, use the same final-space displacement in
both the drawing and the standing fit. No part of the shin changes.
"""
import numpy as np

from foot_form import fit
from master import ease as _fade, interpolate, _slopes
from proportions import shape


def _soft(distance,width):
    return np.exp(-np.square(distance/width))


PREVIOUS = 4.5
EXTRA = 9.
ROLLS = (6,12,18,25,32,39,46,53,60,68,77,86)
ANKLE_CUT = 51.  # UV only; no opening in the fabric.
VIEW_CUT = 71.   # Complete inspection loop, above the two ankle folds.

# Calf: height, medial/lateral and anterior/posterior bounds.
_CALF = (
    (300, 8, 60, -23, 34), (239, 8, 57, -20, 33), (203, 9, 54, -17, 34),
    (187, 8, 54.5, -13, 36), (175, 7.6, 55.3, -10.4, 39.1), (165, 7.5, 55.5, -8.6, 40.8),
    (152, 8, 54.5, -6.8, 41.4), (142, 8.6, 52.9, -5.2, 40.7),
    (130, 9.5, 50, -3.5, 39), (105, 11, 43.5, -.4, 35), (94, 10.9, 40.5, .6, 33),
    (84, 10.3, 38, 1.3, 31.5), (VIEW_CUT, 9, 35, 2, 30), (63, 8.5, 34, 1.2, 29.6),
    (57, 8, 34, .6, 29.8), (ANKLE_CUT, 6.8, 34.3, -1, 30),
)

# The two rails of each oblique section: front -> instep, back -> heel -> sole.
# Their unequal strides let the outside turn around the heel without folding
# the short inside of the bend. Heel and metatarsal contacts are both z=0.
_TURN_BASE = (
    (-3.8, 45, 30.6, 44), (-6.1, 41.8, 31.8, 36.8), (-7.6, 39.7, 33.6, 29.5),
    (-9.1, 37.9, 35.1, 22.7), (-10.5, 36.4, 35.6, 16.4), (-11.8, 35, 35.1, 11.4),
    (-13, 33.8, 33.6, 7.1), (-14.3, 32.6, 30.8, 3.6), (-15.6, 31.4, 26.9, 1.2),
    (-17, 30.2, 22.3, 0), (-18.6, 28.9, 17, 0), (-20.2, 27.6, 11.5, .25),
    (-22, 26.2, 5.6, .57), (-24, 24.7, -.4, .8), (-26, 23.3, -6.3, .56),
    (-27.8, 22.1, -12, .19), (-29.3, 21.1, -17.5, 0), (-30.5, 20.4, -22, 0),
)

# Interpolate existing tangent runs in high-curvature zones only. The
# contact flats are still represented by their measured end stations.
def _split_turn():
    raw=np.vstack([[0.,-1.,51.,30.,51.],np.column_stack((np.arange(1,len(_TURN_BASE)+1),_TURN_BASE))])
    stations=np.sort(np.r_[raw[1:,0],.5,5.5,6.5,7.5,8.5,9.5,12.5,13.5,14.5,15.5])
    return interpolate(stations,raw,_slopes(raw))


_TURN = _split_turn()

# One edge under tension, not separate tubes. Width and relief diminish
# towards the outside. The same knots drive displacement and ink.
_CROWNS = ((-.646, .237, 1.), (-.171, .169, .91), (.187, .15, .83),
           (.512, .138, .74), (.795, .116, .59))
_TUCKS = ((-.374, .091, 1.), (.02, .078, .86), (.356, .071, .72), (.659, .065, .59))


def _turn(front, high, back, low, q, cosine):
    roll = _fade(high, 45, 20.4)
    d = cosine * (1 + .31 * roll * q * q)
    # Reduce shear where the long oblique sections roll into the arch.
    sweep = d - .57 * roll * cosine * q * q * _fade(high, 20.4, 24)
    y = (front + back + (front - back) * sweep) * .5
    z = (high + low + (high - low) * d) * .5
    # The medial edge has the higher arch; keep the outer weight-bearing
    # border much nearer the floor and the instep high on the medial side.
    arch = np.maximum(0., 1 - (y / 17) ** 2) ** 2
    half = 14.5 + 4 * _fade(y, -1, -22) - .85 * _fade(y, 20, 32)
    half -= arch * (1.94 - 1.38 * q)
    x = 20.5 + half * q
    z += arch * (2.9 - 3.55 * q) * _fade(z, 18, 0)
    z *= 1 - .068 * q * roll
    return x, y, z


def _wrap(q, cosine, angle):
    """Roll the top and bottom towards a single shallow row across the tip."""
    along, depth = np.sin(angle), np.cos(angle)
    cross = cosine * (1 + .31 * q * q)
    relief = sum(a * _soft(q - p, w) for p, w, a in _CROWNS)
    relief -= sum(.24 * a * _soft(q - p, w) for p, w, a in _TUCKS)
    # Ease into the lateral tangents: a raw |cos| makes a cusp where the
    # top and underside meet at the very ends of the transverse strip.
    bow = np.sqrt(1.16) * cross ** 2 / np.sqrt(cross ** 2 + .16)
    reach = 6 + (12.9 - 6.75 * q - .6 * q * q) * bow + 1.85 * relief
    y = -26.25 - 4.25 * cross * (1 - along) - reach * along
    # Taper by actual distance down the foot, never by row: adjacent
    # meridians progress at different speeds near the two lateral turns.
    x = 20.5 + q * (18.5 - 1.84 * _fade(y, -29, -48))
    mid = 10.2 - (.135 + .092 * q + .068 * q * q) * reach * along
    half = 10.2 - 5.1 * along + 1.65 * _fade(along, .58, .95) + 5 * along ** 3 * relief
    z = (mid + half * depth * cross) * (1 - .068 * q)
    return x, y, z


# Fit the upper envelope independently of the load-bearing side. s is distance
# from the heel divided by length. These are illustration gains, not scan data.
_DORSUM=np.array([[.36,1.],[.392,.975],[.426,.859],[.45,.797],[.49,.775],
                   [.54,.772],[.605,.778],[.72,.79],[.80,.774],[.865,.735],
                   [.91,.764],[.955,.816],[.982,.84],[1.,.84]])
_DH=_slopes(_DORSUM)
_DH[[0,-1]]=0.


def lengthen_sole(points, extra=EXTRA, *, previous=False):
    """Apply only after the standing ruler. Positive length is forward (−Y)."""
    p=np.array(points,dtype=float,copy=True)
    y,z=p[...,1],p[...,2]
    y-=extra*_fade(y,12.,-28.)*_fade(z,51.,23.)
    if previous:
        return p
    x=p[...,0]
    foot=y[z<ANKLE_CUT]
    length=np.ptp(foot)
    s=(foot.max()-y)/length
    q=np.clip((np.abs(x)-18.8)/15.6,-1.,1.)
    original=z.copy()
    gate=_fade(original,51.,43.)
    # Shorten the outer rays more than the big-toe ray, without splitting
    # the single cloth outline or moving the tip of the longest ray.
    r=np.clip((q+.48)/1.45,0.,1.)
    y+=3.85*r*(1.-_soft(r,.14))*_fade(s,.71,.895)*gate
    # Narrow waist between a round heel and the asymmetric metatarsal fan.
    fan=_fade(s,.39,.67)*_fade(s,.99,.81)
    waist=_soft(s-.355,.108)
    x+=np.sign(x)*gate*((1.31*q+.53)*fan-.72*q*waist)
    # The medial malleolus is higher. This affects only the two side planes.
    bump=_soft(s-.19,.085)*_soft(original-(26.8-2.1*q),4.2)
    x+=np.sign(x)*.71*q**3*bump*gate
    upper=interpolate(s,_DORSUM,_DH)[...,0]
    z*=1.+(upper-1.)*_fade(original,2.9,9.)*gate
    # The sculpted instep may be lower, but the visible arch is higher.
    # Clamp the displacement off before both support patches.
    t=np.clip((s-.23)/.37,0.,1.)
    z+=16*t*t*(1.-t)**2*(1.15-.5*q-.2*q*q)*_fade(original,12.,6.)
    return p


def rails(extra=EXTRA, *, previous=False):
    """Dense positive-X sections for the orthographic or perspective pens."""
    a=np.arange(96)*np.pi/48.
    q,d=np.sin(a),np.cos(a)
    rows=[]
    for z,x0,x1,y0,y1 in _CALF:
        rows.append(((x0+x1)*.5+(x1-x0)*.5*q,
                     (y0+y1)*.5-(y1-y0)*.5*d,np.full_like(q,z)))
    rows.extend(_turn(*k,q,d) for k in (_TURN_BASE if previous else _TURN))
    turn=1.-.105*_fade(np.abs(q),.89,1.)
    rows.extend(_wrap(q,d,t*turn) for t in np.radians(ROLLS))
    points=np.array(rows).transpose(0,2,1).reshape(-1,3)
    fitted=fit(points,np.tile(q,len(rows)),shape,ANKLE_CUT)
    return lengthen_sole(shape(np.array(fitted),'Legs'),extra,previous=previous).reshape(-1,len(q),3)
