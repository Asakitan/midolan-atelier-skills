"""Rest-pose glove landmarks in atelier space (+x right, +y back, +z up).

The positive-x hand is solved once. Mirror its *mesh*, not the joint angles.
No Blender state: the same data can be queried by the drawing tools.
"""
from dataclasses import dataclass

import numpy as np

from master import ease


# z, centre x/y, palm half-thickness, half-width. First section stays in the cuff.
WRIST = (
    (406, 99, -18, 8, 10), (390, 106, -24, 8, 10), (382, 109, -28, 8, 10),
    (376, 110.5, -29, 7.3, 9.4), (372, 111.6, -30, 6.9, 9.3),
    (368, 112.9, -31.2, 7.2, 10.9), (363, 114.4, -32.9, 7.4, 12.6),
    (357, 115.7, -34.4, 6.9, 13.9), (350, 116.7, -35.6, 6, 13.8),
)

# Index to little finger. AIST 2012, female means in mm (L10–13; B06/08/10/12).
# Flexion-crease lengths are used as ratios, not mistaken for skeletal lengths.
_LENGTH = np.array([66.5, 74.1, 69.2, 54.5])
_PIP = np.array([15.9, 16., 15., 13.2])

# Buryanov & Kotiuk 2010, Fig. 1 and Table III: percentages of web-to-tip
# length. The MCP-to-web part is hidden in the palm, not added to the glove.
_MIDDLE = np.array([30.97, 33.11, 33.61, 31.99]) / 100
_TIP = np.array([27.80, 26.32, 28.25, 33.92]) / 100
_HIDDEN = np.array([15.52, 15.33, 18.49, 24.72]) / 100

# Lee & Jung 2014, Tables 4–7: neutral forearm, shoulder at 0°. Their
# projection angles are a *shape prior*, not world-space phalanx directions.
_REST = np.array([[27, 26, 10], [32, 27, 10], [24, 32, 8], [29, 34, 12]])
_SD = np.array([[4, 8, 5], [4, 11, 5], [5, 9, 4], [7, 11, 7]])

# Midolan silhouette constraints (degrees), not anthropometric measurements.
# Lead with the index, keep middle and ring together, turn the little tip in.
_PITCH = np.array([[-1, -23, -38], [7, -14, -33], [8, -14, -33], [9, -10, -33]])
_SWEEP = np.array([[-7, -1, 4], [-6, -2, 3], [-6, -3, 0], [-4, -4, -7]])


def _directions(pitch, sweep):
    a, b = np.deg2rad(pitch), np.deg2rad(sweep)
    return np.stack([np.sin(a) * np.cos(b), np.sin(b), -np.cos(a) * np.cos(b)], axis=-1)


def joint_angles(points):
    """Unsigned 3D turns in degrees, including side sweep, not world angles."""
    d = np.diff(points, axis=-2)
    p, q = d[..., :-1, :], d[..., 1:, :]
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(p, q), axis=-1), (p * q).sum(-1)))


@dataclass(frozen=True)
class DigitPlan:
    webs: np.ndarray        # five web stations: x, y, z, half-thickness
    radii: np.ndarray      # four section radii before the PIP profile factor
    joints: np.ndarray     # (4,4,3): web, PIP, DIP, fingertip
    palm_pitch: np.ndarray
    flexion: np.ndarray    # signed successive turns in the xz drawing plane
    thumb: np.ndarray      # thenar bridge, thumb web, IP, fingertip
    thumb_radius: float

    @property
    def lengths(self):
        return np.linalg.norm(np.diff(self.joints, axis=1), axis=-1)

    @property
    def turns(self):
        # The first turn is against the fitted sagittal palm ray at this digit.
        incoming = self.joints[:, 0] - _directions(self.palm_pitch, np.zeros(4))
        return joint_angles(np.concatenate((incoming[:, None], self.joints), axis=1))


def palm_arch(center, width):
    """The knuckle arch follows cumulative finger widths, not a uniform grid."""
    t = 2 * np.r_[0., _PIP.cumsum()] / _PIP.sum() - 1
    # Quadratic fit to the glove: the central two rays sit lower and farther out.
    offsets = np.stack([1.7 + .18*t - 3.84*t*t + .72*ease(t,.35,1.), -.55 + 12.55*t,
                        -8 + 1.05*t + 4.23*t*t, 3.91 - .2*t - 1.6*t*t], axis=1)
    offsets[:,0]-=.44*np.array([0.,0.,.1,.60,1.30])
    return np.r_[center, 0.] + width / 27.6 * offsets


def _thumb(center, width):
    # Only the last two links lie outside the web. Keep the first, oblique
    # bridge inside the cuff; solve the two-link triangle along the thumb chord.
    start = center + width / 27.6 * np.array([-5.9, -10.9, 0.])
    web = start + width / 27.6 * np.array([-1.5, -5.2, -8.9])
    chord = np.array([1.25, -1.15, -19.9])
    chord /= np.linalg.norm(chord)
    across = np.array([.76, .65, 0.])
    across -= (across @ chord) * chord
    across /= np.linalg.norm(across)
    # L09/B03 is a size prior; Table III gives the IP-to-tip fraction.
    a, b = (width * 56. / 74.) * np.array([.5064, .4936])
    bend = np.deg2rad(9.)  # Lee & Jung, Table 3, neutral IP; projected into this plane
    tilt = np.arctan2(b * np.sin(bend), a + b * np.cos(bend))
    ip = web + a * (np.cos(tilt) * chord - np.sin(tilt) * across)
    tip = ip + b * (np.cos(bend - tilt) * chord + np.sin(bend - tilt) * across)
    return np.stack((start, web, ip, tip))


def digit_plan(wrist=WRIST):
    """Solve the positive-x glove from wrist loft rows (z, x, y, rx, ry)."""
    rows = np.asarray(wrist, dtype=float)
    crease, thenar, palm = rows[[4, 6, -1]][:, [1, 2, 0]]
    width = 2 * rows[-1, 4]  # design proxy for AIST diagonal breadth B03
    webs = palm_arch(palm, width)
    edges = webs[:, :3].copy()
    edges[[0, -1], 1] += (-.48, .48)  # match the boundary offsets in hands()
    base = .5 * (edges[1:] + edges[:-1])
    base[:, 2] -= .2  # web centre +.9, finger centre −1.1

    span = width * (31.1 / 27.6) * _LENGTH / _LENGTH[1]
    lengths = span[:, None] * np.stack((1 - _MIDDLE - _TIP, _MIDDLE, _TIP), axis=1)
    # Back-project the covered proximal section along the guide to estimate
    # each metacarpal ray. The wrist extension is already in the wrist loft.
    mcp = base - (_HIDDEN * span)[:, None] * _directions(_PITCH[:, 0], _SWEEP[:, 0])
    delta = mcp - crease
    axis = np.rad2deg(np.arctan2(delta[:, 0], -delta[:, 2]))

    # Weighted least squares: fit relative turns to the rest distribution
    # and their cumulative sum to the three target pitches simultaneously.
    target = axis[:, None] - _PITCH
    prior = _REST * target[:, -1:] / _REST.sum(axis=1, keepdims=True)
    cumulative = np.tril(np.ones((3, 3)))
    fit = cumulative.T / np.square([2.6, 3.8, 2.7])
    weight = 1. / _SD**2
    lhs = fit @ cumulative + np.eye(3) * weight[:, None, :]
    rhs = target @ fit.T + weight * prior
    flexion = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    pitch = axis[:, None] - np.cumsum(flexion, axis=1)
    step = lengths[..., None] * _directions(pitch, _SWEEP)
    joints = np.concatenate((base[:, None], base[:, None] + np.cumsum(step, axis=1)), axis=1)
    # The sweep multiplies the radii at t=1 (PIP) and t=2 (thumb IP).
    radii = width * _PIP / (2 * 74. * .982)
    return DigitPlan(webs, radii, joints, axis, flexion, _thumb(thenar, width),
                     width * 17.6 / (2 * 74. * .85))


# Support both sides of each bend. Move the last three rings by cap angle
# instead of closing a long conical tip. The terminal pole itself is t=3.
LEVELS=(.24,.50,.78,1.,1.21,1.54,1.79,2.,2.19,2.46,2.64,
        *(2.64+.36*np.sin(np.deg2rad([28.,53.,73.]))))
DIP=(.8523,.8654,.8576,.8778,.85)
THUMB=4


def digit_sections(joints,radius,digit,t,count=8):
    """Shared elliptic cross sections. t runs from the web (0) to tip (3).

    The 2-D pen samples more angular stations than the modelling tool. Both
    use the same tangents, knuckle radii, pad bias and rounded terminal arc.
    """
    t=np.asarray(t,float)
    j=np.minimum(t.astype(int),2)
    f=(t-j)[:,None]
    a,b=joints[j],joints[j+1]
    def unit(v):
        return v/np.linalg.norm(v,axis=1,keepdims=True)
    length=np.linalg.norm(b-a,axis=1,keepdims=True)
    before=unit(b-joints[np.maximum(j-1,0)])*length
    after=unit(joints[np.minimum(j+2,3)]-a)*length
    centre=a+(b-a)*f*f*(3.-2.*f)+(before*(1.-f)-after*f)*(f*(1.-f))
    tangent=unit((b-a)*(6.*f*(1.-f))+before*((1.-f)*(1.-3.*f))+after*(f*(3.*f-2.)))
    seed=[.76,-.65,0.] if digit==THUMB else [1.,0.,0.]
    across=unit(np.cross(tangent,seed))
    normal=np.cross(across,tangent)
    d=DIP[digit]
    width=np.interp(t,[.24,.50,.78,.91,1.,1.12,1.34,1.56,1.74,1.9,2.,2.12,2.32,2.49,2.64],
                    [1.,.956,.927,.966,.982,.957,.886,.841,.945*d,.974*d,d,.97*d,.929*d,.903*d,.89*d])
    width*=np.sqrt(1.-np.clip((t-2.64)/.36,0.,1.)**2)
    thickness=np.interp(t,[0.,1.,2.,2.67],[1.,.944,.874,.945]) if digit!=THUMB else np.ones_like(t)
    centre-=normal*(.115*radius*ease(t,2.,2.50)*ease(t,3.,2.67))[:,None]
    phi=np.arange(count)*2.*np.pi/count
    sn=np.sin(phi)
    dorsal=sn*(1.+.12*np.maximum(0.,1.-t[:,None])+.18*np.maximum(sn,0.)*np.cos(phi)**2)
    sections=across[:,None]*np.cos(phi)[None,:,None]+normal[:,None]*(dorsal*thickness[:,None])[...,None]
    return centre,centre[:,None]+sections*(radius*width)[:,None,None]
