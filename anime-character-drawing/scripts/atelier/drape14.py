"""Standing v014 skirt. Columns start at centre front and turn towards +X."""

import numpy as np

from ruler14 import bodice, rise
from blouse14 import belt
from figure_skirt import _cloth
from linen import _HEM, _WAIST, _skirt_fold
from proportions import shape


HEM = 16
_ANGLE = np.arange(80)*np.pi/40.


def original():
    """Reconstruct the v012 cutting block, including both returned edges."""
    rows = np.asarray(_WAIST + _HEM, dtype=float)
    block = _cloth(_ANGLE, rows[:, None, 0])

    def turn(i, width, up):
        centre = np.array([0., rows[i, 2:].mean(), 0.])
        return centre + (block[i]-centre)*[width, width, 1.] + [0., 0., up]

    q = np.concatenate([turn(0, .973, .32)[None], block, turn(-1, .989, .57)[None]])
    return shape(q.reshape(-1, 3), 'Skirt').reshape(20, 80, 3)


# Row 6 is the release below the belt. Use standing heights: fitting the
# original sagittal taper twice would pull the skirt back under the knees.
_BLOCK = original()
_TOP = belt(bodice(_BLOCK[:7]))[6,:,2].mean()
_LOW = 256.6
_ROW = np.array([_TOP, 508., 465., 421., 378., 337., 301., 281.6, 268.5,
                 _LOW+3.2, _LOW])
# The UV shader reads the same length parameter, also on the inside wall.
T = np.clip((_TOP-np.r_[np.full(6, _TOP), _ROW, _LOW+.57, _ROW[3], _ROW[3]+1.65])
            / (_TOP-_LOW), 0., 1.)


def fold(a, t):
    """Continuous ten-pleat phase in radians; a cosine peak is a ridge."""
    a, t = np.asarray(a), np.asarray(t)
    # The break at the hip wanders slightly while the two sewn ends stay
    # on their original meridians. The cloth and dye use the same phase.
    ease = 4.*t*(1.-t)
    return _skirt_fold(a,t) + ease*(.22*np.sin(2.*a-.47) + .075*np.sin(7.*a+.1))


def _inside(ring, centre, inset, rise):
    q = ring.copy()
    radial = q[:, :2] - [0., centre]
    q[:, :2] -= inset*radial/np.linalg.norm(radial, axis=1)[:, None]
    q[:, 2] += rise
    return q


def _fields(a, t, level, ridge):
    sn, cs = np.sin(a), np.cos(a)
    bias = np.abs(np.sin(2.*a))
    shoulder = .92*rise(t, .70, .98)*(1.-rise(bias, .45, .96))
    pleat = ridge + .16*(1.-ridge**2)
    soft = pleat + shoulder*(.55+.4*np.cos(2.*a)-pleat)
    wave = 1. + (.033+.0065*np.cos(3.*a))*t*(1.35-.35*t)*soft
    tip = (1.-rise(np.abs(cs), .22, .54))*(.27-2.86*ridge)
    valley = (2.25*(1.-rise(np.abs(sn), .30, .54))+1.55*bias**2)*np.maximum(-ridge, 0.)
    drop = 1.6*rise(bias, .14, .86) + 2.9*ridge + 2.25*sn**2 + tip + valley
    # A longer scallop rises below the sleeve, a short one half a
    # pitch later. The shared arc remains a single thin edge.
    drop += .95*ridge + .92*np.cos(4.*a+.5) + .61*np.sin(3.*a+.7)
    return wave, level[:, None]+t**3*drop


def _cut(source):
    q = source.copy()
    q[:7] = belt(bodice(q[:7]))
    sn, cs = np.sin(_ANGLE), np.cos(_ANGLE)
    t = T[6:HEM+1, None]
    ridge = np.cos(fold(_ANGLE,t))
    wave,z = _fields(_ANGLE,t,_ROW,ridge)
    # Round through the cuff line to the greatest breadth in row 13.
    half = np.array([41.99,47.85,60.0,73.5,84.6,99.,111.2,115.9,114.7,111.5,107.85])
    depth = np.array([40.8,48.7,60.5,71.0,81.6,94.1,103.1,106.9,106.2,102.8,99.6])
    centre = -5.7 + 9.8*t
    x = half[:,None]*wave*np.sign(sn)*np.abs(sn)**(2./2.05)
    y = centre - depth[:,None]*wave*np.sign(cs)*np.abs(cs)**(2./2.05)
    q[7:HEM+1] = np.stack([x,y,z],axis=-1)[1:]
    q[17] = _inside(q[HEM],centre[-1,0],1.55,.57)
    q[18] = _inside(q[9],centre[3,0],6.,0.)
    q[19] = _inside(q[9],centre[3,0],6.5,1.65)
    return q


def design():
    """Return all 20 × 80 standing points directly from the drawing block."""
    return _cut(_BLOCK)


def reshape(points):
    """Keep the same belt seams, ring order, triangulation and UV layout."""
    source = np.asarray(points, dtype=float).reshape(20, 80, 3)
    return _cut(source).reshape(1600, 3)
