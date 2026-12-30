"""Rest-space linen profiles shared by the portrait pens and the quads."""
from math import asin, cos, pi, sin

import numpy as np

from bodice import BUTTONS, PLEATS, fold

# Sagittal curves of the shoulder, the hanging bell and bow. The stand
# touches the two upper rings; the bell opens in front of the lifted yoke.
YOKE = [(0., 16, -19, 20, 635, 0), (.17, 28, -29, 30, 628, 1),
        (.40, 44, -35.7, 38, 617, 6), (.70, 59, -42.5, 46, 602, 16),
        (.87, 65, -46.6, 49, 594, 20), (1., 69, -49.7, 51, 588, 24)]
BELL = [(2.5, -36., -33.3, 625, 0), (5., -40., -37.3, 619, 1),
        (8., -44.3, -40.6, 612, 2), (13., -49., -45., 604, 3.3),
        (19., -56.5, -50.45, 594, 4.7), (19.5, -57.8, -51.4, 592.6, 4.7),
        (18.4, -56.7, -52.15, 592, 4.7), (14.7, -52.6, -49.6, 596.1, 4.2)]
TIE_WING = ((1.3, -40.25, 621.5), (6, -40.05, 622.3), (10.6, -38.85, 623.5),
            (12.3, -43.05, 613.3), (6, -45.25, 614.8), (1.3, -45.95, 615.5))
TIE_LINE = ((2, -44.05, 618.8), (10.8, -42.15, 617))
TIE_KNOT = ((0, -40.45, 623), (3.7, -44.45, 618.7),
            (0, -47.95, 614), (-3.7, -44.45, 618.7))
SKEW = (.95, -.76, .42, -.88, .9, -.18)
PLEAT_WIDTH = (14.4, 15.4, 15.8, 15., 14.9, 13.4)
_TABLE = np.array(YOKE).T


def leaf(i, u, t, side=1):
    """One ruffle, from the button band at u=0 to the scalloped lip at u=1."""
    u,t=np.broadcast_arrays(u,t)
    top,bottom=PLEATS[i:i+2]
    belly=np.maximum(0.,np.sin(np.pi*t))**.7
    x=5.25+u*(PLEAT_WIDTH[i]+1.9*belly-1.3*(1.-t)**3)
    z=top+t*(bottom-top)+u*(1.28*(1.-2.*t)+SKEW[i]*belly)
    z+=np.sin(np.pi*u)*(.8-1.6*t+.64*SKEW[i])
    return fold(x*side,z,u,t)


def cape(t, a, ease=0.):
    """Broad scallops radiate from actual slightly offset shoulders."""
    half, front, back, height, lift = (np.interp(t,_TABLE[0],row) for row in _TABLE[1:])
    # Semi-elliptical petals with firm nicks; no change to the hem extrema.
    phase = (5*a/pi) % 1.
    lobe = 2.*(phase*(1.-phase))**.5 * max(0.,(t-.68)/.32)**1.7
    edge = 2.2*lobe + ease
    shoulder = sin(a)**2/(sin(a)**2+(cos(a)+.24)**2)
    return ((half+edge)*sin(a), (front+back)/2-((back-front)/2+edge)*cos(a),
            height+lift*shoulder-5.6*lobe+.67*ease)


def lapel(u, v):
    t = .245+.36*v-u*(.23+.042*v)+.024*sin(pi*v)
    x = .24+13.5*v+u*(13.9-5.5*v+1.4*sin(pi*v))
    a = asin(x/np.interp(t,_TABLE[0],_TABLE[1]))
    return cape(t,a,1.75+1.2*sin(pi*u)*sin(pi*v))


def rim(profile, angle):
    half, front, back, z, lift = profile
    # Carry the small V through the return of the bell. A jump at one
    # vertex would poke the lining through the outer cone at grazing angles.
    lip=max(0.,1.-abs(angle-pi)/.44)
    notch=lip*min(3.1,max(0.,(604.-z)*.31))
    return (half*sin(angle), (front+back)*.5-(back-front)*.5*cos(angle),
            z+lift*cos(angle)+notch)


def _skirt_fold(a, t):
    return 10 * a + .57 * np.sin(4 * a) + (.54 - .32 * t) * np.sin(3 * a)


def _point(x, y):
    """The little V cut at centre front belongs to the binding and its stitch."""
    return 3.8 * np.maximum(0., 1 - np.abs(x) / 9) * (y < 0)


_WAIST = [(500, 43, -52.4, 27), (498, 46, -52.7, 30), (482, 47, -50, 31),
          (460, 52, -51.9, 39), (457, 51, -52.1, 38)]
_HEM = [(452, 54, -56, 43), (435, 60, -67, 55), (405, 70, -81, 74),
        (370, 81, -94, 92), (330, 95, -104, 112), (290, 111, -114, 129),
        (255, 125, -119, 139), (236, 132.5, -124, 144), (228, 134, -125, 145),
        (222, 132, -123, 143), (217, 124, -116, 136), (214, 108, -98, 118),
        (211, 68, -57, 77)]
