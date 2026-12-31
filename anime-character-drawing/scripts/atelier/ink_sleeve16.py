"""Hymme sleeve ink. A matte bias seam and a six-flute cuff with a turned lip."""
import numpy as np

from sleeve import _phase, panels


def chart(name):
    """Positive arm first, then its mirror; interpolate through azimuth zero."""
    n = {'Sleeves': 23, 'Cuffs': 12}[name]
    row, col = np.divmod(np.arange(40*n), 40)
    a = col*(np.pi/20.)
    return np.tile(np.column_stack((np.sin(a), np.cos(a), row)), (2, 1))


def _rise(x, lo, hi):
    u = np.clip((x-lo)/(hi-lo), 0., 1.)
    return u*u*(3.-2.*u)


def _stroke(d, width, aa=.23):
    return _rise(d+width*.5, -aa, aa) - _rise(d-width*.5, -aa, aa)


def _mix(base, dye, coverage):
    return base + coverage[:, None]*(np.asarray(dye)-base)


def armhole(a):
    """Shared tilted cut, normal-distance scale and pressure for paper and dye."""
    s, c = np.sin(a), np.cos(a)
    radius = np.hypot(12.4*c, 18.7*s)
    height = 207.3*radius/np.hypot(radius, 19.6935*c)
    width = np.interp(a, [-1.39, -.98, -.4, .0, .47, .87, 1.37],
                         [0., .93, 1.10, 1.03, 1.24, 1.02, 0.])
    return .144-.095*s, height, .78*width


def _nib(x, y, span, knots):
    """Tapered angular run. Measure distance in grids, not the angular chart."""
    ink = 0.
    x0, y0, w0 = knots[0]
    for x1, y1, w1 in knots[1:]:
        a, b = (x-x0)*span, y-y0
        u, v = (x1-x0)*span, y1-y0
        q = np.clip((u*a+v*b)/(u*u+v*v), 0., 1.)
        d = np.hypot(a-q*u, b-q*v)
        ink = np.maximum(ink, _stroke(d, w0+(w1-w0)*q, .21))
        x0, y0, w0 = x1, y1, w1
    return ink


def _sleeve(a, t, left=False):
    phase = _phase(False, a, t)
    gather = _rise(t,.82,.96)*_rise(t,1.,.96)
    strip = _rise(np.cos(phase),.86,.95)*gather
    out = _mix([14,14,15], [23,22,24], .38*strip)
    out = _mix(out, [10,9,12], gather*_rise(np.cos(phase),-.56,-.71))
    station, height, width = armhole(a)
    out = _mix(out, [231,230,231], _stroke((t-station)*height, width))

    # Signed stations around the original 40-column cut. A little extra
    # ease on the left keeps the two inner seams distinct across the belt.
    col = a*(20./np.pi)
    marks = [.32,.417,.51,.615,.71,.785,.82,.851,.878]
    seam = np.interp(t,marks,[-5.59,-5.40,-5.77,-6.28,-6.72,-7.03,-7.19,-7.43,-7.65])
    seam += left*.76*_rise(t,.51,.714)
    width = np.interp(t,marks,[0.,.26,.46,.39,.45,.48,.42,.31,0.])
    out = _mix(out, [222,220,225], _stroke(col-seam,width,.076))

    # The return of the bias cut, not a second full-length highlight.
    # When the wrist turns over, this short line carries the upper edge.
    marks = [.554,.608,.68,.76,.84,.89,.938,.977]
    bias = np.interp(t,marks,[-2.83,-1.19,-.21,.21,.32,.44,.32,-.16])
    width = np.interp(t,marks,[0.,.21,.32,.33,.30,.33,.32,0.])
    load = (.26+.52*left)*_rise(t,.555,.658)
    out = _mix(out, [211,209,214], _stroke(col-bias,width,.084)*load)
    x = np.arctan2(-np.sin(phase),-np.cos(phase))/np.pi
    y = t*205.
    tuck = _nib(x,y,12., [(-.32,204.,0.),(-.15,197.,.54),(.29,195.,.58),(.40,199.,0.)])
    flick = _nib(x,y,12., [(-.27,203.,0.),(.08,199.,.55),(.31,197.,0.)])
    tick = np.where(np.floor(phase/(2.*np.pi))%5==4, tuck, flick)
    return _mix(out, [197,196,199], tick)


def _cuff(a, t, row, side):
    # x=0 follows each actual valley, not a regular 60-degree spoke. Turn
    # rows 10 and 11 back inside the opening after the outer lip at row 9.
    phase = _phase(True, a, t)
    k = np.floor(phase/(2.*np.pi))
    x = phase/np.pi-(2.*k+1.)
    y = t*47.+np.interp(row, [9.,10.,11.], [0.,1.7,7.4])
    radius = np.hypot((15.+13.*t)*np.cos(a), (19.55+19.25*t)*np.sin(a))
    span = np.pi*radius/(6.+.82*np.cos(2.*a+.36*t)+.84*t*np.cos(3.*a-.2))
    root = _rise(t+.024*np.cos(phase), .063,.035)
    facet = _rise(x,-.035,.012)*_rise(x,.24*t+.04,.24*t-.005)
    out = _mix([250,249,249], [237,235,239], np.maximum(root,.75*facet))
    out = _mix(out, [233,231,234], _rise(row,9.,9.3))

    # Vary the short pulls between the hands; never rotate the sewn valleys.
    v = (k.astype(int)+2*(side<0))%6
    X = x*np.where(v%2==0,1.,-1.)
    lead = np.choose(v, [-.42,-.15,.16,-.37,.34,-.24])
    start = np.choose(v, [2.5,7.,3.8,5.1,4.6,2.7])
    bottom = np.choose(v, [46.9,39.,47.,46.9,41.,47.])
    turn = np.choose(v, [.04,-.08,-.04,.03,.11,.05])
    crease = _nib(X,y,span, [(lead,start,0.),(turn,24.,1.23),(0.,bottom,1.02)])
    pull = _nib(X,y,span, [(-.62,7.,0.),(-.23,26.,.93),(-.08,30.,.98),(-.74,36.,0.)])
    cut = _nib(X,y,span, [(.19,7.,0.),(.07,23.,1.01),(.74,18.,.94),(.47,8.,0.)])
    dart = _nib(X,y,span, [(-.15,45.,0.),(-.64,36.,.88),(-.10,29.,1.04),(-.29,23.,0.)])
    tuck = np.choose(v%3, [cut,pull,dart])
    point = _nib(X,y,span, [(.06,43.,0.),(.45,34.,1.02),(.82,32.,0.)])
    corner = _nib(X,y,span, [(.52,4.,0.),(.65,10.,.88),(.21,14.,0.)])
    tuck = np.maximum(tuck, np.where((v==0)|(v==5)|(v==4),point,corner))
    chin = _nib(X,y,span, [(.04,47.,.72),(.42,51.,.84),(.73,49.,0.)])
    hem = np.maximum(_stroke(y-47.,1.,.2), _stroke(y,.86,.2))
    load = np.maximum(np.maximum(crease,hem), np.maximum(tuck,.94*chin))

    # Set transverse tucks on the crests. Stagger the two hands along the
    # bias; each mark dies before its chart ends or the facing turns in.
    crown = np.floor(phase/(2.*np.pi)+.5)
    q = crown.astype(int)%6
    u = phase/np.pi-2.*crown
    flip = (side<0)^(q==5)
    z = u*np.where(flip,-1.,1.)
    h = y+np.where(flip,1.6+3.5*z,0.)-2.4*(q==5)
    seam = _nib(z,h,span,[(-.65,34.,0.),(-.31,35.,.87),(.36,29.6,.86),(.72,32.,0.)])
    spur = _nib(z,h,span,[(-.64,38.4,0.),(.08,42.7,.91),(.61,38.,0.)])
    scratch = _nib(z,h,span,[(-.48,11.,0.),(.13,12.1,.81),(.49,5.95,0.)])
    fan = _nib(z,h,span,[(-.81,28.,0.),(-.23,25.4,.88),(.26,30.4,.86),(.74,27.4,0.)])
    lip = _nib(z,h,span,[(-.87,39.,0.),(-.14,40.,.98),(.3,36.,.83),(.76,42.,0.)])
    kick = _nib(z,h,span,[(-.54,43.8,0.),(-.14,40.,.86),(-.31,34.,0.)])
    front = np.maximum.reduce([seam,spur*np.where(flip,.64,1.),scratch])
    outer = np.maximum.reduce([fan*np.where(flip,.63,1.),lip,kick*(side>0)])
    edge = np.choose(q,[front,outer,.72*lip,.6*lip,.72*lip,np.maximum(.63*fan,lip)])
    # Slim cel shadow underneath one segment, stopping at its high point.
    cut = np.where(q==0,-.31,-.14)
    bed = np.where(q==0,35.-(z-cut)*8.,40.-(z-cut)*9.)
    dart = _rise(h-bed,-.1,.1)*_rise(h-bed,4.*(.31-z),4.*(.31-z)-.2)*_rise(z,cut,cut+.02)
    out = _mix(out, [215,211,221], .76*dart)
    return _mix(out, [20,19,22], np.maximum(load,edge))


def shade(name, rgb, p, n, *fields):
    """Neutral panel coordinates only; the atlas follows the posed skin."""
    if name not in ('Sleeves','Cuffs'):
        return rgb
    s, c, row = fields
    a = np.arctan2(s, c)
    cuff = name=='Cuffs'
    stations = panels()[int(cuff)][1]
    t = np.interp(row, np.arange(len(stations)), stations)
    return (_cuff(a,t,row,p[:,0]) if cuff else _sleeve(a,t,p[:,0]>0.))/255.
