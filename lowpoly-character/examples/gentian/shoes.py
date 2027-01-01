"""Gentian's stocking, turned ankle strap, continuous vamp and lifted outsole.

Chart axes are front u, common v down, and left-facing profile u. A single
shoe has two floor contacts. Its welting is swept around the actual edge
of the upper; the arch is a bridge, not a disc cut off at the ankle.
"""
import numpy as np

from charbuild.patterns import Piece, lathe, skin, tube


_EDGE = '#090911'


def _column(rows, heights, i):
    a = np.array([(r[0], r[i]) for r in rows if r[i] is not None], float)
    return np.interp(heights, a[:, 0], a[:, 1])


def _bounds(front, profile, v):
    return [_column(a, v, k) for a in (front, profile) for k in (1, 2)]


# Clamp only the outside-front of the strap, underneath the hardware. A
# shallow bow in the seat leaves room for ankle motion without a sharp step.
_CS = .86
_SN = np.sqrt(1.-_CS**2)


def _seat(s):
    return 7.1 + .56*np.maximum(0., 1.-((s+.92)/9.83)**2)


def _relieve(p, sign, cx, inset):
    x = sign*(p[:,0]-cx)
    d = p[:,2]-666.6
    s = _SN*x + _CS*d
    h = _CS*x - _SN*d
    allowance = np.interp(p[:,1], [748.,755.,761.,766.,789.,792.,796.,800.],
                          [35.,4.5,1.7,0.,0.,1.35,4.2,8.])
    lift = np.maximum(0., h-_seat(s)+inset-allowance)
    p[:,0] -= sign*_CS*lift
    p[:,2] += _SN*lift


def _stocking(side, sign, cx, front, profile):
    # Above the hem the join is construction, not a digitised knee.
    c = 296.8 if side == 'L' else 255.0
    rows = [(590, c-18.7, c+18.7, 639., 683.),
            (624, c-16.6, c+16.6, 641.9, 682.4),
            (647, c-16.2, c+16.2, 642.7, 685.5),
            (666, c-16.5, c+16.5, 642.6, 686.9)]
    v = np.array([689., 694., 702., 716., 733., 748., 761., 766.])
    l, r, f, b = _bounds(front['calf.'+side], profile['stocking'], v)
    if side == 'L':
        r[0] += .7
    else:
        l[0] -= .8
    rows.extend(np.array([v, l, r, f, b]).T)
    rows.append((776., l[-1]+.12, r[-1]-.12, 654.3, 679.0))
    n = 24
    # A broken, very low contrast glint on the outside-front ridge tapers
    # to nothing before the ankle. Re-space two sectors, not a raised pipe.
    v,l,r,f,b = np.array(rows).T
    angle = np.tile(np.arange(n)*2*np.pi/n, (len(rows),1))
    index = 2 if sign > 0 else n-3
    width = np.interp(v, [677, 694, 702, 716, 733, 748], [.014,.024,.047,.035,.014,.01])
    angle[:,index] = sign*.70-width
    angle[:,index+1] = sign*.70+width
    x = .5*((l+r)[:,None]+(r-l)[:,None]*np.sin(angle))
    z = .5*((b+f)[:,None]-(b-f)[:,None]*np.cos(angle))
    p, faces = skin(np.stack([x, np.broadcast_to(v[:,None],x.shape), z],-1))
    _relieve(p, sign, cx, .55)
    half = ['sable']*3 + ['#15141F']*4 + ['dim']*5
    color = []
    for y in v[1:]:
        strip = half + half[::-1]
        if 688 < y <= 733:
            strip[index] = '#292835' if 694 < y < 722 else 'fold'
        color.extend(strip)
    color.extend(['dim']*(2*n))
    return Piece('Calf.'+side, p, faces, color, pen=.48, tone=_EDGE)


def _cuff(side, sign, cx):
    # Strap is relieved on its outer side for an inset frame. Both thread
    # lines are real narrow steps; the shaft and stocking enter inside.
    n = 32
    a = np.arange(n)*2*np.pi/n
    sx, sz = np.sin(a), -np.cos(a)
    rings, paint = [], []
    for y, rx, rz, color in [
        (766.4,  8.95, 12.75, 'dim'), (767.25, 10.15, 13.45, 'dim'),
        (769.25,11.25, 15.23, 'sable'), (769.53,11.42,15.50, 'fold'),
        (770.30,11.47,15.56,'#858193'), (770.67,11.46,15.51,'#464252'),
        (771.50,11.62,15.74,'dim'), (784.9,11.62,15.74,'sable'),
        (785.34,11.53,15.61,'dim'), (786.12,11.42,15.46,'#625f71'),
        (786.55,11.24,15.28,'glint'), (787.80,10.51,15.06,'dim'),
        (789.0,  9.62,14.12,'dim')]:
        x = cx + (rx - .8*np.maximum(0., sign*sx))*sx
        if rings:
            paint.extend([color]*n)
        rings.append(np.column_stack((x, np.full(n, y), 666.6 + rz*sz)))
    p, faces = skin(rings)
    _relieve(p, sign, cx, 0.)
    return Piece('Boot.Cuff.'+side, p, faces, paint+['dim']*(2*n),
                 pen=.38, tone=_EDGE)


def _metal(side, sign, cx):
    # A single bowed frame. Placing the two 2-D buckle centres directly
    # into 3-D would send its front bar through the ankle. The visible frame
    # is set on the outer-forward quadrant, not duplicated for the profile.
    def on_strap(s, y, h):
        s -= .92
        h += _seat(s)
        return [cx + sign*(_CS*h+_SN*s), 779.4+y, 666.6+_CS*s-_SN*h]

    def rim(inset, rise):
        w, h = 9.83-inset, 8.70-inset
        r = 1.55 - .32*inset
        pts = []
        for i, (sx, sy) in enumerate([(1,1), (-1,1), (-1,-1), (1,-1)]):
            x, y = sx*(w-r), sy*(h-r)
            for a in np.arange(3)*np.pi/4 + i*np.pi/2:
                pts.append(on_strap(x+r*np.cos(a), y+r*np.sin(a), rise))
            if i % 2 == 0:
                # Subdivide horizontal edges so they follow the cuff.
                for j in range(1,9):
                    pts.append(on_strap(x*(1-j*2/9), sy*h, rise))
        return pts

    rows = [(0.,-.22), (0.,.56), (.32,.95), (2.28,.95),
            (2.75,.56), (2.75,-.22)]
    r = np.array([rim(*a) for a in rows])
    m,n = r.shape[:2]
    i = np.arange(m*n).reshape(m,n)
    j = np.roll(i,-1,axis=1)
    faces = np.stack([i,j,np.roll(j,-1,axis=0),np.roll(i,-1,axis=0)],-1)
    p = r.reshape(-1,3)
    f = faces.reshape(-1,4)
    a,b,c,d = ((p-p.mean(axis=0))[f]).transpose(1,0,2)
    if np.sum(np.cross(a,c)*(d-b)) < 0:
        f = f[:,::-1]
    paint = [s for s in ['metal','silver','snow','lace','metal','metal'] for _ in range(n)]
    yield Piece('Buckle.Frame.'+side, p, f.tolist(), paint, pen=.20, tone=_EDGE)

    # Small opposing catches share the frame's skin, not the camera.
    for end, name in [(1,'Outer'),(-1,'Inner')]:
        path = [on_strap(end*s, y, z) for s,y,z in
                [(7.6,-.12,.41), (5.72,-.07,.53), (4.35,0.,.38)]]
        yield Piece('Buckle.'+name+'.'+side,
                    *tube(path, [.68,.61,.29], sides=6, steps=2), 'silver')

# Half of the last: profile coordinate, width radius and welt height. A
# rounded toe leads into a much less flared waist and then a broad heel.
# These are design sections guided by the two views, not foot anatomy.
_LAST = np.array([
    [614.15, 0.00,848.92], [614.68, 4.75,848.83], [616.55, 8.78,848.53],
    [620.25,12.12,847.80], [625.81,14.35,846.93], [632.55,15.20,846.47],
    [639.53,15.42,846.32], [646.15,15.17,846.43], [651.80,14.42,846.00],
    [656.35,13.46,843.93], [660.78,12.41,839.35], [665.14,11.54,834.30],
    [669.40,11.06,829.74], [673.64,10.81,826.43], [678.26,10.64,823.52],
    [682.40,10.00,821.40], [685.86, 8.05,820.19], [688.10, 4.69,819.49],
    [688.89, 0.00,819.15]
])


def _last(side, sign, cx, front, profile, floor):
    foot = front['boot.'+side]
    high = profile['boot_closed']
    cuts = high + [r[:2] for r in profile['boot_open']]
    n = 2*(len(_LAST)-1)
    k = np.arange(n)
    u = 2*np.pi*k/n
    sc, cc = np.sin(u), np.cos(u)
    dz, radius, welt = _LAST[np.minimum(k, n-k)].T
    dx = np.sign(sc) * radius
    # The pale line climbs faster on the medial side of each toe. Ease
    # back into the common arch by the waist of the shoe.
    inside = np.maximum(0., -sign*dx/15.42)
    welt = welt - 2.65*inside**3 * np.clip((655.-dz)/15., 0., 1.)
    toe, ankle = sum(_column(foot, np.array([849.,792.]), i) for i in [1,2])*.5
    t = np.clip((dz-640.)/36., 0., 1.)
    centre = toe + (ankle-toe)*t*t*(3.-2.*t)
    half = ['sable']*4 + ['#161521']*3 + ['#15141F']*5 + ['dim']*6
    color = half+half[::-1]
    rings, paint = [], []

    def add(x,y,z,c):
        if rings:
            paint.extend([c]*n if isinstance(c,str) else c)
        rings.append(np.column_stack(np.broadcast_arrays(x,y,z)))

    # The inside of the cuff hides the first two sections.
    for y in [777.,785.,789.,792.,796.,800.,805.,810.]:
        l,r,f,b = _bounds(foot,high,y)
        if y < 789:
            l,r,f,b = ankle-8.9,ankle+8.9,652.,681.2
        add((l+r+(r-l)*sc)/2, y, (b+f-(b-f)*cc)/2, color)
    start = rings[-1]
    # Bend the next rings towards the last: fronts follow the measured
    # instep while the backs nest under the heel counter. Common heights
    # would slice off the rise and produce a flat-bottomed sleeve.
    end = welt-1.1
    xend = centre + dx
    for yf in [815.,820.,824.,828.,832.,835.,838.,841.,844.,846.,end[0]]:
        t = (yf-810.)/(end[0]-810.)
        q = (_column(cuts,yf,1)-start[0,2])/(dz[0]-start[0,2]) if t < 1. else 1.
        z = start[:,2] + (dz-start[:,2])*(q + (t-q)*.34*(1-cc))
        y = 810. + t*(end-810.)
        x = (1-t)*start[:,0] + t*xend
        # Maintain the drawn width as the broadest section walks forward
        # from the ankle to the ball, without scaling the heel counter.
        l,r = [_column(foot,y,i) for i in (1,2)]
        lo,hi = np.argmin(x), np.argmax(x)
        delta = np.where(sc<0,l[lo]-x[lo],r[hi]-x[hi])
        x += delta*(np.abs(sc)**2) * min(1., (1.-t)*4.)
        add(x,y,z,color)

    # Shallow three-bevel lip. The coloured seam and the black platform
    # belong to the same closed manifold: no transparent sheet or z-fight.
    wide = np.clip(dx/12., -1., 1.)
    for h, flare, c in [(-.65,.27,'dim'), (-.36,.39,'metal'),
                        (.43,.39, ['metal']*2 + ['silver']*(n-4) + ['metal']*2), (.77,.23,'#625f74')]:
        add(xend+wide*flare,welt+h,dz-.45*cc*flare,c)

    # The underside rolls in at the two ends and at the transverse edges.
    # Contact is a pair of planes at v=floor; the intervening arch is open.
    rocker = np.array([[617.,floor], [646.3,floor], [649.,floor-.13],
                       [652.,858.4], [654.,857.45], [656.,855.1],
                       [660.,849.0], [664.,842.2], [668.,836.2],
                       [670.,835.4], [675.,833.4], [682.,832.5], [689.,832.0]])
    def bottom(d):
        return np.interp(d,rocker[:,0],rocker[:,1])
    front_taper = np.clip((629.-dz)/15.,0.,1.)**2
    arch = np.clip((671.-dz)/16.,0.,1.)
    shoulder = np.minimum(1.,radius/15.)**3 * arch
    # Tilt the toe lip forward, leaving daylight under the rounded extremity.
    for phase, shift, inset, drop, c in [
        (.044,-1.35,.19,0.,'fold'), (.18,-1.73,.06,0.,'#15141F'),
        (.55,-1.81,-.03,.00,'#15141F'),
        (.79,-1.65,-.37,.28,'dim'),
        (.876,-1.46,-.98,.41,'velvet'), (.931, -.83,-2.12,.56,'velvet'),
        (.973, 1.7,-5.85,.79,'dim'),
        (1.,  4.85,-8.85,1.,'dim')]:
        z = dz+front_taper*shift
        y = (welt+.77) + (bottom(z)-welt-.77)*phase
        y -= ((1.-drop)*front_taper*1.65 + shoulder*2.55*(1.-drop))*phase
        x = xend + wide*(inset*arch - .12*(1.-arch))
        add(x,y,z,c)

    # Centre-fan caps are invalid on this concave underside. Pair the two
    # perimeter rails at each depth instead, preserving all arch stations.
    p,f = skin(rings)
    b0 = len(p)-n-2
    reverse = f[-n][0] != len(p)-1
    faces = f[:-n]
    paint.extend(['dim']*n)
    for i in range(n//2):
        ids = [i, i+1, (-i-1)%n, (-i)%n]
        strip = list(dict.fromkeys(b0+j for j in ids))
        faces.append(strip[::-1] if reverse else strip)
        paint.append('dim')
    p = p[:-1]
    # Only sections tucked into the strap need the reduced cross section.
    _relieve(p[:5*n],sign,cx,.55)
    pressure = np.clip((floor-p[:,1])/1.3,0.,1.)
    return Piece('Boot.Last.'+side,p,faces,paint,pen=.44,tone=_EDGE,pressure=pressure)


def _heel(side, front, floor):
    foot = front['boot.'+side]
    cx = .5*(_column(foot,792.,1)+_column(foot,792.,2))
    rows = [(828.4,cx-7.5,cx+7.5,674.0,687.3),
            (831.8,cx-8.4,cx+8.4,671.2,688.98),
            (835.2,cx-9.35,cx+9.35,670.5,689.1),
            (855.7,cx-9.21,cx+9.21,670.9,689.0),
            (857.8,cx-8.92,cx+8.92,671.0,688.92),
            (858.6,cx-7.41,cx+7.41,671.86,688.45),
            (floor,cx-5.54,cx+5.54,673.55,686.48)]
    p,f = lathe(rows,sides=20,steps=1,power=2.95)
    colors = (['dim']*20 + (['dim']*5+['#15141F']*10+['dim']*5)*2
              + ['velvet']*60 + ['dim']*40)
    intensity = np.clip((floor-p[:,1])/1.3,0.,1.) * np.clip((p[:,1]-828.4)/3.8,0.,1.)
    return Piece('Boot.Heel.'+side,p,f,colors,pen=.4,tone=_EDGE,pressure=intensity)


def pieces(plan, data):
    """Yield chart-space solids. Both shoes use the same front floor datum."""
    front,profile = data['widths']['front'],data['widths']['profile']
    floor = float(np.mean(data['front']['floor']))
    for side,sign in [('R',-1), ('L',1)]:
        band = front['ankle_band.'+side]
        cx = .5*(_column(band,780.,1)+_column(band,780.,2))
        yield _stocking(side,sign,cx,front,profile)
        yield _cuff(side,sign,cx)
        yield from _metal(side,sign,cx)
        yield _last(side,sign,cx,front,profile,floor)
        yield _heel(side,front,floor)
