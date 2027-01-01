"""Reen: soft hanging sleeves, crossed lacing and double ribbon tabs.

Everything lives on one standing chart (front x, shared v, profile s).
The turned hems lead into recessed lining: the source hides both hands.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin, tube


# Stations above the cuff return. At each v: R outside and inside, L inside
# and outside, then common profile limits. The panel under the sailor collar
# is a constructed join. The nearly invisible inner seams follow the skirt
# opening, allowing room for a strip of coat between arm and pleats.
_FLOW = np.array([
    [264, 198, 206, 269, 277, 939, 947],
    [270, 187.5, 204, 271, 287.5, 935, 951],
    [276, 181, 202.5, 273, 294, 931, 958],
    [282, 176, 201, 274, 300, 927, 963],
    [288, 171.4, 199.7, 275.15, 304, 923, 964.5],
    [296, 166, 197.7, 277, 309, 918, 966.5],
    [316, 153.7, 192.5, 282, 318.7, 910.5, 970.2],
    [340, 141.4, 189, 285.2, 328.1, 907, 975],
    [356, 132.4, 186.5, 287.5, 336.7, 906, 978.6],
    [378, 120, 184, 290.8, 347.9, 904, 984],
    [390, 113, 181.5, 293, 354.3, 902, 987.4],
    [416, 97.3, 176.5, 300.8, 368.6, 898.7, 994.6],
    [451, 77.1, 166.6, 312.8, 389.1, 894, 1003.1],
    [475, 62.6, 157, 322.4, 404, 891, 1008.7],
    [505, 46.1, 145.8, 332.7, 419.9, 887.6, 1013.8],
    [520, 37.9, 140.3, 338.2, 427.4, 885.3, 1017.4],
    [535, 30.2, 134.2, 342.7, 434.1, 884, 1020.1],
    [539, 29.3, 132.7, 344, 435.3, 883.8, 1020.9],
    [545, 30.2, 130.4, 346.1, 434.7, 883.5, 1021.6],
    [555, 33.6, 126.8, 349.4, 431.8, 883.6, 1022.3],
    [561, 35.6, 125.3, 351, 430.5, 883.7, 1022.5],
])


def sections(side):
    """Return [v, x_min, x_max, s_min, s_max] rails up to the gathers."""
    i = {'R': 1, 'L': 3}[side]
    return sample(_FLOW[:,[0,i,i+1,5,6]], 3, along=_FLOW[:,0])


def _power(x):
    return np.sign(x)*abs(x)**(2./2.30)


def _closed(points, faces, paint, name, **kwargs):
    """Combine a set of disjoint sewn-on elements without a material change."""
    offset = 0
    out = []
    for p,f in zip(points,faces):
        out.extend((np.asarray(f0)+offset).tolist() for f0 in f)
        offset += len(p)
    return Piece(name, np.concatenate(points), out, paint, **kwargs)


def _bias(t):
    """The sewn panel turns forward; let that twist die out toward the back."""
    return .56+.44*np.cos(t+1.)


class _Panel:
    """Material angle zero points outwards; negative angles turn to the front."""

    def __init__(self, side, anchors):
        self.side = side
        self.sign = 1 if side == 'L' else -1
        self.rows = sections(side)
        self.upper = [anchors['cuff_top_'+key+'.'+side] for key in ('outer','inner')]
        self.lower = [anchors['cuff_'+key+'.'+side] for key in ('outer','inner')]

    def cloth(self, t, v, lift=0.):
        t,v,lift = np.broadcast_arrays(t,v,lift)
        lo,hi,f,b = [np.interp(v,self.rows[:,0],a) for a in self.rows.T[1:]]
        # A hanging sleeve twists as the wrist falls away from the shoulder.
        # The knot is sewn into this bias, not placed on the camera plane.
        bias = np.interp(v,[287,300,317,339,380,455,520,541,561],[0.,.24,.865,.924,.94,.95,1.02,1.015,.975])
        if self.side == 'R':
            # The three-quarter plate still shows the far bows: the other
            # sleeve falls with a gentler rotation of its decoration strip.
            bias *= np.interp(v,[304.,320.,415.,448.,520.,561.],
                              [1.,.20,.19,.31,.32,.43])
        rate = 1.-.44*bias*np.sin(t+1.)
        bias = bias*_bias(t)
        rx,rz = .5*(hi-lo),.5*(b-f)
        c,r = np.cos(t), np.sin(t+bias)
        x = .5*(lo+hi)+self.sign*rx*_power(c)
        s = .5*(f+b)+rz*_power(r)
        # The sleeve is cut on the bias. Push ornaments along the normal,
        # never along a by-now-oblique ray from the centre of the section.
        nx = rz*rate*np.cos(t+bias)*np.maximum(abs(c),.04)**(1.-2./2.30)
        nz = rx*np.sin(t)*np.maximum(abs(r),.04)**(1.-2./2.30)
        h = lift/np.hypot(nx,nz)
        return np.stack((x+self.sign*h*nx,v,s+h*nz),-1)

    def cuff(self, t, bottom=False, inset=0., dy=0.):
        # The crest drops 25 U toward the body. Two profile corners have
        # different heights and the low point is in the front quarter.
        (xo,vo),(xi,vi) = self.lower if bottom else self.upper
        # A few units of ease between the unseen coat and the inner corner.
        xi += self.sign*((1.2 if bottom else 6.) if self.side=='L' else
                         (.9 if bottom else 3.2))
        q,r = _power(np.cos(t)), _power(np.sin(t))
        amount = 1.-2.*inset/abs(xo-xi)
        x = .5*(xo+xi)+(.5*(xo-xi)-self.sign*.58)*amount*q
        v = .5*(vo+vi)+.5*(vo-vi)*q+7.15*r*r-3.8*r+dy
        a,b = (893.8,1013.5) if bottom else (894.9,1009.5)
        s = .5*(a+b)+(.5*(b-a)-.58)*amount*_power(np.sin(t+(.945 if self.side == 'L' else .46)))
        return np.stack((x,v,s),-1)

    def gathered(self, t, k):
        top = self.cuff(t, inset=.6, dy=-.3)
        start = self.cloth(t,561.)
        k = np.asarray(k)[...,None]
        q = start+k*(top-start)
        # An eased return rather than a hard truncated cone.
        pulse = np.sin(k[...,0]*np.pi)
        q[...,0] += self.sign*.8*pulse*np.sin(3*t+.3)
        q[...,2] += 2.2*pulse*np.sin(t)
        return q

    def trace(self, t, v):
        # Evaluate a seam on the tessellated cloth, including the transition
        # into the cuff. The angular sample on either side has its own height.
        grid = self.grid
        s = t*grid.shape[1]/(2.*np.pi)
        i = np.floor(s).astype(int)
        w = (s-i)[:,None]
        rails = grid[:,i]*(1.-w) + grid[:,(i+1)%grid.shape[1]]*w
        h = rails[:,:,1]
        j = np.clip((h<=v).sum(0)-1,0,len(h)-2)
        z = np.arange(len(j))
        a,b = rails[j,z], rails[j+1,z]
        return a + ((v-a[:,1])/(b[:,1]-a[:,1]))[:,None]*(b-a)

    def shell(self):
        count = 48
        t = np.arange(count)*2.*np.pi/count
        angles = t+np.pi/count
        rows = self.cloth(t,self.rows[:,0,None])
        bands = [row for row in rows]
        # Shade by material column, so folds run continuously down the sleeve.
        color = np.where(np.cos(angles+.18)<-.45,'fold','coat')
        color = np.where(np.cos(angles-.25)>.88,'#E7E3EE',color)
        paint = color.tolist()*(len(rows)-1)

        def add(row,tone):
            bands.append(row)
            paint.extend([tone]*count if isinstance(tone,str) else tone.tolist())

        for k in (.17,.34,.51,.68,.84,1.):
            add(self.gathered(t,k),color)

        add(self.cuff(t,dy=.1),'carbon')
        add(self.cuff(t,dy=1.0),'carbon')
        add(self.cuff(t,dy=2.1),'cuff')
        add(self.cuff(t,True,dy=-1.),np.where(np.cos(angles)<-.48,'fold','coat'))
        self.grid = np.asarray(bands)
        add(self.cuff(t,True),'cuff')
        add(self.cuff(t,True,inset=1.1),'coat')
        add(self.cuff(t,True,inset=2.3,dy=-.85),'coat')
        add(self.cuff(t,True,inset=3.4,dy=-4.),'coat')
        add(self.cuff(t,inset=5.5,dy=4.5),'coat')
        inside = self.cloth(t,560.)
        inside += .36*(inside.mean(0)-inside)
        add(inside,'#83758D')
        points,faces = skin(bands)
        paint += ['coat']*count + ['#6C5C76']*count
        pressure = np.ones(len(points))
        first = len(rows)+6
        pressure[first*count+3*count:-2] = np.tile(
            np.clip(.95-.40*np.cos(t),.45,.95), len(bands)-first-3)
        return Piece('Sleeve.Bell.'+self.side, points, faces, paint, pen=.66,
                     pressure=pressure)


def _cross(panel, v, arc, angle):
    """A flat X in the pattern chart, with its own stitched thickness."""
    q = np.array([-1.,-.74,-.46,-.144,0.,.144,.46,.74,1.])
    if panel.side == 'R':
        angle -= .117
    n = len(q)
    pts, idx, faces, edges = [], {}, [], set()

    def vertex(i,j):
        if (i,j) not in idx:
            idx[i,j] = len(pts)
            pts.append((angle + arc*(q[i]+q[j])-.129*(q[i]-q[j]), v + 12.4*(q[i]-q[j])))
        return idx[i,j]

    for i in range(n-1):
        for j in range(n-1):
            if not (i in (3,4) or j in (3,4)):
                continue
            ring = [vertex(i,j),vertex(i+1,j),vertex(i+1,j+1),vertex(i,j+1)]
            faces.append(ring)
            for u,w in zip(ring,ring[1:]+ring[:1]):
                if (w,u) in edges:
                    edges.remove((w,u))
                else:
                    edges.add((u,w))
    m = len(pts)
    t,y = np.asarray(pts).T
    verts = np.vstack((panel.cloth(t,y,-.64),panel.cloth(t,y,1.05)))
    faces += [[m+u for u in f[::-1]] for f in faces]
    faces += [[u,m+u,m+w,w] for u,w in sorted(edges)]
    a,b,c = (verts[np.asarray(faces)[:,:3]]-verts.mean(0)).transpose(1,0,2)
    if (a*np.cross(b,c)).sum()<0.:
        faces = [f[::-1] for f in faces]
    return verts,faces


def _stitches(panel):
    tabs = [_cross(panel,*param) for param in
            [(331.4,.378,-.955),(368.7,.322,-.943),(406.1,.270,-.96)]]
    return _closed(*zip(*tabs),'hair','Lacing.Cross.'+panel.side,pen=.24,tone='hair')


def _bow(panel, v, depth, spread):
    # Pinched waist, two bell-shaped wings and individually rounded selvedges.
    shape = np.array([
        [-1.00, 1.2,.5, 1.8],[-.97,16.,1.3,2.0],[-.87,20.5,1.8,2.2],
        [-.60,17.0,2.1,2.6],[-.28,10.0,1.9,2.5],[-.10,4.2,1.1,1.5],
        [-.08,5.0,1.7,1.4],[.08,5.0,1.7,1.4],[.10,4.2,1.1,1.5],
        [.30,10.4,2.0,2.6],[.61,17.3,2.1,3.3],[.87,20.4,1.9,3.5],
        [.97,16.5,1.4,3.8],[1.,1.3,.5,3.8],
    ])
    k,h,w,standoff = sample(shape,2,along=shape[:,0]).T
    n = 12
    span = np.arange(n)*2*np.pi/n
    k,h,w,standoff = [f[:,None] for f in (k,h,w,standoff)]
    p = np.cos(span)
    t = depth + (spread-np.sign(k)*.060)*k*(1.-.014*p**2)
    y = v-3.4*k + p*h
    seat = standoff-.5+.79*w*np.sin(span)+np.maximum(0.,k)*4.5
    ticks = panel.cloth(t,y,seat)
    verts,faces = skin(ticks)
    color = []
    for pos in .5*(k[:-1,0]+k[1:,0]):
        for a in span+np.pi/n:
            color.append('jet' if abs(pos)<.10 or (np.sin(a)>.81 and pos<0.) else 'hair')
    color += ['hair']*(2*n)
    return Piece('Bow.'+('High.' if v<480 else 'Low.')+panel.side,
                 verts,faces,color,pen=.43,tone='hair')


def _drawing(panel):
    def mark(name, keys, *, front=False, tone='#3D354B'):
        if name == 'Patch':
            q = np.asarray(keys)
            t,v,w = np.vstack([np.linspace(a,b,k,endpoint=False)
                               for a,b,k in zip(q,q[1:],[13,7,7,11])] + [q[-1:]]).T
        else:
            t,v,w = sample(keys,7).T
        if front:
            l,r = [np.interp(v,panel.rows[:,0],a) for a in panel.rows.T[1:3]]
            if panel.sign < 0:
                t = np.interp(v,[285,350,450,555],[475.,469.,467.,465.])-t
            q = np.clip(panel.sign*(2*t-l-r)/(r-l),-.995,.995)
            t = -np.arccos(np.sign(q)*abs(q)**1.15)
        return Piece('Sleeve.'+name+'.'+panel.side,
                     *tube(panel.trace(t,v), w, steps=1, sides=6), tone)

    yield mark('Seam', [(287,288,.08),(290,314,.43),(301,366,.47),
                        (312,417,.44),(327,472,.37),(342,535,.13)], front=True)
    yield mark('Pinch', [(293,282,.08),(293,304,.37),(294.8,327,.055)], front=True)
    yield mark('Tuck', [(302.4,345,.07),(309,389,.3),(318,433,.31),(328,478,.05)],
               front=True,tone='#645A73')
    yield mark('Back', [(.26,296,.07),(-.08,326,.37),(-.08,366,.43),(-.04,417,.35),
                        (.0,465,.38),(.03,510,.42),(.065,535,.12)])
    yield mark('Through', [(-1.,421,.065),(-1.032,453,.27),(-1.09,488,.30),
                           (-1.132,505,.23),(-1.21,530,.05)], tone='#685A77')
    yield mark('Patch', [(-.72,552,.34),(-1.64,565,.43),(-1.954,581,.29),
                         (-1.31,589.8,.42),(-.713,552.9,.36)])
    yield mark('Pleat', [(-2.58,577,.06),(-2.29,588,.35),(-1.91,598,.065)])

def pieces(plan, data):
    """Both sleeves share the standing front and profile, not separate cameras."""
    for side in ('R','L'):
        panel = _Panel(side,data['sheet']['front']['body']['anchors'])
        yield panel.shell()
        yield from _drawing(panel)
        yield _stitches(panel)
        yield _bow(panel,461.,-1.03,.626)
        yield _bow(panel,515.,-1.14,.621)
