"""Reen: open coat, rolled facing, lower bows and outlined appliques.

Construction in front u, shared v (down), and profile u (toward the back).
The blue opening and the back silhouette are observed. The underarm, ease,
thickness, bow depth and the return at the back hem are tailoring choices.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin
import jacket


# (height, image-left radius, image-right radius, side turn, posterior).
# The sleeves cover the sides of these rails down to the cuffs. In the lower
# part the upper skirt has to fit inside the return, not behind a flat panel.
_CX = 237.5388
_CUTS = np.array([
    [260, 28, 28, 944, 957],
    [264, 40, 40, 945, 960],
    [270, 50, 50, 946, 964],
    [282, 54, 54, 946, 966.8],
    [298, 51, 51, 942, 969],
    [316, 48, 48, 938, 971],
    [325, 47.5, 47.5, 938, 973.4],
    [340, 47, 47, 938, 977],
    [356, 48.5, 48.5, 938, 980.8],
    [378, 50.5, 51.2, 938, 986.6],
    [390, 52, 53, 938, 990.3],
    [416, 58.5, 60.3, 938, 999.2],
    [451, 69, 73, 939, 1011.2],
    [475, 78, 82.5, 941, 1019.4],
    [520, 96, 98, 942, 1034.6],
    [535, 102, 103, 943, 1039.7],
    [555, 109, 110, 944, 1046.3],
    [580, 116, 118, 945, 1054.5],
    [608, 123, 124, 946, 1063.6],
    [620, 125, 127, 946, 1067.2],
    [628, 128, 130, 949, 1070.1],
    [633, 139, 139, 954, 1071.6],
    [638, 159, 155, 959, 1072.8],
    [651, 172, 164, 961, 1077.],
    [666, 181, 174, 961, 1081.3],
    [680, 186.4, 178.4, 959, 1085.5],
    [696, 192, 185, 955, 1090.3],
    [710, 196.3, 189.2, 951, 1094.3],
    [718, 199, 191, 949, 1096],
    [729, 202.4, 192.9, 946, 1081],
    [739, 202.4, 192.9, 946, 1065.5],
    [748, 202.4, 192.9, 946, 1040],
    [756, 202.4, 192.9, 946, 1008],
    [765, 202.4, 192.9, 946, 980],
], dtype=float)


def _opening(data):
    """Expose the sailor bib, then the front widths read on the navy cloth."""
    sheet = data['sheet']
    top = sheet['front']['body']['sections']['dark_dress_sections']
    side = sheet['side']['body']['sections']['dark_dress_sections']
    rows = []
    for v,w in ((260,19.),(264,29.),(270,34.),(280,33.),(297,33.4),(315,35.)):
        rows.append([v, _CX-w, _CX+w, jacket.front_u(_CX+w,v)-2.3])
    for (v,l,r),(_,_,s) in zip(top,side):
        rows.append([v, l-.45, r+.45, s-2.2])
    # The inside corners reappear from under the raised sides of the dress.
    # A forward fold on the far facing accounts for the second profile edge.
    rows.extend([
        [638,113.3,365.1,868.],
        [648,111.8,366.6,867.6],
        [654,111.5,366.6,867.5],
        [658,112.6,363.,867.5],
        [662,127.,345.,868.],
        [666,137.2,335.4,868.7],
        [677,136.,337.,868.6],
        [700,133.2,340.6,868.4],
        [720,130.1,343.3,868.1],
        [742,126.6,346.,868.],
        [765,123.8,348.5,868.4],
    ])
    return _table(np.asarray(rows,float))


def _table(rows):
    section = sample(rows,3,along=rows[:,0])
    return lambda v: tuple(np.interp(v,section[:,0],a) for a in section.T[1:])


def _outline(data):
    """One continuous U. q=0 at the open front; q=1 side; q=2 centre back."""
    rails, opening = _table(_CUTS), _opening(data)
    turnback = _table(np.array([[655.,0.],[669.,7.],[692.,14.],[715.,22.],
                                [732.,26.5],[746.,13.5],[765.,-7.]]))

    def line(sign,q,v):
        lo,hi,turn,back = rails(v)
        l,r,edge = opening(v)
        opening_radius = np.where(sign<0, _CX-l, r-_CX)
        width = np.where(sign<0,lo,hi)
        extra, = turnback(v)
        edge = edge-np.where(sign<0,extra,0.)
        a = np.clip(q,0.,1.)
        # Ease out from the leading edge, turn with zero lateral derivative.
        fold = np.interp(v,[627.,637.,678.,698.],[0.,.94,.94,0.])
        flow = (2.*a-a*a)*(1.-fold) + fold*(5.-4.*a)*a**4
        roll = np.interp(v,[686.,705.],[0.,1.])
        flow = (1.-roll)*flow + roll*(a+a*a*(1.-a))
        angle = np.clip(q-1.,0.,1.)*(np.pi*.5)
        radius = (opening_radius+(width-opening_radius)*flow)*np.cos(angle)
        d = edge + (turn-edge)*a + (back-turn)*np.sin(angle)
        # The hem is a continuous return. The right front turns farther
        # toward the back below the free edge; the left one falls straight.
        rise = np.sin(angle)
        base = 729.1+30.7*rise**2
        start = 692.3+29.3*rise**2
        _,_,start_turn,start_back = rails(start)
        bridge = start_turn + (start_back-start_turn)*rise
        rear_tip = 946.+158.*rise-119.*rise**7
        closed = np.clip((v-start)/(base-start),0.,1.)
        d = np.where((q>1.)&(v>=start),bridge+(rear_tip-bridge)*closed,d)
        reach = np.interp(v,[671.,709.,729.,750.,764.],[0.,.52,1.,1.,1.])
        spread = 32.*a+64.*a*(1.-a)
        d += np.where(sign<0,reach*spread*(1.-rise)**2,0.)
        return np.stack(np.broadcast_arrays(_CX+sign*radius,v,d),axis=-1)

    return line


def _wrap(data):
    line = _outline(data)
    half = np.r_[0., 1./24., np.linspace(1./12.,1.,12), np.linspace(1.,2.,19)[1:]]
    q = np.r_[half,half[-2::-1]]
    sign = np.where(np.arange(len(q))<len(half),-1.,1.)
    # Lower band: the frontal free tips are longer than the side corners.
    # The inside back hem is inferred from the strip between the stockings.
    front = np.minimum(q,1.)
    rear = np.sin(np.maximum(q-1.,0.)*np.pi*.5)
    f = front+front*front*(1.-front)
    low = 729.1+35.25*(1.-f**1.95) + 30.7*rear**2
    stripe = 692.3+28.8*(1.-f**1.75) + 29.3*rear**2
    upper = np.r_[_CUTS[_CUTS[:,0]<=651,0],654.,658.,660.,662.,664.,666.,671.,677.]
    heights = np.vstack((np.broadcast_to(upper[:,None],(len(upper),len(q))),
                         677.+.33*(stripe-677.), 677.+.67*(stripe-677.), stripe-.45, stripe+.45,
                         stripe*.66+low*.34, stripe*.34+low*.66, low-1.2,low))
    out = line(sign,q,heights)
    # Offset the lining in actual surface normals so it stays underneath
    # even where the profile turns sharply back to the calf.
    du = np.gradient(out,axis=1)
    dv = np.gradient(out,axis=0)
    normal = np.cross(du,dv)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    inside = out - .92*normal
    rows,n = heights.shape
    count = rows*n
    pts = np.vstack((out.reshape(-1,3),inside.reshape(-1,3)))
    faces, colors = [], []
    for row in range(rows-1):
        for col in range(n-1):
            a = row*n+col
            # Paired diagonals are important at doubly curved folds.
            for face in ([a,a+1,a+n+1],[a,a+n+1,a+n]):
                faces.extend([face,[k+count for k in reversed(face)]])
            if row==rows-6:
                colors.extend(['#42394F','#514358'])
            elif row>=rows-5:
                colors.extend(['#E9E4F0','coat'])
            else:
                colors.extend(['coat','fold'])
            colors.extend(colors[-2:])
    grid = np.arange(count).reshape(rows,n)
    rim = np.r_[grid[0,:-1],grid[:-1,-1],grid[-1,:0:-1],grid[:0:-1,0]].tolist()
    for a,b in zip(rim,rim[1:]+rim[:1]):
        faces.append([a,a+count,b+count,b])
        colors.append('hem')
    # The return already has a coloured welt. An inflated contour on the
    # inside of this tight reverse fold would draw overlapping ink spikes.
    taper = np.interp(heights,[644.,658.,695.,710.],[0.,1.,1.,0.])
    pressure = 1.-taper*np.clip((.73-q)/.24,0.,1.)
    return Piece('Wrap.OpenBack',pts,faces,colors,pen=.56,tone='carbon',
                 pressure=np.tile(pressure.ravel(),2)), out


def _combine(name, meshes, pen=0., tone='carbon'):
    vertices, faces, color = [], [], []
    offset = 0
    for p,f,c in meshes:
        faces.extend([[i+offset for i in face] for face in f])
        vertices.append(p)
        color.extend([c]*len(f) if isinstance(c,str) else c)
        offset += len(p)
    return Piece(name, np.vstack(vertices), faces, color, pen=pen, tone=tone)


# Each wing is a folded solid, not a flat black mark. The flared ends have
# rounded returns and a small shear, matching the lower tip toward the skirt.
def _wing(sign, outer):
    knot = 168.2 if sign<0 else 157.7
    if outer:
        limit = 194.6 if sign<0 else 186.5
        rows = [[0.,652.,5.2,2.5],[.34,649.8,14.5,4.7],[.65,649.,21.,5.25],
                [.81,650.5,24.7,4.25],[.94,651.,20.3,2.7],[1.,652.,7.2,.68]]
        depth = 40.
    else:
        limit = 136.0 if sign<0 else 134.2
        rows = [[0.,653.,5.1,2.5],[.34,655.5,15.7,4.8],[.67,659.,21.3,5.5],
                [.84,661.,23.6,4.6],[.96,661.4,23.9,2.7],[1.,662.2,13.5,.85]]
        depth = -46.
    t, mid, height, width = sample(rows,2).T[:,:,None]
    phi = np.arange(16)*(2.*np.pi/16)
    s,c = np.sin(phi),np.cos(phi)
    fold = width*c*(1.-.28*np.cos(6.*phi)*(1.-t)**2)
    skew = t*height*s*(.07 if outer else .17)
    r = knot+(limit-knot)*t + skew + .67*fold
    d = 940.+t*depth - .79*fold
    v = mid + height*s
    return np.stack((_CX+sign*r,v,d),-1)


def _bows():
    # Each knot is part of the same continuous fabric as its two wings.
    for sign, side in ((-1.,'R'),(1.,'L')):
        inner = _wing(sign,False)
        outer = _wing(sign,True)
        center = .5*(inner[0]+outer[0])
        phi = np.arange(16)*(np.pi/8)
        center[:,2] += 2.6*np.minimum(0.,np.cos(phi))**2
        center[:,1] += .5*np.sin(phi)
        step = np.array([sign*3.35,0.,4.1])
        rings = np.concatenate([inner[:0:-1],(center-step)[None],center[None],
                                (center+step)[None],outer[1:]])
        p,f = skin(rings)
        colors = ['hair' if abs(i-10.5)<1.6 else
                  '#100D1B' if abs(i-10.5)<4.1 and j in (1,14) else
                  '#05030C' if j in (5,6,7,8,9,10) else 'jet'
                  for i in range(len(rings)-1) for j in range(16)]
        colors += ['hair']*32
        yield Piece('Coat.Bow.'+side,p,f,colors,pen=.48,tone='hair')


def _fillet(points):
    # A rounded corner retains a distinct seam without crossing two tubes.
    line = []
    xy = np.array(points,float)
    for a,b,c in zip(np.roll(xy,1,axis=0),xy,np.roll(xy,-1,axis=0)):
        first = b+.07*(a-b)
        last = b+.07*(c-b)
        for t in (0.,.5):
            line.append((1-t)**2*first+2*t*(1-t)*b+t*t*last)
        line.extend(np.linspace(last,c+.07*(b-c),11,endpoint=False))
    return np.array(line)


def _loop(curve):
    def unit(p):
        return p/np.linalg.norm(p,axis=1,keepdims=True)
    tang = unit(np.roll(curve,-1,axis=0)-curve)
    axis = unit(tang+np.roll(tang,1,axis=0))
    u = unit(np.stack((-axis[:,1],axis[:,0],np.zeros(len(curve))),axis=1))
    v = np.cross(axis,u)
    a = np.linspace(0,2*np.pi,6,endpoint=False)[:,None]
    path = curve[:,None]+.35*(u[:,None]*np.cos(a)+v[:,None]*np.sin(a))
    p,f = skin(path,ends=False)
    n = len(a)
    for i in range(n):
        j = (i+1)%n
        quad = [len(p)-n+i,len(p)-n+j,j,i]
        f.append(quad if f[0][0]==0 else quad[::-1])
    return p,f,'#443A53'


def _surface(out):
    # Contour marks sink slightly into the actual tessellated cloth. The
    # screen-space construction rays run once, here, never in the viewer.
    i = np.arange(out.shape[0]*out.shape[1]).reshape(out.shape[:2])
    a = i[:-1,:-1].ravel()
    m = out.shape[1]
    faces = np.vstack((np.c_[a,a+1,a+m+1],np.c_[a,a+m+1,a+m]))
    tri = out.reshape(-1,3)[faces]
    tri = tri[tri[:,:,1].max(1)>680.]
    p0 = tri[:,0]
    e, f = tri[:,1]-p0, tri[:,2]-p0
    det = e[:,0]*f[:,1] - e[:,1]*f[:,0]

    def drape(xy, back=False):
        u,v = (np.asarray(xy)[:,None,:]-p0[None,:,:2]).transpose(2,0,1)
        j = (u*f[:,1]-v*f[:,0])/det
        k = (v*e[:,0]-u*e[:,1])/det
        depth = p0[:,2]+j*e[:,2]+k*f[:,2]
        hit = (j>=-1.e-8)&(k>=-1.e-8)&(j+k<=1.+1.e-8)
        if back:
            return np.c_[xy,np.max(np.where(hit,depth,-np.inf),axis=1)]
        return np.c_[xy,np.min(np.where(hit,depth,np.inf),axis=1)]

    return drape


def _facing(drape, side, start):
    # The lower facing turns under the front edge and follows the calf.
    # It is a sewn return inside the coat, not a cuff or a leg extension.
    u = np.linspace(0.,1.,16)[None,:]
    bottom = 761.1 - 18.1*np.maximum((u-.46)/.54,0.)**3
    stripe = 721.1-4.*u-8.*u*u
    v = np.vstack((np.full_like(u,685.),np.full_like(u,700.),stripe-.4,stripe+.4,
                   stripe*.65+bottom*.35, stripe*.35+bottom*.65,bottom-.6,bottom))

    def panel(x):
        x = x + 1.2*np.sin(u*np.pi) + np.zeros_like(v)
        s = drape(np.stack((x[:,0],v[:,0]),axis=1))[:,2,None]
        b = drape(np.stack((x[:,-1],v[:,-1]),axis=1),back=True)[:,2,None]
        seam = .66 if side == 'L' else 1.22
        d = (1.-u)*(s+seam)+u*(b-.53)
        return np.stack((x,v,d),axis=-1).reshape(-1,3)

    p = np.vstack((panel(start),panel(start-.88)))
    rows,n = v.shape
    count = n*rows
    faces = []
    for j in range(rows-1):
        for k in range(n-1):
            a = j*n+k
            for f in ([a,a+n,a+n+1],[a,a+n+1,a+1]):
                faces.extend([f,[count+z for z in reversed(f)]])
    g = np.arange(count).reshape(rows,n)
    rim = np.r_[g[0,:-1],g[:-1,-1],g[-1,:0:-1],g[:0:-1,0]].tolist()
    for a,b in zip(rim,rim[1:]+rim[:1]):
        faces.append([a,b,b+count,a+count])
    shades = ['fold','fold','#544960','coat','coat','coat','#53495F']
    colors = [shade for shade in shades for _ in range(4*(n-1))]
    colors += ['coat']*len(rim)
    return Piece('Wrap.Facing.'+side,p,faces,colors,pen=.42,tone='carbon',
                 pressure=np.clip((p[:,1]-712.)/30.,0.,1.))


def _appliques(drape):
    for side, motifs in (
        ('R',[[[105.7,708.7],[118.9,689.7],[126.3,712.8]],
              [[93.6,752.4],[102.6,732.7],[122.2,726.5],[117.6,756.5]]]),
        ('L',[[[345.4,713.5],[352.4,690.6],[366.4,709.6]],
              [[347.3,726.8],[365.1,737.7],[373.,752.5],[353.3,756.7]]]),
    ):
        edges = []
        for contour in motifs:
            route = drape(_fillet(contour))
            route[:,2] -= .12
            edges.append(_loop(route))
        yield _combine('Wrap.Emblems.'+side,edges)


def pieces(plan,data):
    """Standing coat, below-cuff knots and matched openwork badges."""
    cloth, grid = _wrap(data)
    yield cloth
    yield from _bows()
    drape = _surface(grid)
    yield from _appliques(drape)
    yield _facing(drape,'L',350.8)
    yield _facing(drape,'R',120.3)
