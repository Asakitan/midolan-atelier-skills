"""Connected silver locks on the registered neutral stations; no camera inputs."""
from functools import lru_cache

import numpy as np


# Keep the two measured Hymme paper values; place black in the actual
# transverse pen rather than allowing a lighting pass to draw the strands.
SILVER,FOLD,LINING = np.array([[228,227,228],[218,217,222],[208,207,214]],float)/255.
INK=np.array([5.,5.,9.])/255.


def _ease(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _paint(c, color, amount):
    c += (color-c)*np.clip(amount, 0., 1.)[:, None]


def _temple_light(name,c,p,n,*fields):
    if name not in ('HairFront','HairSilk'):
        return
    x,y,z=p.T
    gate=_ease(z,785.,761.)*_ease(abs(x),21.,32.)
    # Wrap the key around a common temple, retaining the sweep's own tilt.
    dome=(-.20*x-.77*y+.23*(z-725.))/np.sqrt(x*x+y*y+625.)
    light=.35*dome+.65*(-.20*n[:,0]-.77*n[:,1]+.605*n[:,2])
    low=_ease(z,752.,697.)
    away=_ease(light,.51,.10)
    cool=.07*low+.33*away+.17*_ease(light,.22,-.45)
    warm=.19*_ease(light,.52,.87)
    deep=.06*away*low
    if name=='HairFront':
        across,v,h,k=fields
        key=np.rint(abs(k)).astype(int)
        u=np.where(k>0,across,1.-across)
        gate*= (key<=10)*(.64+.36*_ease(v,1.,.89))
        # Face-side returns; roll the cut obliquely across each contact.
        cheek=_ease(u+.56*(v-.55)**2,.48,.09)*_ease(v,.29,.49)
        contact=cheek*((key==6)*_ease(v+.38*u,.80,.62)+(key==7)*_ease(v+.11*u,.98,.79))
        beneath=(key==1)*_ease(((abs(x)-62.)/9.)**2+((y+9.)/14.)**2+((z-726.)/16.)**2,1.3,.2)
        contact=np.maximum(contact,beneath)
        back=_ease(h,.25,-.54)
        rim=_ease(u,.33,.04)*_ease(v,.38,.80)
        cool+=.28*back+.34*contact+.20*rim
        deep+=back*(.14+.26*_ease(light,.24,-.55))+.31*contact
        warm*= (1.-contact)*_ease(h,.35,.88)
    _paint(c,np.array([200.,202.,211.])/255.,gate*cool)
    _paint(c,np.array([177.,180.,192.])/255.,gate*deep)
    _paint(c,np.array([243.,242.,241.])/255.,gate*warm)


def _crown_wash(c, x, y, z):
    """Underpaint only HairFront and HairShell, before all ink strokes."""
    keep = z >= 785.
    if not keep.any():
        return
    x,y,z = (v[keep] for v in (x,y,z))
    u = np.abs(x)
    # Share the two existing parting arcs: no duplicate line on the return.
    t = np.maximum(u-1.8,0.)
    lower = 805.2+t*(.104-.013*t)
    upper = 805.2+t*(.704-.032*t)
    # The actual fringe crosses the low arc as far as x=18. Release to
    # silver there, rather than leaving a bright triangular step in the cup.
    join = .2+1.45*_ease(t,22.,6.)
    cup = _ease(z-lower-join,-.35,1.55)*_ease(upper-z,-.8,.52)
    cup *= _ease(y+.35*u,-22.,-32.)*_ease(u,4.5,11.)
    # A folded bridge behind the two apices; keep the light-facing lip pale.
    inset = _ease(z,805.7,810.8)*_ease(y,-40.,-28.)*_ease(y,10.,-9.)
    cleft = inset*_ease(np.abs(x-.9)-.42*(z-809.),10.,2.)
    # Small ambient contact at the medial horn socket, never a cast on bangs.
    seat = ((u-36.)/19.)**2+((y-11.)/28.)**2+((z-792.)/21.)**2
    touch = _ease(seat,1.77,.79)*_ease(u,14.,24.)*_ease(y,34.,11.)
    amount = np.maximum.reduce((.54*cup,.62*cleft,.46*touch))
    amount *= _ease(z,785.,791.)*(.91+.09*_ease(x,-7.,8.))
    dye = np.array([200.,202.,211.])/255.
    c[keep] += (dye-c[keep])*amount[:,None]


def _part(c, x, y, z):
    t = np.abs(x)-1.8
    taper = _ease(t,-.35,.82)*_ease(t,30.9,23.8)
    face = _ease(y+.35*np.abs(x),-26.8,-28.5)
    # Withdraw the hidden return where the left lock overlaps the cap.
    first = face*(1.-_ease(x,-1.,-3.)*_ease(x,-15.,-9.)*_ease(y,-39.6,-38.5))
    for upper in (True,False):
        if upper:
            flick=.79*np.exp(-.5*((t-8.5)/3.2)**2)
            q=z-805.2-t*(.895-.043*t+.00012*t*t)-flick
            slope=.895-.086*t+.00036*t*t-flick*(t-8.5)/10.24
        else:
            q=z-805.2-t*(.088-.013*t)
            slope=.088-.026*t
        distance = np.abs(q)/np.hypot(1.,slope)
        _paint(c,INK,(first if upper else face)*_ease(distance-.36*taper,.13,-.13)*_ease(taper,0.,.33))


def _fringe_volume(c, p, n, u, v, h, key):
    """Broad forehead light with a cool turn on the free face of the fringe."""
    x, _, z = p.T
    nx, ny, nz = n.T
    # A smooth dome carries the common plane through neighbouring leaves.
    # Their actual normals retain the small changes at the rolled lower lip.
    a, b = x/62., (z-763.)/38.
    dome = (-.20*a+.77+.605*b)/np.sqrt(1.+a*a+b*b)
    exposure = .57*dome+.43*(-.20*nx-.77*ny+.605*nz)
    outside = _ease(h, -.22, .16)
    release = 1.-.35*_ease(v, .91, 1.)
    flank = _ease(u, .52, .95)*(1.-.66*_ease(h, .08, .72))
    wing = (key==-2)|(key==7)
    facet = exposure-.13*flank-.045*wing
    turn = .34*_ease(facet, .74, .38)+.40*_ease(facet, .49, .24)
    root = .18*_ease(z, 789., 801.)*_ease(z, 806., 802.)*(1.-.55*_ease(h, .10, .84))
    _paint(c, np.array([200., 202., 211.])/255., root+turn*release)
    underside = (1.-outside)*(.30+.48*_ease(exposure, .31, -.22))
    _paint(c, np.array([177., 180., 192.])/255., underside*release)

    # Two silver sweeps echo the registered ink; leave the temple unpolished.
    shine = np.zeros_like(z)
    for lane, centre, half, span, gain in ((-11.55, 779., 16., 1.95, .77),
                                         (3.44, 776., 11.5, 1.15, .52)):
        q = (z-centre)/half
        load = np.maximum(0., 1.-q*q)
        mid = lane*(1.-.00017*(z-764.)**2)
        shine += gain*load**.6*_ease(np.abs(x-mid)-span*load, .62, -.62)
    _paint(c, np.array([248., 247., 245.])/255., shine*outside*_ease(exposure, .38, .78))


def _fringe(c, x, y, z, h, v, key):
    """Differentiate the long returns on the blunt cut from the short forks."""
    # Each stroke is one cubic through the neutral arc, across all islands.
    # Two loose pairs leave a wider breathing space just right of centre.
    strokes = (
        (-9.4,-16.4,-15.55,-10.7, 798., .96, .95),
        (-6.7,-10.5, -8.3,  -6.5, 794., .91, .86),
        ( -.7, -1.5, -1.6, -1.85, 797.,1.02, .94),
        ( 4.3,  7.5,  7.7,   5.6, 795., .99, .92),
        (12.6, 14.2, 10.9,  9.15, 791., .85, .84),
    )
    pen = np.zeros_like(z)
    for a,b,d,e,top,nib,density in strokes:
        t = np.clip((top-z)/(top-738.),0.,1.)
        s = 1.-t
        line = (a*s+3.*b*t)*s*s + (3.*d*s+e*t)*t*t
        width = nib*_ease(t,0.,.22)**.54*(.83+.17*np.sin(np.pi*t)-.16*_ease(t,.87,1.))
        pen = np.maximum(pen,density*_ease(np.abs(x-line)-.5*width,.16,-.16)*_ease(t,0.,.10))
    # The last two rings span 53 grids per unit v (30 on the two wisps).
    # Carry one rose-grey return across the hem and soften it at centre.
    i = np.abs(key)
    hem = ((i>=3)&(i<=6))|(i>=10)
    dist = (1.-v)*np.where(i>=10,30.,53.)
    rim = (.50+.24*_ease(abs(x),1.,13.))*hem*_ease(dist,.92,.34)
    rim += .45*((i==2)|(i==7))*_ease(v,.89,.97)*_ease(h,.35,0.)
    face = _ease(y,-24.,-39.)*_ease(h,-.65,-.04)
    _paint(c,np.array([88.,61.,78.])/255.,rim*face)
    _paint(c,np.array([31.,28.,40.])/255.,pen*face)

    fork = np.zeros_like(z)
    for root,centre,top,cap,bow,nib in (
            (13.6,20.6,799.,760.,.0053,1.96),
            (17.7,32.1,797.,762.,.0070,1.69)):
        t = np.clip((top-z)/(top-cap),0.,1.)
        core = root+(centre-root)*t+bow*(top-cap)**2*t*(1.-t)
        load = (_ease(t,0.,.65)*_ease(t,1.,.63))**.57
        gap = np.abs(np.abs(x)-core)
        fork = np.maximum(fork,_ease(gap-.5*nib*load,.15,-.15)*_ease(load,.0,.31))
    _paint(c,INK,fork*(.70+.30*_ease(z,794.,779.))*_ease(y,-24.,-39.)*_ease(h,-.58,-.04))


# Key, start/end arc fractions, start/end meridians, bow and full nib.
# Use the local ribbon chart for the temple and the underside of the
# gathered curl. On the outer wing (9/11) the silhouette alone owns the edge.
_TEMPLE=(
    (8,.15,.823,.16,.30,.01,1.12), (7,.61,.876,.39,.32,.03,1.01),
)
_UNDER=(
    (5,.39,.742,.88,.49,-.024,1.19), (5,.622,.742,.80,.49,.035,1.02),
)


def _load(t):
    return (.86+.14*np.sin(np.pi*t))*(_ease(t,0.,.22)*_ease(t,1.,.84))**.47


@lru_cache(maxsize=3)
def _sweeps(name):
    """The same arc-length stations as the paper, cut sheet and shadow caster."""
    from pattern16 import bank
    return {code:(np.asarray(lock['s']),points) for lock,code,points in bank(name)[1]}


@lru_cache(maxsize=3)
def _widths(name):
    sweeps=_sweeps(name)
    table=np.zeros((2*max(map(abs,sweeps))+1,97))
    for key,(s,p) in sweeps.items():
        table[key]=np.interp(np.linspace(0.,1.,97),s,np.linalg.norm(p[:,4]-p[:,0],axis=1))
    return table


@lru_cache(maxsize=None)
def _spline(name,key,a,b,start,end,turn,under):
    """Fit a fixed-endpoint cubic to the pen, then return in local meridians.

    Move only across the current fibre, capped before its edge. A rounded
    turn thus follows a changed tail width without a fixed X or Z stencil.
    """
    from fringe import LENS_U
    s,p=_sweeps(name)[key]
    q=np.linspace(0.,1.,81)
    u=start+(end-start)*q+4.*turn*q*(1.-q)
    h=p[:,[0,7,6,5,4]] if under else p[:,:5]
    if key<0:
        h=h[:,::-1]
    t=a+(b-a)*q
    knots=.5+.5*LENS_U[:5]
    i=np.clip(np.searchsorted(s,t),1,len(s)-1)
    v=((t-s[i-1])/(s[i]-s[i-1]))[:,None,None]
    strips=h[i-1]+v*(h[i]-h[i-1])
    j=np.clip(np.searchsorted(knots,u),1,4)
    left=strips[np.arange(len(q)),j-1]
    edge=(strips[np.arange(len(q)),j]-left)/(knots[j]-knots[j-1])[:,None]
    p=left+edge*(u-knots[j-1])[:,None]
    line=p[0]+q[:,None]*(p[-1]-p[0])
    control=np.stack([q*(1.-q),q*(1.-q)*(2.*q-1.)],1)
    residual=line+control@np.linalg.lstsq(control,p-line,rcond=None)[0]-p
    shift=np.sum(residual*edge,axis=1)/np.maximum(np.sum(edge**2,axis=1),1.)
    cap=.085 if name=='Bangs' else .13
    return q,u+np.clip(shift,-np.minimum(cap,.64*u),np.minimum(cap,.64*(1.-u)))


# Spines and shoulder leaves use cubics on the raised side in the neutral
# ruler. Define the pen in the plane of the fall, not by the spacing of
# meridians. Oblique hooks use their own chord, including its depth of drop.
_CANOPY=(
    # key, root X Z, end X Z, bow, late turn, full nib
    (1, 12.,755., -1.7,589., 5.2,.35, 1.40),
    (-1,-16.,738.,-10.,602.,-1.8,-.5, 1.16),
    (2, 39.,688., 59.,445.,15.9,7.3, 1.35),
    (-2,-42.,676.,-69.,461.,-11.9,-9.3, 1.40),
    (3, 11.,573., 17.,403.,12.,5.1, 1.18),
    (-3,-39.,547.,-16.,408.,-12.9,-6.1, 1.16),
    (4, 102.,489., 110.,437., 7., .7, 1.04),
    (6, 93.,423., 134.,407., 4.8,.55, 1.06),
    (-4,-110.,488.,-88.,382.,-20.7,-6.6,1.07),
    (-6,-63.,400.,-76.,332.,11.4,4.2,1.10),
    (13, 82.8,671., 84.5,613.8, 6.75,2.72,.84),
    (-13,-82.9,669.3,-91.25,618.4,-4.35,-2.58,.89),
    (14, 101.6,614.4, 103.7,565., 9.18,3.10,.92),
    (-14,-104.4,614.5,-113.7,565.,-9.68,-4.96,.94),
    (15, 126.5,561.5, 99.,513.9,12.1,-1.81,1.02),
    (-15,-140.7,531.6,-115.,468.2,-13.2,2.31,1.03),
    (16, 141.8,496.8, 109.7,454.,10.15,-.86,1.),
    (-16,-155.3,476.1,-121.,426.8,-12.4,.59,1.),
    (17, 154.1,414.5, 122.7,366.1, 8.6,3.25,1.05),
    (-17,-168.2,397.55,-130.3,351.6,-9.5,-.82,1.05),
    (18,32.,399.,7.,309.,21.,.9,1.19),
)


def _canopy(c,p,h,key):
    """Measure signed normal distance on each leaf; keep the underside clear."""
    x,_,z=p.T
    for code,x0,z0,x1,z1,bow,turn,width in _CANOPY:
        i=(key==code)&(h>0.)
        if not i.any():
            continue
        dx,dz=x1-x0,z1-z0
        length=np.hypot(dx,dz)
        u,v=x[i]-x0,z[i]-z0
        t=np.clip((u*dx+v*dz)/(length*length),0.,1.)
        lens=4.*t*(1.-t)
        angle=bow+turn*(2.*t-1.)
        gap=(v*dx-u*dz)/length-angle*lens
        slope=(4.*(1.-2.*t)*angle+2.*turn*lens)/length
        dist=np.abs(gap)/np.hypot(1.,slope)
        load=_load(t)
        ink=_ease(dist-.5*width*load,.2,-.2)*_ease(load,0.,.28)*_ease(h[i],.04,.24)
        c[i]+=(INK-c[i])*ink[:,None]


def _stroke(c, name, u, v, h, key):
    t = np.clip(v*96.,0.,96.)
    j = np.minimum(t.astype(int),95)
    table = _widths(name)
    width = table[key,j]*(j+1-t)+table[key,j+1]*(t-j)
    aa = {'Bangs':.11,'HairFront':.14,'HairBack':.23}[name]
    mark = np.zeros_like(u)
    def run(paths,group,face):
        for code,a,b,start,end,turn,nib in paths:
            i = (group==code)&(v>a)&(v<b)&(face>0.)
            if not i.any():
                continue
            q=(v[i]-a)/(b-a)
            trace=np.empty_like(q)
            for bank in np.unique(key[i]):
                mask=key[i]==bank
                trace[mask]=np.interp(q[mask],*_spline(name,int(bank),a,b,start,end,turn,paths is _UNDER))
            pressure=_load(q)
            d=np.abs(u[i]-trace)*width[i]
            alpha=_ease(d-.5*nib*pressure,aa,-aa)*_ease(pressure,0.,.32)
            mark[i]=np.maximum(mark[i],alpha*_ease(face[i],0.,.12))
    if name=='HairBack':
        run(_UNDER,np.abs(key),-h)
    elif name=='HairFront':
        leaf=np.abs(key)
        run(_TEMPLE,leaf,h)
        # Cover the two grazing edges where a silk crosses the contour.
        pen=.75*(leaf==8)*_ease(v,.29,.47)*_ease(v,.81,.735)
        pen+=(leaf==1)*_ease(v,.37,.53)*_ease(v,.86,.73)
        lip=np.where(leaf==8,u,1.-u)*width
        mark=np.maximum(mark,_ease(lip-.48*pen,aa,-aa)*_ease(pen,0.,.35))
    _paint(c,INK,mark)


# The lining shares a sparse chart. Reserve dark marks for the actual locks.
# Local oblique offset, height, release pair and bow, all in standing grids.
_LEAVES=(
    (-12.,609.,-36.,555.,5.5),
    (-14.,555.,-42.,505.,7.),
    (-12.,489.,-44.,433.,8.5),
    (30.,547.,10.,510.,5.5),
    (37.,502.,9.,462.,7.),
    (34.,467.,16.,429.,4.9),
)


@lru_cache(maxsize=1)
def _lips():
    """Two independent lip guides in the fixed oblique shoulder section."""
    import pattern16, ruler14, hymme16
    from cascade import shell_sections
    from proportions import shape
    rings=shell_sections()
    raw=rings[:,[-1,rings.shape[1]//2],:]
    fitted=shape(raw.reshape(-1,3),'HairShell').reshape(raw.shape)
    q=pattern16.locks('HairShell',ruler14.hair(fitted))
    xyz=hymme16.register('HairShell',q)[::-1]
    return [(p[:,2],np.abs(p[:,0])+.46*p[:,1],p[:,1]) for p in xyz.transpose(1,0,2)]


def _lining(c,x,y,z,ny):
    """Silver facets on the mouth of the shell; graphite only on the return."""
    keep=(z>403.)&(z<650.)&(ny<.30)
    if not keep.any():
        return
    x,y,z,ny=(a[keep] for a in (x,y,z,ny))
    right,left=_lips()
    def rail(i):
        return np.where(x>0,np.interp(z,right[0],right[i]),np.interp(z,left[0],left[i]))
    r=np.abs(x)+.46*y-rail(1)
    depth=y-rail(2)-.21*np.maximum(r,0.)
    # Tuck the pen before the oblique coordinate folds back on itself.
    front=_ease(depth,1.5,-3.)
    lining=_ease(depth,7.,16.)
    z=z+(x<0.)*(6.5*_ease(z,440.,560.)-2.5)
    wash=np.zeros_like(r)
    graphite=np.zeros_like(r)
    for x0,z0,x1,z1,bow in _LEAVES:
        a,b=x1-x0,z1-z0
        length=np.hypot(a,b)
        t=np.clip(((r-x0)*a+(z-z0)*b)/(length*length),0.,1.)
        gap=((z-z0)*a-(r-x0)*b)/length-4.*bow*t*(1.-t)
        gap/=np.hypot(1.,4.*bow*(1.-2.*t)/length)
        roll=(4.*t*(1.-t))**.76
        plane=front if x0>0 else lining
        cut=_ease(gap,-.7,1.8)*_ease(gap,16.*roll+.45,6.*roll)
        wash=np.maximum(wash,cut*roll*plane)
        if x0<0:
            graphite=np.maximum(graphite,_ease(np.abs(gap),1.7,.28)*roll*plane)
    turn=_ease(ny,.30,-.13)
    c[keep]+=(MIST-c[keep])*(.45*wash*turn)[:,None]
    c[keep]+=(INK-c[keep])*(.13*graphite*turn)[:,None]

# Underpaint, not a second contour. The fold is blue-grey, never lavender.
MIST=np.array([188.,195.,204.])/255.
SKY=np.array([244.,244.,242.])/255.


def _nape(c,p,n):
    x,y,z=p.T
    # Tuck the hair under the rear sockets; fade down into the uncut cap.
    gate=_ease(y,16.,40.)*_ease(z,804.,775.)*_ease(z,661.,724.)
    roll=np.abs(x)+.0013*(z-743.)**2
    depth=_ease(roll,36.,62.)*_ease(n[:,1],.94,.28)
    # The under-curl behind the neck is part of the shell, not the face cast.
    tuck=_ease(z+.2*(np.abs(x)-40.),621.,683.)*_ease(z,750.,708.)
    tuck*=_ease(np.abs(x),69.,32.)*_ease(y,32.,57.)*_ease(n[:,1],.16,-.62)
    _paint(c,MIST,gate*(.035+.18*depth)*_ease(n[:,2],.84,.05)+.29*tuck)


def _back_wash(c,p,n,u,v,h,key):
    """One turning plane per lock; local coordinates follow the registered lengths."""
    z=p[:,2]
    k=np.abs(key)
    long=k<=4
    upper=(k==7)|(k==8)|(k==13)|(k==14)
    low=_ease(z,581.,426.)
    gate=_ease(v,.10,.36)*_ease(v,.994,.875)
    side=_ease(h,-.38,.34)
    cut=.65+.064*(key<0)+.053*(k==3)+.108*np.sin(6.8*v-1.15)
    return_face=_ease(u-cut,-.063,.075)*_ease(h,.04,.57)
    turn=_ease(h,.88,.21)
    # The back panel is wide, with one weight-bearing edge and a short return.
    rear=(.083*turn+.26*return_face+.043*(k==2)+.087*_ease(u,.30,.05)*_ease(v,.53,.72))
    # Flight leaves catch the sky; the lower crescent curls in and is cooler.
    away=_ease(-.2*n[:,0]-.77*n[:,1]+.605*n[:,2],.47,-.28)
    # Broad, nearly white flats are left between the shadow shapes.
    edge=_ease(u+.22*v+.08*h,.44,.30)
    rim=_ease(h,.25,-.16)*_ease(h,-.98,-.53)
    flap=.03*away+(.18+.09*low)*edge+(.13+.038*low)*rim
    flap+=.07*turn*side+.061*low*_ease(v,.76,.51)
    flap+=.22*_ease(h,.0,-.57)*_ease(u,.63,.82)*_ease(v,.54,.79)
    # Soft broad wedge on the two low returns; taper before a collapsed tip.
    sail=_ease(v,.52,.73)*_ease(v,.986,.84)
    lip=_ease(np.abs(u-.43-.75*(v-.61))-.127*sail,.07,-.05)
    flap+=.21*lip*sail*(k>=18)
    # Keep the three narrow underlaps from reading as hard rectangular cut-ins.
    lap=(k==12)*_ease(v,.65,.35)+(k==10)*_ease(v,.72,.54)+(k==5)*side
    flap*=1.-.76*lap
    cool=np.where(long,rear,flap)
    # A single pearl-grey return under the lifted left curl. The three
    # exposed scraps of the lining share this curve in the neutral sheet.
    join=((key==4)|(key==5)|(key==19))*side
    join*=.86*_ease(z,411.,380.)*_ease(z,300.,342.)
    offset=p[:,0]-108.+.016*(z-342.)**2
    trough=_ease(offset,-33.,-14.)*_ease(offset,7.,-7.)
    cool+=join*(.075+.18*trough-cool)
    _paint(c,MIST,gate*cool)
    # Restrained broad chalk strokes; no specular band across neighbouring tips.
    span=np.where(long,.25,.19)
    mid=.47+.067*np.sin(.93*k)+.046*(key>0)+.112*upper+.102*low
    q=(v-mid)/span
    lens=np.maximum(1.-q*q,0.)
    lane=.41+.05*(key<0)-.115*q+.034*q*q
    shine=_ease(np.abs(u-lane)-.118*lens,.065,-.060)*lens**.6
    gain=np.where(long,.32,np.where(upper,.38,.28))*(1.-.75*(k==4))
    _paint(c,SKY,shine*side*gate*gain*(1.-.72*join))


def shade(name, rgb, p, n, *fields):
    """sRGB after hymme16.register; reuse the four original arc coordinates."""
    x,y,z = p.T
    c = np.broadcast_to(SILVER,p.shape).copy()
    _temple_light(name,c,p,n,*fields)
    if name=='HairSilk':
        return c
    if name in ('HairFront','HairShell'):
        _crown_wash(c,x,y,z)
    if name=='HairShell':
        cup = _ease(n[:,1],.34,-.60)*_ease(z,785.,696.)
        _paint(c,FOLD,.246*cup)
        hinge = ((np.abs(x)-45.)/18.)**2+((z-784.)/22.)**2+((y-11.)/36.)**2
        _paint(c,LINING,.39*_ease(hinge,1.82,.61))
        _nape(c,p,n)
        _lining(c,x,y,z,n[:,1])
        _part(c,x,y,z)
        return c
    across,v,h,k = fields
    key = np.rint(k).astype(int)
    u = across if name=='Bangs' else np.where(key>0,across,1.-across)
    if name=='Bangs':
        # The forehead carries the brow. A solid lock covers it by depth.
        _fringe_volume(c,p,n,u,v,h,key)
    if name=='HairBack':
        cup = _ease(h,.22,-.67)*_ease(v,.12,.24)*_ease(v,1.,.72)
        _paint(c,FOLD,.50*cup)
        _back_wash(c,p,n,u,v,h,key)
        # Only the root end of these panels shares the head enlargement.
        # Restore the neutral metric before laying down the long back curves.
        import hymme16
        _canopy(c,hymme16.fit(name,p),h,key)
    else:
        _part(c,x,y,z)
    if name=='Bangs':
        _fringe(c,x,y,z,h,v,key)
    else:
        _stroke(c,name,u,v,h,key)
        if name=='HairFront':
            # Shoulder C in a fixed oblique section of the neutral portrait;
            # the tapered line crosses sparse bend stations without kinks.
            d=np.abs(np.hypot(.904*np.abs(x)+.427*y+8.8,z-723.)-53.3)
            load=_load(np.clip((v-.445)/.465,0.,1.))
            mark=_ease(d-.49*load,.135,-.135)*_ease(load,0.,.32)
            _paint(c,INK,mark*(np.abs(key)==6)*_ease(h,.02,.51))
    return c
