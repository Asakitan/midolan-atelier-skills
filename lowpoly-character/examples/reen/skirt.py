"""Reen: pressed navy panels under the pale wrap, in native paper units."""
import numpy as np

from charbuild.patterns import Piece, sample, skin


# Height, two exposed ends of the front, forward reach, side cut, concealed
# back support and the small side allowance UNDER the coat. The concealed
# supports are a tailoring choice; the side cut is not the depth of the back.
_SECTIONS = np.array([
    [368,198.8,276.8,891.0,908.0,969.0,3.5],
    [376,194.9,280.9,885.8,902.7,972.5,3.2],
    [378,194.5,281.2,885.5,902.4,973.0,3.6],
    [390,192.3,284.1,882.4,902.4,977.0,3.6],
    [416,185.8,291.8,875.0,900.6,986.0,3.6],
    [451,174.7,304.6,863.6,892.5,998.0,3.6],
    [475,165.6,313.7,855.2,887.6,1006.,3.6],
    [520,147.9,329.6,839.7,880.2,1020.,3.6],
    [535,141.8,334.5,834.6,878.3,1024.,3.6],
    [555,134.5,341.4,827.8,876.2,1030.,3.6],
    [580,126.7,349.4,820.0,873.7,1038.,3.6],
    [586,125.2,350.0,818.1,873.3,1040.,3.6],
    [608,119.6,356.6,811.5,871.7,1046.,3.6],
    [620,117.1,360.3,808.1,871.0,1049.,3.6],
    [638,113.9,364.6,803.8,870.2,1053.,2.0],
    [649,112.3,366.1,802.4,870.0,1055.,.5],
    [658,111.8,366.2,802.4,869.5,1057.,.25],
    [677,111.8,366.2,802.4,869.5,1059.,.25],
])


def _at(v):
    l,r,front,cut,back,ease=(np.interp(v,_SECTIONS[:,0],c) for c in _SECTIONS.T[1:])
    # The measured boundary is shared with the pale facing. Leave room for
    # its inside edge as it turns back towards the centre at the bottom.
    tucked=_fade(v,367.,376.)
    drop=_fade(v,548.,637.)
    pad=tucked*(1.32+drop*.54)
    return l+pad,r-pad,front,cut+1.45*tucked,back,ease*(1.-.52*drop)


def envelope(v):
    """Outer scaffold before local hems end, for positioning the wrap."""
    left,right,front,_,back,ease=_at(v)
    return left-ease,right+ease,front,back


# Individual crease tracks, not a uniform circular pleat multiplier. The
# diagonal right train and the upright left box pleat change width at
# different rates. Columns at 0 and 11 are supplied by the visible ends.
# Between the cuff and the jacket, covered creases run to their sewn roots.
_FRONT = np.array([
    [368,200.5,202.7,207.4,211.5,219.0,232.2,246.1,249.3,260.7,270.5],
    [378,196.3,198.7,204.3,210.5,219.5,233.0,248.0,251.2,262.1,274.3],
    [390,194.4,197.2,203.9,206.6,215.2,232.1,251.0,253.7,266.1,277.1],
    [410,189.7,192.8,202.6,205.2,218.0,232.7,255.2,257.5,271.9,282.8],
    [430,184.0,186.6,201.0,203.2,221.5,233.1,260.2,262.3,276.6,289.1],
    [451,176.9,179.7,199.9,202.1,225.5,234.2,265.1,267.7,282.8,295.6],
    [475,168.3,173.1,198.1,200.2,229.5,236.1,271.0,274.0,290.0,303.0],
    [500,160.2,166.7,196.9,199.1,234.0,239.3,275.2,280.7,297.1,309.0],
    [520,152.2,161.9,195.9,198.2,237.5,242.8,279.0,286.2,302.9,315.2],
    [550,146.0,154.9,195.0,198.0,242.8,249.2,284.4,293.0,312.8,322.9],
    [580,140.3,149.2,194.8,199.8,249.6,256.4,289.2,300.1,321.0,330.6],
    [600,136.5,145.9,194.8,201.0,253.2,260.9,293.2,304.2,326.1,335.3],
    [620,133.1,142.9,195.6,202.1,257.2,263.2,296.7,307.9,330.5,339.1],
    [638,129.6,141.8,196.2,202.4,259.9,266.8,298.6,310.1,333.6,342.5],
    [658,126.8,140.4,196.8,203.1,262.6,269.2,302.4,314.1,336.2,345.7],
])

# Material position (integer = a crease), two edges of the rolled lip.
# The support in profile changes as well, so the hem is not a flat decal.
_LIP = np.array([
    [0.,654.8,656.5],[.44,654.1,656.75],[.80,652.0,658.2],
    [1.,649.3,658.3],[1.36,647.4,661.4],[1.74,647.9,660.0],
    [2.,637.5,649.4],[2.12,636.7,648.8],[2.29,635.6,646.9],
    [2.44,633.7,640.8],[2.62,631.2,636.6],[2.84,628.1,635.7],
    [3.,627.4,635.6],[3.24,628.5,636.8],[3.72,629.8,637.8],
    [4.,633.5,638.6],[4.2,630.9,638.8],[4.46,630.4,639.3],
    [4.72,626.7,638.1],[4.86,624.2,636.8],[5.,619.3,638.7],
    [5.6,619.1,639.1],[6.,619.7,639.2],[6.34,620.0,643.2],
    [6.54,622.6,644.0],[6.65,625.1,644.5],[6.82,624.1,642.4],
    [7.,623.0,641.9],[7.5,625.9,643.1],[8.,623.8,642.0],
    [8.32,629.7,644.1],[8.68,631.8,646.5],[9.,633.7,650.2],
    [9.5,635.7,650.9],[10.,636.9,650.2],[10.74,647.8,651.9],[11.,648.2,652.4],
])


def _fade(v,a,b):
    t=np.clip((v-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def _panel(v):
    """Front folded cloth vertices. Each span is a pressed plane."""
    v=np.atleast_1d(v)
    left,right,fore,cut,_,ease=_at(v)
    x=np.stack([left]+[np.interp(v,_FRONT[:,0],c) for c in _FRONT.T[1:]]+[right],axis=-1)
    half=.5*(right-left)
    radius=half+ease
    u=(x-(left+half)[:,None])/radius[:,None]
    bend=(1.-np.sqrt(1.-u*u))/(1.-np.sqrt(1.-(half/radius)**2))[:,None]
    # The top follows the same rounded darts as the bodice. The pressed
    # folds below have an actual recess and a forward-facing flat panel.
    top=bend**2.17
    deep=np.array([1.,.69,.79,.124,.218,0.,.055,.363,.253,.65,.586,1.])
    mix=_fade(v,378.,444.)[:,None]
    depth=fore[:,None]+(cut-fore)[:,None]*(top+mix*(deep-top))
    return x,depth


def _face(q,v):
    """Evaluate across a material interval, not across a screen position."""
    v=np.broadcast_to(v,q.shape)
    x,s=_panel(v)
    i=np.minimum(q.astype(int),10)
    j=np.arange(len(q))

    def linear(a):
        return a[j,i]+(q-i)*(a[j,i+1]-a[j,i])
    return np.column_stack([linear(x),v,linear(s)])


def _hidden(v):
    """Continue the fronts around the sides and under the rear overcoat."""
    k=np.arange(1,8)/8.
    theta=np.linspace(0.,np.pi,31)
    v=np.broadcast_to(v,(len(theta)+2*len(k),))
    left,right,_,cut,back,ease=_at(v)
    cx=(left+right)/2.
    w=(right-left)/2.+ease
    shoulder=np.interp(v,[368,475,620,677],[935,938,942,944])
    d=np.r_[k,np.ones_like(theta),k[::-1]]
    sign=np.r_[np.ones_like(k),np.cos(theta),-np.ones_like(k)]
    x=cx+sign*(w-ease*(1-d)**2)
    z=cut+(shoulder-cut)*(.22*d+.78*d*d)
    z+=np.r_[np.zeros_like(k),np.sin(theta),np.zeros_like(k)]*(back-shoulder)
    return np.column_stack([x,v,z])


def _limits():
    front=sample(_LIP,2,along=_LIP[:,0])
    q,edge,end=front.T
    # Only the low edge and the leg exits constrain the hidden back. Use a
    # draped, slightly uneven return behind the knees, not a capped volume.
    t=np.linspace(0.,1.,len(_hidden(600))+2)[1:-1]
    rear=np.array([0.,.15,.245,.29,.39,.50,.58,.73,.78,.85,1.])
    low=np.array([652.4,654,658,663.3,674.1,676.1,675.5,665.4,660.4,656.5,656.5])
    lower=np.interp(t,rear,low)+.53*np.sin(t*np.pi*25)
    return q,np.r_[edge,lower-8.6],np.r_[end,lower]

# Small angular turn-backs read below the high lip. In each interval, the
# second coordinate is travel along the *return*, not a height on the outer
# panel. Two additional shared rows make a narrow sewn edge on that fold.
_TUCKS = (
    ((.44,.80),(.80,.54),(1.,.59),(1.36,.38),(1.74,.44),(2.,.70)),
    ((2.,.22),(2.12,.37),(2.29,.25),(2.44,.66),(2.62,.37)),
    ((3.,.32),(3.72,.65),(4.,.60),(4.20,.35)),
    ((4.86,.14),(5.6,.23),(6.,.25),(6.17,.61),(6.54,.70),(6.65,.83)),
    ((7.,.18),(7.5,.34),(8.,.21),(8.32,.39),(8.68,.36),
     (9.,.70),(9.5,.56),(10.,.60)),
)


def _turn(q,start,finish,inward):
    length=len(start)
    mid=np.full(length,.5)
    ink=np.zeros(length,bool)
    for path in _TUCKS:
        u,t=np.asarray(path).T
        sel=(q>=u[0])&(q<=u[-1])
        ids=np.flatnonzero(sel)
        mid[ids]=np.interp(q[ids],u,t)
        ink[ids[:-1]]=True
    d=finish-start
    w=np.minimum(.11,.38/d[:,1])
    amount=_fade(d[:,1],1.,7.)*(ink|np.roll(ink,1))
    near=start+d*(mid-w)[:,None]+(.39*amount)[:,None]*inward
    far=start+d*(mid+w)[:,None]+(.95*amount)[:,None]*inward
    return near,far,ink


def _shell():
    q,edge,low=_limits()
    nf=len(q)

    def row(v):
        v=np.broadcast_to(v,edge.shape)
        return np.vstack([_face(q,v[:nf]),_hidden(v[nf:])])

    # The first loop is buried in the bodice. Keep the whole front open
    # between front lip and rear drop: the two legs really pass through it.
    levels=[368,373,376,378,382,390,401,410,430,451,475,500,520,
            535,550,565,580,600]
    rings=[row(v) for v in levels]
    rings.extend([row(600.+t*(edge-600.)) for t in (.36,.7)])
    rings.extend([row(edge-.82),row(edge)])
    face_end=len(rings)-1

    # Short turn under, then a second lip. The side of the lining drops
    # lower than the leg apertures. Its forward reach is not at the same
    # material column as the front centre of the dress.
    add=np.interp(q,[0,.65,1.18,1.36,1.55,1.74,1.87,2.,2.34,2.72,2.82,
                     6.65,7.12,7.54,8.,8.7,9.,9.25,10.,11.],
                  [.5,1.,2.5,2.5,3.1,4.4,10,16,16,12,.55,
                   .55,5,8.5,12,19,18.25,17.1,10,2])
    end=low.copy()
    end[:nf]+=add
    inside=row(end)
    inside[:nf,2]=np.interp(q,[0,1,2,2.5,3,4,5,6,6.52,7,7.6,8,8.65,9,10,11],
                            [872,856,844,830,816,811,805,803.5,800.63,810.3,818,831,
                             849,863.3,867,872])
    inward=np.array([238.,0.,937.])-rings[-1]
    inward[:,1]=0.
    inward/=np.linalg.norm(inward,axis=1,keepdims=True)
    upper=rings[-1]
    turn=upper+.82*inward+[0.,.36,0.]
    inner=inside+.95*inward
    factor=((low-edge)/(end-edge)).clip(.28,.94)
    fold=turn+(inner-turn)*factor[:,None]
    near,far,ink=_turn(q,turn,fold,inward)
    rings.extend([turn,near,far,fold,inner,inner+.48*inward+[0.,.17,0.],
                  inner+1.03*inward+[0.,-.07,0.]])

    # Narrow ink and the two cel steps are woven into the shared grid.
    # A crease can begin part-way down a panel. It does not float above it.
    a=np.asarray(rings)
    m=(q[:-1]+q[1:])*.5
    color=np.full((len(a)-1,len(edge)),'dress',dtype=object)
    tone=['dress','#312D49','dress','#2D2844','dress','#332E4B',
          'dress','#302B49','dress','#322D4B','dress']
    color[:face_end-1,:nf-1]=np.asarray(tone)[m.astype(int)]
    # Only the exposed lip is stitched; the hanging back stays plain.
    color[face_end-1,:nf-1]='carbon'
    color[face_end,:nf-1]='shale'
    color[face_end+1:face_end+3,:nf-1]='#35304E'
    color[face_end+2,ink]='carbon'
    color[face_end+4,:nf-1]='#322D4A'
    color[face_end+5:]='night'

    # Open the paired creases progressively from their sewn starts.
    active=np.array([0.,505.,431.,379.,530.,392.,376.,460.,377.,375.,383.])
    stop=np.array([0.,658.,638.,632.,636.,621.,605.,625.,626.,633.,638.])
    crease=np.zeros(len(edge),dtype=bool)
    crease[:nf]=np.isin(q,np.arange(1,11))
    ids=np.flatnonzero(crease|np.roll(crease,-1))
    owner=np.where(crease[ids],ids,ids+1)
    seam=np.rint(q[owner]).astype(int)
    v=a[:,owner,1]
    strength=_fade(v,active[seam]-3.,active[seam]+10.)*_fade(v,stop[seam]+3.,stop[seam]-8.)
    delta=a[:,ids+1]-a[:,ids]
    width=(.11+.42*strength)/np.hypot(delta[:,:,0],.48*delta[:,:,2])
    frac=np.where(crease[ids],np.minimum(.4,width),1.-np.minimum(.4,width))
    a=np.insert(a,ids+1,a[:,ids]+delta*frac[...,None],axis=1)
    color=np.insert(color,ids+1,color[:,ids],axis=1)
    stripes=ids+np.arange(len(ids))+(~crease[ids])
    tint=np.where(strength>.51,'carbon',np.where(strength>.1,'shale','dress'))
    color[:face_end-1,stripes]=tint[:face_end-1]
    p,f=skin(a,ends=False)
    return Piece('Dress.Pressed',p,f,color.ravel().tolist(),pen=.58,
                 pressure=_fade(p[:,1],376.,390.))

# Ruching pinched up from the waist, in the same order as the sewn gores.
# Each fan is a raised facet with its own broken ink edge, not a print or a
# row of regular spikes. The small outermost rim is buried in the clothing.
_GATHERS = (
    ((205.8,378.), ((202.,376.),(208.6,368.7),(212.,375.9),
                    (206.8,382.1),(203.,395.5),(202.3,387.)), '110110'),
    ((221.8,366.8), ((215.2,371.7),(220.1,358.6),(226.2,361.4),
                     (227.3,368.3),(222.,371.)), '11100'),
    ((231.2,372.), ((228.,370.),(230.7,368.1),(234.8,370.7),
                    (232.7,375.6),(228.1,374.8)), '11100'),
    ((224.6,381.), ((213.,393.5),(219.4,379.6),(226.5,375.6),
                    (232.4,376.6),(233.6,380.2),(232.2,390.4)), '111110'),
    ((244.9,370.8), ((238.1,374.5),(246.1,361.2),
                      (248.4,371.4),(242.7,374.4)), '1111'),
    ((245.6,376.6), ((238.8,379.8),(244.5,375.),(248.7,373.4),
                      (249.5,379.8),(244.5,379.)), '11100'),
    ((261.9,365.6), ((253.5,370.2),(260.,362.5),(266.2,356.1),
                      (265.6,364.2),(262.3,370.2),(255.,372.1)), '111110'),
    ((270.4,371.), ((265.7,372.5),(272.9,364.6),(274.0,375.7)), '111'),
    ((259.9,376.8), ((251.2,375.),(253.2,372.9),(262.2,375.6),
                      (263.7,379.1),(260.5,378.4)), '11100'),
    ((267.,382.5), ((264.4,375.9),(267.8,379.4),(269.5,390.7),
                     (266.9,385.1)), '1101'),
)


def _ruche():
    from jacket import front_u

    # Resolve the actual front of the join, rather than laying decoration
    # on a constant-depth billboard in front of a round chest.
    def seat(xy, lift):
        x,v=xy.T
        u,s=_panel(v)
        gown=np.array([np.interp(t,k,d) for t,k,d in zip(x,u,s)])
        bodice=front_u(x,v)
        d=np.where(v<=368.,bodice,np.where(v>=382.,gown,np.minimum(gown,bodice)))
        return np.column_stack([x,v,d-lift])

    points,faces,colors=[],[],[]
    for centre,outline,mask in _GATHERS:
        c=np.asarray(centre)
        along=np.asarray(outline)-c
        n=len(along)
        start=len(points)
        peak=seat(c[None],1.86)
        rim=seat(c+along,1.02)
        points.extend(peak)
        for r in (.81,.975):
            points.extend(peak+r*(rim-peak))
        points.extend(seat(c+along,-.45))
        for i,line in enumerate(mask):
            a=start+1+i
            b=start+1+(i+1)%n
            faces.append([start,b,a])
            shade='#322C4B' if i%3==2 else 'dress'
            colors.append(shade)
            for col in ('carbon' if line=='1' else shade,shade):
                faces.append([a,b,b+n,a+n])
                colors.append(col)
                a+=n
                b+=n
    return Piece('Pleat.Gathers',np.asarray(points),faces,colors)


def pieces(plan,data):
    yield _shell()
    yield _ruche()
