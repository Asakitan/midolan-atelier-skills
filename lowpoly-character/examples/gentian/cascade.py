"""Gentian's five overlapping flounces. Coordinates are in the shared paper chart.

The angular parameter follows *material* around a sewn ring. It is not the
projected angle of the finished hem: a turned scallop doubles back on itself
in either view. No underside disk or floating strips of white trim.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin


# Height, drifting centre (front and left-profile). The shift through the
# hips is common to every layer, not a per-view camera alignment.
_AXIS = ((328,277.65,648.5), (340,277.65,649), (350,277.60,650),
         (374,277.50,653.5), (390,277.45,655.5), (435,277.55,655.7),
         (475,277.70,655.8), (530,277.50,661.2), (605,275.95,662.0),
         (650,275.85,662.8), (700,276.05,664.6))

# Tucked upper shells and the free rail of each flounce. Entries are
# (v, transverse radius, depth radius); overlapping sections are nested,
# not the union of the two edges that happen to be visible at a height.
_BELLS = (
    ((328,27,25),(334,29.75,26),(336,31,27.1),(340,35.9,31.5),(350,41.9,37),
     (370,51.9,47),(380,56.1,52),(390,60.4,57),(402,65,63),
     (420,71,72),(431,72.5,77),(462,80,91)),
    ((328,24.15,21.8),(355,36,33),(384,47,44),(409,56,52),(427,65,63),
     (440,72,70),(460,80.4,78),(475,86.4,83),(500,97.7,92),
     (520,106.3,102),(534,110.6,108),(548,111,110)),
    ((328,22.5,20.5),(380,39,36),(427,51,50),(451,60,58),
     (475,68,65),(500,77,79),(530,90,101),(550,99,111),
     (580,115,117),(605,127.6,122)),
    ((328,20,18),(385,32,30),(455,49,48),(490,55,55),
     (525,65,68),(551,78,83),(580,95,102),(600,104,113),
     (614,118.4,120),(635,126,126),(653,133,129),(676,133,132)),
    ((328,17.5,15.5),(405,28,26),(477,41,40),(534,58,57),
     (580,77,75),(615,92,90),(638,103,101),(660,117,113),
     (670,122,119),(680,126,121),(700,128,125)),
)

# Half-hem rails: material degree, unsigned x-offset, front v, profile u.
# The two rolls behind the wrist and the central draped arches are distinct
# controls. These controls follow the ordered paths of the two paper views.
_RAILS = (
    ((0,0,383,600.2),(9,10.2,383,601.5),(13,12.6,395,595),
     (16,15.7,399.8,593),(22,25,403,594.2),(29,37,406,598),
     (35,42.9,411.7,601.5),(38,43,414.7,603.5),(41,39,418.2,605),
     (44,36.5,421.5,603.2),(47,37,424.5,605),(53,43,428.5,609),
     (62,56,431.8,618),(75,67.5,430.8,637),(90,72.5,431,653),
     (105,70,436.5,671),(119,67,444,690),(131,62,448.5,704),
     (148,48,450.5,719),(161,29,454,734),(174,10,460,745),(180,0,462,746)),
    ((0,0,490.3,572),(6,10,489.9,572.5),(13,20,487.6,573),(18,27,487.8,575),
     (24,37,490,579),(28,42.3,494,581.8),(31,38.5,497.8,584.4),
     (34,27,502,589.5),(36,27.5,505.5,592),(39,31,510.2,595.5),
     (44,43,516,601),(49,55,517,604),(52,66,516.8,607),
     (57,78,518,611),(60,82.5,521.5,615),(63,79,525.1,619),
     (66,69,529.3,625),(68,69,532,628),(71,75,536.8,631),
     (75,86.5,539.2,634),(81,96,538.2,638),(87,104,534.5,646),
     (91,110.4,533,657),(99,108,527.6,673),(110,101,524.5,693),
     (120,94,522.4,708),(127,88,522.9,720),(131,84,526.6,726),
     (134,80,530.7,722),(138,74,535,712),(141,69,538.5,713),
     (149,57,545,732),(158,40,542.5,749),(168,22,538,762),
     (180,0,537,769)),
    ((0,0,537.4,553),(10,16.5,539,556),(15,26.8,543.7,561),
     (18,29,545.5,565),(20,22,548.4,569),(23,18,551.6,572.5),
     (25,26,555.6,575),(29,39,559.5,579),(32,36,563,582),
     (37,46,570,586),(41,61,572.2,590),(46,74,573.3,595),
     (49,78.5,575.3,600),(52,73,580.5,605),(54,72,583,608),
     (59,80,588,614),(65,96,589,620),(69,108,590.6,624),
     (72,109.2,593,627),(75,104.5,596,631),(78,108,600,638),
     (83,116,603.5,647),(87,125,603.6,656),(89,127,604.9,660),
     (93,125,602,670),(100,114.5,595.6,681),(106,111,594.8,689),
     (109,109,596,693),(112,105,600,687),(117,100,604.2,702),
     (127,96,599.3,722),(134,91,598,735),(136,86,600,733),
     (139,81,603.5,730),(146,70,607,748),(154,57,600.2,761),
     (161,43,598.8,770),(166,34,602.1,768),(173,21,606.2,777),(180,0,607,784)),
    ((0,0,623.4,537),(8,17,625,537.8),(14,31,629.5,540),
     (17,35.6,632.3,542),(20,31.3,636.5,544),(23,20.2,641.2,551),
     (25,20,644.3,557),(29,26,649.8,561),(33,36,655,565),
     (37,49,656,568),(41,65,653.8,572),(45,75,654,575),
     (49,83.1,657,579),(52,79.6,660.6,583.4),(56,69.1,665.2,588),
     (59,71.4,668.9,595),(63,82,672.1,601),(67,91.5,672.8,605),
     (72,105,669.6,613),(79,121,663.5,628),(85,130.3,658,645),
     (90,132.9,653.4,659),(96,126.8,658,662),(103,121,666.6,673),
     (111,116,667.5,689),(118,114.8,662.3,704),(123,112,660.4,716),
     (127,109,662.5,723),(131,104.5,666.7,719),(134,97,670.2,709),
     (139,90.5,675.5,715),(145,81,676,732),(153,69,672.7,750),
     (161,51,668,769),(169,28,662.6,782),(176,11,657,789),(180,0,655.3,791)),
    ((0,0,687.2,563),(4,9,686.4,560),(11,23,681.8,553),(16,34,683.2,557),
     (20,29,688,570),(23,35,691.5,577),(27,45,691.6,582),
     (34,59,689.4,588),(38,65,690.1,591),(41,56.2,695.1,594.8),
     (44,56,697,598),(49,64,699.8,604),(54,75,698.3,614.5),
     (60,89,693.5,626),(65,94,691.4,631),(70,101,692,637),
     (76,113,688.6,642),(84,123,683,648),(90,127.8,682.6,657),
     (100,117,688,676),(110,106,691.8,687),(116,98,693.7,701),
     (120,93,694.7,705),(124,87,698.1,702),(131,78,700.7,708),
     (140,70,698.9,716),(146,65,700.1,727),(154,52,696.1,745),
     (159,46,692.3,756),(163,35,692,759),(171,20,689.3,773),
     (180,0,687,783)),
)


# The release row puts each set of curls below the root of the one above.
_RELEASE = (350,430,465,545,605)
# Degrees with a pressed edge, and ranges where the lip is piped in silver.
_PRESS = ((),(28,60,131),(18,29,49,72,109,134,161),
          (17,49,90,127),(16,38,65,116,159))
_BRIGHT = (((9,180),), ((18,34),(52,66),(81,91),(120,138),(158,180)),
           (), ((8,23),(41,56),(85,96),(118,134)), ())

# The gathered layer underneath each curl must clear its turned nose. Give
# those alternate gores a short waist in radius, relaxed before the next
# scallop. Numbers are angular stations of the *actual* horizontal section.
_UNDERCUT = (
    (),
    ((0,0),(22,.5),(37,6.5),(46,7.3),(55,6),(68,2.7),(80,0),
     (102,0),(114,2),(128,0),(180,0)),
    ((0,0),(12,3),(19,8.8),(28,12.2),(40,10),(48,7.5),(55,7),(63,18.6),
     (70,16.5),(78,4),(89,0),(110,0),(121,5),(128,16.3),(136,15.3),
     (143,9.5),(158,8.1),(171,1),(180,0)),
    ((0,0),(10,3.5),(22,9.8),(30,11),(42,6),(48,6.5),(55,10.5),
     (63,7.5),(76,0),(180,0)),
    ((0,0),(99,0),(110,3.5),(118,4.8),(126,0),(180,0)),
)
_BANDS = ((),(372,408,435,466),(451,495,545,578),
          (496,542,596,620),(590,640,674,695))


def _ramp(x,a,b):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def _tuck(tier,v,dx,dz,y):
    if not tier:
        # Leave the curved line of the corset clear across the front darts.
        tuck=np.sin(2.*np.arctan2(dx,-dz))**2
        return dx,dz+1.95*tuck*(dz<0.)*_ramp(v,341,336)
    a,b,c,d=_BANDS[tier]
    u=np.degrees(np.arctan2(np.abs(dx),-dz))
    depth=np.interp(u,*np.asarray(_UNDERCUT[tier]).T)
    depth*=(_ramp(v,a,b)*_ramp(v,d,c)*_ramp(y-v,0,23))
    f=1.-depth/np.hypot(dx,dz)
    dx,dz=dx*f,dz*f
    if tier==1:
        dz-=np.interp(v,[398,420,440,466,481,488],[0,1.8,4.7,9,0,0])*_ramp(u,27,0)
    if tier==3:
        dz-=11.4*_ramp(v,506,544)*_ramp(v,603,567)*_ramp(u,20,0)
    if tier==4:
        dz-=11.*_ramp(v,654,667)*_ramp(v,683,667)*_ramp(u,12,0)
    return dx,dz


def _axis(v):
    y,x,d=np.asarray(_AXIS).T
    return np.interp(v,y,x),np.interp(v,y,d)


def _dimensions(tier, v):
    y,x,d=np.asarray(_BELLS[tier]).T
    return np.interp(v,y,x),np.interp(v,y,d)


def _hem(tier):
    knots=np.asarray(_RAILS[tier])
    half=sample(knots,2,along=knots[:,0])
    rail=np.vstack([half,half[-2:0:-1]])
    rail[len(half):,:2]*=-1
    signed,q,v,d=rail.T
    a=abs(signed)
    # The tie sits to one side of the belt centre; the sky-blue panels
    # also dip a few units more on the figure's right.
    q+=(3.35,4.1,4.4,.2,.25)[tier]*np.interp(a,[0,24,58,85],[1,1,.55,0])
    v+=np.sign(signed)*(0.,1.5,-3.2,-.6,.45)[tier]*np.interp(a,[0,13,46,72,90],[0,.65,1,.8,0])
    cx,_=_axis(v)
    rail=np.stack((cx+q,v,d),axis=-1)
    # Ease the last blue lining continuously across both symmetry seams.
    # The stiffer black valance keeps the pressed corners of its front arch.
    if tier>=3:
        fair=.24 if tier==4 else .20*_ramp(a,60,115)[:,None]
        for _ in range(3 if tier==4 else 2):
            rail+=fair*(np.roll(rail,1,0)+np.roll(rail,-1,0)-2*rail)
    return signed,rail


def _drape(tier,signed,lip):
    a=np.radians(signed)
    first=_RELEASE[tier]
    y=lip[:,1]
    cx,cz=_axis(y)
    xr,zr=_dimensions(tier,y)
    x1,z1=(lip[:,0]-cx)/xr,(lip[:,2]-cz)/zr
    x0,z0=np.sin(a),-np.cos(a)

    def row(v,s):
        x,z=_axis(v)
        w,d=_dimensions(tier,v)
        dx,dz=_tuck(tier,v,w*(x0+s*(x1-x0)),d*(z0+s*(z1-z0)),y)
        return np.stack((x+dx,np.broadcast_to(v,y.shape),z+dz),axis=-1)

    rings=[row(v,0.) for v,_,_ in _BELLS[tier] if v<first]
    for s in (0.,.24,.46,.64,.78,.89,.96):
        rings.append(row(first+s*(y-first),s*s*(3.-2.*s)))
    if tier:
        # Ease abrupt changes in draw-in from one support ring to the next.
        # Preserve the shoulder of a fold and its terminal tangent.
        grid=np.asarray(rings)
        v=grid[:,:,1]
        gate=_ramp(v,first-14,first+10)*_ramp(y-v,1,12)
        for _ in range(2):
            t=(v[1:-1]-v[:-2])/(v[2:]-v[:-2])
            mean=grid[:-2]+t[...,None]*(grid[2:]-grid[:-2])
            grid[1:-1]+=.51*gate[1:-1,:,None]*(mean-grid[1:-1])
        rings=list(grid)
    return rings


def _unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


_TURNS = (((90,15,1.25,4),(180,32,7.25,7.7)),
          ((91,16,6.1,9),(180,16,2,4.4)),
          ((91,16,6.05,9.8),(180,16,1.7,3.4)),
          (), ())


def _finish(tier,a,lip,rings,base):
    """Weave creases and piping as faces of the garment, not offset decals."""
    dark=base=='sable'
    mid=abs((a+np.roll(a,-1))*.5)
    mid[np.abs(a-np.roll(a,-1))>180]=179.
    bright=np.zeros(len(a),bool)
    for lo,hi in _BRIGHT[tier]:
        bright|=(mid>=lo)&(mid<=hi)
    # A narrow outside border turns into the darker underside. The return
    # follows the cloth normal, even where a pleat runs back towards its root.
    down=_unit(lip-rings[-1])
    across=np.roll(lip,-1,axis=0)-np.roll(lip,1,axis=0)
    normal=_unit(np.cross(down,across))
    # The piping width is intrinsic to the surface: divide by the angular
    # chord's projected sine to keep a near-vertical turn from thinning out.
    sine=np.linalg.norm(np.cross(down,_unit(across)),axis=1)
    width=np.minimum((.78 if dark else .68)/np.maximum(.44,sine),
                     .79*np.linalg.norm(lip-rings[-1],axis=1))
    rings.extend((lip-down*width[:,None],lip,
                  lip-normal*.44+down*.08,lip-normal*.54-down*.19,
                  lip-normal*.56-down*.76))
    # Short, shadowed returns at the broad side folds. They end near the
    # garment beneath them, leaving the centre open to the lower layer.
    roll=np.zeros_like(lip)
    cx,cz=_axis(lip[:,1])
    radial=_unit(np.stack((lip[:,0]-cx,np.zeros_like(cx),lip[:,2]-cz),axis=1))
    for centre,span,depth,drop in _TURNS[tier]:
        w=_ramp(abs(abs(a)-centre),span,0.)[:,None]
        roll+=w*([0,drop,0]-depth*radial)
    rings[-2]+=roll*[.31,.59,.31]
    rings[-1]+=roll
    grid=np.asarray(rings)
    n=len(grid)
    paint=np.full((n-1,len(a)),base,dtype=object)
    paint[-4]=np.where(bright,'lace','dim') if dark else '#304364'
    paint[-3:]=('dim' if dark else '#5188B7')
    if tier==2:
        paint[-2:,roll[:,1]>.5]='dim'
    paint[-3,bright]='lace'
    paint[-2,bright&(roll[:,1]<.72)]='silver'
    # Split *both* sides of a ridge so a line disappears only behind the
    # physical fold. All split columns are shared by the neighbouring faces.
    crease=np.isin(np.abs(a),_PRESS[tier])
    j=np.flatnonzero(crease)
    if len(j):
        inside=np.where(a[j]>0,j,(j-1)%len(a))
        paint[:-4,inside]='dim' if dark else '#80B9E9'
        paint[:-4,(inside+np.sign(a[j]).astype(int))%len(a)]='#141420' if dark else '#88C4F1'
        ids=np.flatnonzero(crease|np.roll(crease,-1))
        delta=(np.roll(grid,-1,axis=1)-grid)[:,ids]
        f=np.minimum(.76,(.69 if dark else .49)/np.linalg.norm(delta,axis=2))
        fraction=np.where(crease[ids],f,1.-f)
        grid=np.insert(grid,ids+1,grid[:,ids]+delta*fraction[...,None],axis=1)
        paint=np.insert(paint,ids+1,paint[:,ids],axis=1)
        stripe=ids+np.arange(len(ids))+(~crease[ids])
        paint[:-4,stripe]='lace' if dark else '#426A89'
    points,faces=skin(grid,ends=False)
    pressure=np.ones(grid.shape[:2])
    pressure[-3:]=np.array([.85,.42,0.])[:,None]
    return Piece('Tier.'+('Apron','Bell','Cascade','Valance','Lining')[tier],
                 points,faces,paint.ravel().tolist(),pen=.44,pressure=pressure.ravel())


def pieces(plan,data):
    """Ordered dress pieces, outer to inner. All five roots tuck into the belt."""
    for tier,chart in enumerate(data['paper']['layers']):
        a,lip=_hem(tier)
        yield _finish(tier,a,lip,_drape(tier,a,lip),chart['color'])
