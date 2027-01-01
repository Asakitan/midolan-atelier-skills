"""Gentian's two long falls. All sections use the same front/profile ruler.

Rows: height, R centre/radius, L centre/radius, depth/radius, section turn.
Two heights are allowed where the hooks open at different stations. The
unseen portions between the traced contacts are a single spatial design.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin


# The large uninterrupted wave. Depth is shared across the pair so that the
# two locks read as one main band in profile. Neither tail is mirrored art.
_FALL = (
    (77, 239,5, 315,5, 698,5, 75),
    (76, 223,9, 326,10, (710,712),11, 61),
    (88, 205,11, 335,12, (717,722.5),13, 36),
    (113, 187,11, 345,13, (721,726.5),14, 20),
    (146, 174,10, 353,14, (722,727.5),14, 0),
    (175, 175,11, 356,15, (722,726),14, 0),
    (200, 178,12, 357,15, 727,15, 0),
    (226, 169,14, 364,14, 735,16, 0),
    (260, 149,15, 378,13, 749,14, 0),
    (291, 145,15, 387,13, 761,13, 0),
    (319, 147,14, 391,12, 771,13, 0),
    (342, 154,12, 384,14, 775,12, 0),
    (365, 160,13, 378,12, 777,11, 0),
    (389, 164,14, 373,10, 769,12, 0),
    (410, 166,13, 373,10, 761,12, 0),
    (424, 164,12, 378,11, 756,13, 0),
    (442, 156,13, 391,12, 754,11, 0),
    (462, 142,13, 407,12, 757,11, 0),
    (485, 131,12, 420,11, 773,14, 0),
    (510, 129,12, 428,11, 794,13, 0),
    (532, 132,12, 427,10, 804,12, 0),
    (551, 140,12, 420,11, 803,13, 0),
    (568, 145,10, 413,11, 797,12, 0),
    (583, 145,10, 411,10, 794,12, 0),
    (598, 137,11, 417,11, 796,11, 0),
    (612, 122,12, 429,11, 806,11, 0),
    (626, 112,10, 440,10, 818,10, 0),
    (640, 108,8.5, 445,9, 824,8, -2),
    (653, 107,8, 446,8.5, 826,8, -6),
    (666, 109,8.5, 444,9, 824,8.5, -20),
    (676, 115,8.5, 438,8.5, 818,8, -45),
    (682, 123,7.8, 430,8, 810,7.3, -72),
    (684, 132,7, 421,7, 801,6.5, -99),
    (682, 140,5.5, 413,5, 793,4.5, -122),
    (676, 145,3, 408,2.8, 788,2.5, -144),
    (668, 147,0, 405,0, 785,0, -169),
)

# The seam crossing the front is not the edge of the central fall. It goes
# over it, opens into a loop, and tucks back into the broad strand.
_OVER = (
    (145, 174,5, 350,5, 722,5, 0),
    (170, 178,8, 347,7, 719,10, 0),
    (192, 181,10, 345,8, 716,9, 0),
    (217, 184,8, 348,11, 716,7, 0),
    (239, 183,7, 361,11, 717,6, 0),
    (262, 176,9, 378,12, 724,5, 0),
    (282, 164,9, 395,11, 732,5, 0),
    (302, 150,9, 408,10, 742,6, 0),
    (323, 138,8, 416,9, 751,7, 0),
    (342, 130,7.5, 417,7.5, 759,9, 0),
    ((361,355), 127,7, 412,7, 762,9, 0),
    ((376,367), 131,6.5, 403,5.5, 761,8, -25),
    ((386,372), 141,5, 394,4, 760,5, -56),
    ((389,374), 151,3, 387,2, 762,3, -72),
    ((391,378), 164,0, 378,0, 768,0, -81),
)

# The far shoulder of the root opens into the high outer wave. Below the
# crossing the same strand is chiefly visible from the side.
_ARCH = (
    (87, 207,5, 335,5, 718,7, 0),
    (104, 187,8, 345,10, 729,9, 0),
    (126, 175,8, 356,11, 738,11, 0),
    (153, 156,6, 359,12, 744,10, 0),
    (174, 150,4, 361,11, 747,9, 0),
    (190, 154,5, 366,10, 750,11, 0),
    (209, 164,5, 377,10, 759,10, 0),
    (228, 154,6, 394,8, 773,9, 0),
    (249, 139,9, 406,5, 789,6, 0),
    (267, 125,9, 409,4.5, 795,4, 0),
    (283, 117,7, 403,4, 793,5, 0),
    (301, 112,4.5, 405,4, 783,6, 0),
    (321, 114,4, 414,5, 789,9, 0),
    (338, 127,5, 416,5, 799,9, 0),
    (360, 129,5, 407,6, 804,7.5, 0),
    (380, 138,4, 380,6, 804,6.5, 0),
    (400, 162,6, 374,5, 793,8, -22),
    (407, 168,3.5, 374,3, 784,4, -43),
    (412, 170,0, 374,0, 762,0, -68),
)

_LOOP = (
    (75, 226,4, 321,5, 707,5, 65),
    (70, 208,7, 331,8, 719,8, 80),
    (87, 176,5, 349,7, (727,736),7, 49),
    ((98,109), 166,4, 362,5, (731,746),6, 28),
    ((112,132), 152,4, 376,6, (737,760),6, 0),
    ((123,153), 149,3, 385,5, (742,769),5, 0),
    ((132,172), 151,3, 383,4, (746,766),4, -12),
    ((137,181), 156,2, 377,3, (746,760),3, -44),
    ((142,186), 164,0, 366,0, (744,749),0, -65),
)

_INNER = (
    (249, 162,4, 368,4, 740,4, 0),
    (273, 166,5, 371,6, 745,5, 0),
    (293, 170,4, 377,4, 748,4, 0),
    (312, 167,4, 373,6, 740,4, 0),
    (332, 178,5, 362,5, 734,6, 0),
    (352, 187,4, 357,4, 724,4, 0),
    (368, 188,4, 360,4, 722,4, 0),
    (387, 183,4, 366,4, 727,4, 0),
    (398, 175,3, 371,3, 738,4, -40),
    (403, 165,0, 378,0, 762,0, -62),
)

# The two frontal flicks rise to unequal heights. A shorter third curl on
# the back helps the profile read past the skirt instead of floating wide.
_FLICK = (
    (352, 157,4, 381,4, 775,6, 0),
    (377, 160,8, 380,8, 774,7, 0),
    (395, 156,9, 383,8, 770,7, 0),
    ((414,409), 150,10, 389,10, 766,7, 25),
    ((427,421), 141,10, 400,12, 763,7, 50),
    ((434,429), 131,9, 411,13, 761,7, 75),
    ((436,430), 122,8, 419,11, 759,7, 98),
    ((432,426), 114,7, 426,9, 759,6, 125),
    ((425,418), 109,4.8, 430,6, 761,4, 145),
    ((418,409), 106.5,2.5, 431,3, 763,3, 176),
    ((411,399), 108,0, 429,0, 767,0, 191),
)

_EDDY = (
    (411, 169,4, 372,4, 762,5, 0),
    (424, 171,5, 375,5, 772,6, 0),
    (440, 163,5, 390,6, 783,8, 20),
    (459, 145,5, 405,5, 796,7, 43),
    (469, 134,6, 415,6, 807,7, 79),
    (469, 130,4, 419,4, 816,6, 109),
    (462, 132,3, 414,3, 822,4, 149),
    (452, 136,0, 407,0, 824,0, 170),
)

_SKIM = (
    (416, 149,4, 394,4, 766,5, 0),
    (433, 142,9, 406,9, 763,9, 0),
    (443, 135,11, 410,10, 766,10, 0),
    (459, 121,10, 417,10, 777,9, 0),
    (477, 115,10, 430,8, 790,10, 0),
    (499, 106,7, 440,6, 807,11, 0),
    (521, 103,5, 443,5, 819,10, 0),
    (537, 107,4, 440,4, 824,8, 0),
    (551, 116,3, 433,3, 823,7, -16),
    (559, 127,1.5, 426,2, 819,5, -45),
    (573, 145,0, 411,0, 801,0, -53),
)

_SLIP = (
    (549, 139,3, 419,4, 801,4, 0),
    (564, 135,6, 420,5, 802,5, 0),
    (579, 127,9, 424,6, 807,6, 0),
    (594, 110,10, 434,8, 812,6, 0),
    (609, 101,8, 446,6, 821,5, 0),
    (623, 96,4.5, 452,4, 829,4, 0),
    (636, 99,3, 453,3, 831,3, -10),
    (649, 107,0, 445,0, 826,0, -30),
)

# The low inner turn is visible just once. This is a partial pull-out of the
# near fall, not an extra point on either of the skirt hems.
_TURN = (
    (444, 396,4, 753,4, 0),
    (464, 403,7, 759,7, 0),
    (479, 410,8, 766,8, 0),
    (497, 415,8, 777,8, 0),
    (512, 415,8, 788,7, -9),
    (525, 411,8, 795,6, -28),
    (534, 404,6, 801,5, -53),
    (539, 395,0, 805,0, -76),
)


# The sweep angle is measured outwards around each side of the head.
# Its complement carries depth through an upturned tip.
_SWEEPS = (
    ('Fall',_FALL,42.,16,3,.94),
    ('Over',_OVER,-29.,12,3,.84),
    ('Arch',_ARCH,60.,12,3,.80),
    ('Loop',_LOOP,43.,12,3,.63),
    ('Inner',_INNER,-52.,12,3,.75),
    ('Flick',_FLICK,6.,12,3,.88),
    ('Eddy',_EDDY,78.,12,3,.78),
    ('Skim',_SKIM,43.,12,3,.77),
    ('Slip',_SLIP,24.,12,3,.74),
)


def _chart(rows, side):
    data=[]
    for height,xr,r,xl,l,depth,thick,turn in rows:
        if isinstance(height,tuple):
            height=height[side]
        if isinstance(depth,tuple):
            depth=depth[side]
        x,wide=(xl,l) if side else (xr,r)
        data.append([x,height,depth,wide,thick,turn])
    return np.asarray(data)


def _ribbon(controls, side, angle, sides, steps):
    # A fixed horizontal section through the long drop preserves both
    # supports. Near the curl rotate just its radial axis into the bend;
    # the binormal stays transverse and the fold has a real underside.
    ds=np.linalg.norm(np.diff(controls[:,:3],axis=0),axis=1)
    samples=sample(controls,steps,along=np.r_[0.,np.cumsum(np.sqrt(ds))])
    c=samples[:,:3]
    c[1:-1]=.24*c[:-2]+.52*c[1:-1]+.24*c[2:]
    w,d,b=samples[:,3:].T
    a=np.deg2rad(angle)
    b=np.deg2rad(b)
    sign=1. if side else -1.
    ca,sa=np.cos(a),np.sin(a)
    axis=np.stack((sign*w*ca*np.cos(b),-.5*(w+d)*np.sin(b),d*sa*np.cos(b)),axis=-1)
    edge=np.stack((sign*w*sa,np.zeros_like(b),-d*ca),axis=-1)
    phase=.34*np.sin((c[:,1]-105.)*.025+2.*a)
    phi=(2.*np.pi*np.arange(sides)/sides+a)[None,:]+phase[:,None]
    rings=c[:,None]+axis[:,None]*np.cos(phi)[:,:,None]+edge[:,None]*np.sin(phi)[:,:,None]
    return c,rings


def _tints(name,count,sides):
    # A single cel terminator along each strand; a cool reflected light
    # on the lip, rather than a row of unrelated specular stripes.
    main=name in ('Over','Fall')
    thin=name in ('Loop','Inner','Slip')
    cols=[]
    for j in range(sides):
        t=(j+.5)*2.*np.pi/sides
        light=np.sin(t-.03)
        if light>.61:
            color='frost'
        elif 2.9<t<3.9 or (light<-.61 and thin):
            color='shade'
        elif t>4.9:
            color='#E0ECFA'
        else:
            color='cloud'
        if main and .62<t<1.13:
            color='snow'
        cols.append(color)
    return cols*(count-1)+['shade']*sides+cols


def _piece(name,rows,angle,sides,steps,pen,side):
    controls=_chart(rows,side) if name!='Turn' else np.asarray(rows)[:,[1,0,3,2,4,5]]
    c,rings=_ribbon(controls,side,angle,sides,steps)
    p,f=skin(rings[:-1])
    # Replace the end disk with one shared point; no zero-width ring.
    p[-1]=c[-1]
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
    root=np.clip(length/18.,0.,1.)
    hook=name in ('Fall','Flick','Eddy')
    tip=np.clip((length[-1]-length)/(9. if hook else 17.),0.,1.)
    load=(.25+.75*root)*(.18+.82*tip)
    if name=='Flick':
        load*=.32+.68*np.sin(np.linspace(0.,np.pi,len(load)))**4
    if name=='Turn':
        load*=.95-.68*(1.-tip)
    pressure=np.r_[np.repeat(load[:-1],sides),load[0],load[-1]]
    colors=_tints(name,len(rings)-1,sides)
    part='Tail.'+('L.' if side else 'R.')+name
    return Piece(part,p,f,colors,pen,'hair_ink',pressure,joint='Head')


def pieces(plan, data):
    """Emit the two rooted falls plus the crossings, hooks and return arcs."""
    for side in (0,1):
        for spec in _SWEEPS:
            yield _piece(*spec,side)
    yield _piece('Turn',_TURN,-24.,12,3,.60,1)
