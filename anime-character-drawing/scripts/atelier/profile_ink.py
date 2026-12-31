"""Support volumes of the portrait: collar, bell, horns, ears and nape."""
import cv2
import numpy as np

import bodice
from proportions import bands, design_z
from sleeve import panels
from familiar import ear_rings, horn_glints, horn_rings
from master import M, frame, spline
from linen import (BELL, BUTTONS, PLEATS, TIE_KNOT, TIE_LINE, TIE_WING,
                   YOKE, cape, lapel, leaf, rim)
from visage import INK
from occlusion import visible_strips

SEAM, WOOL, SHEEN = '#211c23', '#353136', '#5f595e'
IVORY, FOLD, PIPING = '#fffdfb', '#d0c1d7', '#90819e'


def envelope(rings, smooth=2, *, panels=False):
    """Union the projected strips before stroking their outline.

    Unlike sorting both sides by X, this keeps the returning tip of a swept
    horn. The scan grid is local; all output is still in drawing units.
    """
    rings = np.asarray(rings)[...,:2]
    offset = rings.min(axis=(0,1))-2.
    pts = np.rint((rings-offset)*5.).astype(np.int32)
    raster = np.zeros((pts.max(axis=(0,1))+12)[::-1],np.uint8)
    for a,b in zip(pts,pts[1:]):
        if panels:
            # A single convex strip bridges the notch of an open hair shell.
            for i in range(len(a)-1):
                cv2.fillConvexPoly(raster,cv2.convexHull(np.vstack([a[i:i+2],b[i:i+2]])),1)
        else:
            cv2.fillConvexPoly(raster,cv2.convexHull(np.vstack([a,b])),1)
    curves,_ = cv2.findContours(raster,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.approxPolyDP(max(curves,key=cv2.contourArea),1.9,True)[:,0]/5.+offset
    for _ in range(smooth):
        following = np.roll(outline,-1,axis=0)
        outline = np.stack([.78*outline+.22*following,.22*outline+.78*following],1).reshape(-1,2)
    return np.vstack([outline,outline[:1]])


def horn_planes(volume):
    """Wide facets and a broken brush return on the actual keratin sweep."""
    count,n,_ = volume.shape
    # v is the length along the horn; the few sharp teeth sit on one flank
    # of the turning ridge. Interpolate on the same twenty faces as the mesh.
    v = np.array([.08,.12,.16,.185,.198,.209,.235,.248,.265,.282,.304,
                  .33,.344,.36,.384,.43,.52,.57,.64,.76,.91])
    edge = np.array([0.,0.,.10,.25,.18,.32,.24,.40,.36,.48,.23,
                     .33,.16,.26,.35,.12,0.,.11,.22,.04,0.])
    i = (v*count).astype(int)
    along = (v*count-i)[:,None,None]
    rings = volume[i]*(1.-along)+volume[i+1]*along
    ridge = .26*np.sin(7*v-.7)
    weight = np.interp(v,(.08,.22,.45,.91),(0.,1.,1.,0.))
    def meridian(angle):
        u = (ridge+angle)*n/(2.*np.pi)
        k = np.floor(u).astype(int)
        phase = (u-k)[:,None]
        at = np.arange(len(v))
        return rings[at,k%n]*(1.-phase)+rings[at,(k+1)%n]*phase
    for lo,hi,color in ((-.42-.76*weight,-.42+.71*weight,'#625d61'),
                        (1.16-.22*weight,1.16+.21*weight,'#494247'),
                        (-.7*edge,0.,'#b9aeb4')):
        yield meridian(lo),meridian(.5*(lo+hi)),meridian(hi),color


def profile(p, band):
    mat = frame(band)
    def project(q):
        return (M.local(q) @ mat.T)[...,:2]

    # Neck, opening of the dress and under-chin cast shadow.
    angles = np.linspace(0.,2*np.pi,40)
    def oval(z,w,f,b,scallop=0):
        x = w*np.sin(angles)
        y = .5*(b+f)-.5*(b-f)*np.cos(angles)
        return project(np.stack([x,y,np.full_like(y,z)+scallop*np.cos(angles*12)],axis=-1))

    neck = envelope([oval(666,17,-21,24),oval(645,15,-18,19),
                     oval(627,15.5,-18,19),oval(611,19,-22,21)])
    p.fill(7,-124,neck,'#fffefd',until=9)
    p.fill(10,-124,neck,p.wash(project([0,-18,644]),project([0,-16,618]),
                              [(0.,'#77717b'),(.63,'#a19aaa'),(1.,'#e0dae2')]),until=16)
    p.fill(17,-124,neck,'#ffffff',until=32)
    p.ink(17,-123,neck,INK,1.34,(.91,.93,.57,.76,1.),until=32)
    p.fill(33,-124,neck,p.wash(project([0,-17,652]),project([0,-18,613]),
        [(0.,'#a5647a'),(.44,'#bf8096'),(.45,'#e3aeb8'),(1.,'#f6d2cb')]))
    p.ink(33,-123,neck,'#784454',1.56,(.8,.88,.47,.8,.87))
    # Draw the actual 3-D shirt rings. White seams and cuff panels share
    # the neutral chart with Blender, before its standing scale change.
    base = envelope([project(bodice.section(z)) for z in bodice.levels()])
    p.fill(17,-136,base,'#fffefd',until=32)
    p.ink(17,-135,base,INK,1.8,(1.,),until=32)
    p.fill(33,-136,base,WOOL)
    p.ink(33,-135,base,SEAM,1.89,(1.,))
    fabric = p.clip(base)
    sleeve_rows = panels()[0][0]
    for s in (-1,1):
        arm = sleeve_rows * [s,1.,1.]
        layer = -127 if s*band.yaw<0 else -144
        cloth = envelope(project(arm))
        p.fill(17,layer,cloth,'#fffefd',until=32)
        p.ink(17,layer+.1,cloth,INK,1.8,(1.,),until=32)
        p.fill(33,layer,cloth,WOOL)
        p.ink(33,layer+.1,cloth,SEAM,1.93,(.82,.96,.8,.74))
        fold_edge = project(arm[:,4])
        fold_core = project(arm[:,0])
        p.fill(33,layer+.2,np.vstack([fold_core,fold_edge[::-1]]),SHEEN,clip=p.clip(cloth))
        p.ink(33,layer+.3,project(arm[:,3]),'#b9aeb4',1.55,(.0,.69,.15,.04),clip=p.clip(cloth))

        # Use the seam or the first visible tangent, whichever comes first.
        # Drawing above the horizon is not a second horizontal squeeze.
        up=np.linspace(642.,571.,100)
        z=design_z(up)
        half=bodice.chart(up)[2]
        across=s*half[:,None]*np.linspace(0.,1.,41)
        n=bodice.outward(across,up[:,None])
        view=np.array([mat[2,0],-mat[2,2],-mat[2,1]])
        last=np.maximum(0,(n@view>0).sum(axis=1)-1)
        def edge(fraction):
            x=s*half*np.minimum(fraction,last/40.)/bands(z)[0]
            return project(bodice.attached(x,z))
        q=np.vstack([edge(1.),edge(0.)[::-1]])
        p.fill(33,-134,q,IVORY,clip=fabric)
        p.fill(33,-133.8,np.vstack([edge(1.),edge(.74)[::-1]]),FOLD,clip=fabric)
        p.ink(17,-133,edge(1.),INK,1.43,(1.,),until=32,clip=fabric)
        p.ink(33,-133,edge(1.),SEAM,1.65,(.41,1.,.76,.42),clip=fabric)
        # The lifted lower lip is the only seam between leaves.
        for j in range(len(PLEATS)-1):
            def contour(knots):
                u,t=np.clip(spline(knots,40),0.,1.).T
                return project(leaf(j,u,t,s))
            panel=contour([(0.,0.),(.94,0.),(1.,.5),(.97,1.),(0.,1.)])
            pinch=contour([(0.,0.),(.73,.27),(.38,.36),(.03,.24),(.32,.93),(.0,1.)])
            p.fill(33,-131,panel,IVORY,clip=fabric)
            p.fill(33,-130.8,pinch,FOLD,clip=[fabric,p.clip(panel)])
            p.ink(17,-130,panel[10:],INK,1.21,(.15,.92,.56,.88,.2),until=32,clip=fabric)
            p.ink(33,-130,panel[10:],SEAM,1.68,(.21,.87,.61,.96,.15),clip=fabric)
            p.ink(33,-130,pinch[7:24],SEAM,1.29,(.0,.8,.31),clip=fabric)
        ribbon=project(bodice.attached(s*6.4,bodice.BAND_LEVELS,bodice.BAND))
        p.ink(17,-129,ribbon,INK,1.12,(1.,),until=32,clip=fabric)
        p.ink(33,-129,ribbon,SEAM,1.43,(1.,),clip=fabric)
    for z in BUTTONS:
        # Project a disk on the local tangent, not a screen-space ellipse.
        button=project(bodice.button(z,2.65,3.61,np.linspace(0.,2*np.pi,73)))
        if button[:,1].min()>490:
            continue
        p.ink(17,-129,button,INK,1.34,(1.,),until=32,clip=fabric)
        p.fill(33,-129,button,WOOL,clip=fabric)
        p.ink(33,-128,button,SEAM,1.52,(1.,),clip=fabric)
        p.ink(33,-128,button[56:67],'#baaeb8',2.4,(.1,.89,.0),clip=fabric)
    origin = -np.radians(band.yaw)
    orbit = np.linspace(origin-1.53,origin+1.53,201)
    def collar_ring(t):
        return project([cape(t,a) for a in orbit])
    hem = collar_ring(1.)
    meridian = [t for t,*_ in YOKE]
    # A convex union here would reveal the back of the cape through the chest.
    cape_shape = np.vstack([collar_ring(0.),project([cape(t,orbit[-1]) for t in meridian]),
                          hem[::-1],project([cape(t,orbit[0]) for t in meridian[::-1]])])
    p.fill(17,-122,cape_shape,'#fffdfc',until=32)
    p.ink(17,-121,hem,INK,1.37,(.3,.97,.87,.23),until=32)
    cape_cut = p.clip(cape_shape)
    p.fill(33,-122,cape_shape,WOOL)
    # A contact shadow echoes the lower contour on the shirt. The pale hem
    # is an inset strip of cloth, not a halo around a dark silhouette.
    p.ink(33,-125,hem,FOLD,18.,(.07,.96,.8,.19),clip=fabric)
    inset = collar_ring(.965)
    p.fill(33,-121.8,np.vstack([hem,inset[::-1]]),'#b3a6ad',clip=cape_cut)
    for centre in (np.arange(-5,5)+.5)*np.pi/5:
        if abs(centre-origin)>1.67:
            continue
        flank = np.linspace(centre-.16,centre+.11,17)
        light = [cape(.45,centre-.09),cape(.62,centre-.05)]
        light += [cape(.965,a) for a in flank]
        light += [cape(.76,centre+.11),cape(.68,centre+.24)]
        p.fill(33,-121.5,project(light),SHEEN,clip=cape_cut)
    p.ink(33,-121.2,inset,SEAM,1.14,(.08,.83,.91,.23))
    p.ink(33,-121,hem,SEAM,1.9,(.33,1.,.88,.21))
    for s in (-1,1):
        units = np.linspace(0.,1.,25)
        corners = [(0.,v) for v in units]+[(u,1.) for u in units[1:]]
        corners += [(1.,1.-v) for v in units[1:]]+[(1.-u,0.) for u in units[1:]]
        flap = project(np.array([lapel(u,v) for u,v in corners])*[s,1,1])
        q = np.vstack([flap,flap[:1]])
        p.fill(17,-116,q,'#fffdfd',until=32)
        p.ink(17,-115,q,INK,1.5,(1.,),until=32)
        p.fill(33,-116,q,IVORY)
        shade = project(np.array([lapel(u,v) for u,v in
                        [(0.,.09),(.65,.42),(.43,.38),(1.,.70),(1.,.0),(0.,.0)]])*[s,1,1])
        p.fill(33,-115.5,shade,FOLD,clip=p.clip(q))
        p.ink(33,-115,q,SEAM,1.74,(.58,.97,.85,.9,.57))
        p.ink(33,-114,flap[1:22],PIPING,1.38,(.1,.86,.08))
    opening = np.linspace(0.,np.pi*2,64,endpoint=False)
    bell = envelope([project([rim(level,a) for a in opening]) for level in BELL[:6]])
    lip = project([rim(BELL[5],a) for a in opening])
    inside = project([rim(BELL[6],a) for a in opening])
    bell_cut = p.clip(bell)
    p.fill(17,-112,bell,'#fffeff',until=32)
    p.ink(17,-111,bell,INK,1.43,(1.,),until=32)
    p.fill(33,-112,bell,FOLD)
    front = [rim(row,a) for row,a in zip(BELL[:6],(-.34,-.49,-.53,-.72,-.84,-.80))]
    front += [rim(row,a) for row,a in zip(BELL[5::-1],(.61,.64,.28,.49,.43,.36))]
    p.fill(33,-111.8,project(front),IVORY,clip=bell_cut)
    for a in (-1.12,.86):
        pleat = project([rim(row,a) for row in BELL[1:5]])
        p.ink(33,-111.5,pleat,PIPING,3.6,(.06,.38,.95,.0),clip=bell_cut)
    p.ink(33,-111,bell,SEAM,1.67,(.67,.9,1.,.73,.54))
    p.fill(33,-110.2,lip,IVORY)
    p.fill(33,-110,inside,'#716477')
    p.ink(33,-109.5,np.vstack([lip,lip[:1]]),SEAM,1.78,(1.,.9,.73,.62,1.))
    p.ink(33,-109,np.vstack([inside,inside[:1]]),SEAM,1.39,(.7,.64,.9,.86,.7))
    p.ink(17,-109,inside,INK,1.08,(1.,),until=32)
    # Map the cross to the raised front of the bell. Its arms foreshorten
    # with the cloth rather than retaining a screen-space stroke width.
    rows = np.asarray(BELL[4::-1])
    def thread(x,z):
        w,f,b = (np.interp(z,rows[:,3]+rows[:,4],c) for c in rows[:,:3].T)
        return (x,f+.5*(b-f)*(1.-np.sqrt(1.-(x/w)**2)),z)
    right = [(1.1,613.55),(1.1,610.58),(3.62,610.58),
             (3.62,608.42),(1.1,608.42),(1.1,601.65)]
    cross = project([thread(x,z) for x,z in right]+[thread(-x,z) for x,z in right[::-1]])
    cross = np.vstack([cross,cross[0]])
    p.ink(17,-108,cross,INK,1.16,(1.,),until=32)
    p.fill(33,-108,cross,IVORY,clip=bell_cut)
    p.ink(33,-107,cross,SEAM,1.51,(1.,),clip=bell_cut)

    # The bow pinches in the middle. Fold and clasp are registered to the
    # neutral cloth so they stay attached when the visible shoulder changes.
    for s in (-1,1):
        wing = project(np.asarray(TIE_WING)*[s,1,1])
        loop = np.vstack([wing,wing[:1]])
        seam = project(np.asarray(TIE_LINE)*[s,1,1])
        p.fill(17,-106,loop,IVORY,until=32)
        p.ink(17,-105,loop,INK,1.43,(1.,),until=32)
        p.fill(33,-106,loop,WOOL)
        p.fill(33,-105.9,np.vstack([wing[:3],seam[::-1]]),SHEEN)
        p.ink(33,-105.8,seam,FOLD,4.1,(.24,.94,.81,.18))
        p.ink(33,-105,loop,SEAM,1.68,(.64,.92,.86,.56,.64))
    knot = np.asarray(TIE_KNOT)
    clasp = project(np.vstack([knot,knot[:1]]))
    centre = knot.mean(0)
    pearl = project(centre+.66*(knot-centre)-[0.,1.1,0.])
    p.fill(17,-104,clasp,IVORY,until=32)
    p.ink(17,-103,clasp,INK,1.46,(1.,),until=32)
    p.fill(33,-104,clasp,SEAM)
    p.fill(33,-103,pearl,IVORY)
    p.fill(33,-102,pearl[[1,2,3]],FOLD)

    ornaments(p,band)


def ornaments(p, band, *, standing=False, recut=None):
    """The same horn and ear turns serve the portrait and standing papers."""
    mat = frame(band)
    def volume_of(q,name):
        return M.local(recut(name,q) if recut else q) @ mat.T
    def project(q,name='Ears'):
        return volume_of(q,name)[...,:2]

    for side in ((1,-1) if band.yaw>0 else (-1,1)):
        # Draw the crescent along the same 3D horn sweep as the material.
        _, rings, tip = horn_rings(side)
        points = project(np.concatenate([rings,np.broadcast_to(tip,(1,rings.shape[1],3))]),'Horns')
        horn = envelope(points)
        cut = p.clip(horn)
        volume = volume_of(rings,'Horns')
        if hasattr(p,'horn_strokes'):
            p.horn_strokes(volume,horn,cut,points[-1,0])
        else:
            p.fill(17,-281,horn,'#fffefd',until=31)
            p.ink(17,-280,horn,INK,1.86,(.8,.91,.68,1.,.79),until=31)
            p.fill(32,-281,horn,'#2f2c30')
            faces = list(horn_planes(volume))
            accents = [volume_of(q,'Horns') for q in horn_glints(side)]
            seams = [np.roll(row,10,axis=0) for row in volume[[13,18]]]
            paths = [mid for _,mid,_,_ in faces]+accents+seams
            shown = visible_strips(volume,paths)
            for lo,mid,hi,color in faces:
                for q in next(shown):
                    # The return of the hook can be hidden by its own forward
                    # arc. Limit each plane to the visible run of its meridian.
                    first,last = np.argmin(np.linalg.norm(mid[None,:,:2]-q[[0,-1],None],axis=2),axis=1)
                    patch = np.vstack([lo[first:last+1,:2],hi[first:last+1,:2][::-1]])
                    p.fill(32,-280,patch,color,clip=cut)
            p.ink(32,-279,horn,'#1d171d',1.98,(.79,.99,.89,1.,.92))
            for i,runs in enumerate(shown):
                for q in runs:
                    front = i<len(accents)
                    if front:
                        p.ink(17,-272,q,INK,1.2,until=31,clip=cut)
                    p.ink(32,-272,q,'#171318',4.5 if front else 2.8,(.0,.9,1.,.76,.07),clip=cut)
                    p.ink(32,-271,q,'#efe5e8' if front else '#aea0a8',
                          (2.34,1.97,1.35,1.25)[i],(.03,.94,.86,.65,.0),clip=cut)
        # The external helix forms the silhouette, the concha is a separate inset.
        near = standing and side*band.yaw < -78.
        lift = 126 if near else 0
        axis,rings,tip = ear_rings(side)
        root = project(np.concatenate([rings,np.broadcast_to(tip,(1,rings.shape[1],3))]))
        ear = envelope(root,1)
        concha = np.vstack([root[:10,16],root[11,14],root[9:0:-1,12]])
        p.fill(10,-41,ear,'#b6b0bc',until=16)
        p.fill(10,-40,concha,'#847987',until=16)
        p.fill(17,-41,ear,'#ffffff',until=33)
        p.ink(17,-39,ear,INK,1.58,(.86,.97,.62,.74),until=33)
        p.ink(17,-39,concha,INK,1.03,until=33)
        p.fill(34,lift-41,ear,p.wash(project(axis[0]),project(tip),
             [(0.,'#ad7687'),(.39,'#deb3c2'),(.57,'#fff5f4'),(1.,'#fff5f4')]))
        ear_cut = p.clip(ear)
        p.fill(34,lift-40,concha,'#dbadb6',clip=ear_cut)
        p.fill(34,lift-39.8,np.vstack([root[4:11,13],root[11,14],root[9:3:-1,12]]),
               '#f6d6d9',clip=ear_cut)
        p.ink(34,lift-39,root[4:13,17],'#fffdf9',3.8,(.0,.85,.4,.0),clip=ear_cut)
        p.ink(34,lift-39,ear,'#7a4c58',1.76,(.62,.96,.71,.85))
        p.ink(34,lift-39,concha,'#7a4c58',1.68,(0.,.97,.68,.54,.12),clip=ear_cut)
