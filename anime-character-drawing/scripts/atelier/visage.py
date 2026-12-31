"""Head painting on measured surfaces. Run against a Paper, never a background plate."""
from math import radians

import numpy as np

from master import (BROW, FRECKLES, M, LASH_IN, LASH_OUT, blade, complexion, eyes, ellipse, frame,
                    lids, orbital, silhouette, spline)
from ring import clip_front
from opal import IRIS_STOPS, iris_marks
from paper import stroke_outline

INK = '#272032'
WARM = '#894759'
ROSE = '#d96573'


def mist(p, step, layer, point, radii, tone, alpha, *, clip=None, until=None):
    x, y = point[:2]
    rx, ry, *angle = radii
    tint = p.wash((x,y), radii, [(0.,tone,1.), (.48,tone,.53), (1.,tone,0.)], True)
    p.fill(step, layer, ellipse(x, y, rx, ry, 52, *angle), tint, alpha=alpha,
           center=(x,y), clip=clip, until=until, swatch=tone)


def move_to_skin(points, mat):
    x, y = np.asarray(points).T
    return np.column_stack([x,y,complexion(x,y)]) @ mat.T


def smooth_band(points, side, band, n=36):
    return band.project(spline(points,n) * [side,1])


def break_at_rim(p, stage, layer, curve, color, width, pressure, **kw):
    """Never join across a missing segment or restart its pressure curve."""
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve[:,:2],axis=0),axis=1))]
    if arc[-1]<1.e-4:
        return
    pr = np.interp(arc/arc[-1], np.linspace(0.,1.,len(pressure)), pressure)
    mask = curve[:,2]>=0
    for run in np.split(np.arange(len(curve)), np.where(np.diff(mask))[0]+1):
        if mask[run[0]] and len(run)>=2:
            p.ink(stage,layer,curve[run],color,width,pr[run], **kw)


def surface_window(p, band, mat):
    """Clip painted strokes to the visible side of the nose.

    Project both flanks of the raised nasal bridge. Their depth is compared
    with that of the eye-height sphere *on the same orthographic ray*.
    Only the occluding part extends the nose into the far-eye window.
    """
    side = int(np.sign(band.yaw))
    if not side:
        return None
    # Work in unrolled coordinates, then tilt the mask like the rest of the head.
    view = frame(M.band(band.yaw,band.pitch))
    x,y = np.meshgrid(np.linspace(-37,37,91),np.linspace(-100,170,220))
    xyz = np.stack([x,y,complexion(x,y)],-1) @ view.T
    X,Y,Z = np.moveaxis(xyz,-1,0)
    ref = np.sqrt(np.maximum(0.,band.radius**2-X*X-Y*Y))
    mask = Z>ref+.15
    base = np.stack([np.zeros(len(x)), y[:,0], complexion(0.,y[:,0])],axis=1) @ view.T
    # At a grazing angle the ridge may turn back in Y. Keep the outside envelope.
    step = .65
    low = Y.min()
    ix = ((Y-low)/step).astype(int)
    n = int(ix.max())+1
    top = np.full(n, -np.inf)
    np.maximum.at(top, ix[mask], side*X[mask])
    yq = low+step*(np.arange(n)+.5)
    k = np.argsort(base[:,1])
    spine = np.interp(yq, base[k,1], side*base[k,0])
    limit = np.maximum(top,spine)
    curve = np.column_stack([side*limit,yq])
    plane = np.vstack([curve, [side*500,yq[-1]], [side*500,yq[0]]])
    rotation = mat @ view.T
    return p.clip(plane @ rotation[:2,:2].T)


def visage(p, band, gaze):
    mat = frame(band)
    head = silhouette(band)[:,:2]
    mask = p.clip(head)
    theta = radians(band.roll)
    face_mid = np.array([0.,75.,169.])@mat.T
    light = p.wash(face_mid[:2]-[63,85],(295,310,theta),[(0.,'#fffaf3'),(.51,'#fff2ed'),
                     (.76,'#ffdfd9'),(.92,'#efbbc1'),(1.,'#d594a3')],True)
    clay = p.wash((-119,-122),(100,65),[(0.,'#fcfcfd'),(.7,'#ebe9eb'),(.72,'#c2bdc6'),(1.,'#aca5b4')])
    p.fill(7,0,head,'#fffdfa',until=8)
    p.ink(7,1,head,'#543957',1.9,(.08,.9,.62,.97,.55,.14),until=17)
    p.fill(9,0,head,clay,until=13)
    p.fill(14,0,head,'#fffeff',until=33)
    p.ink(17,2,head,INK,1.85,(.16,.61,.82,.64,.96,1.,.78,.51,.28),until=33)
    p.fill(34,0,head,light,swatch='#ffe6dd')
    p.ink(34,4,head,'#9f5262',1.58,(.05,.42,.58,.72,.92,.87,.66,.39,.08))
    cheek = head[123:347]
    p.ink(35,4,cheek,'#87404e',1.18,(.06,.34,.92,.58,.08),alpha=.72)
    # The actual foreground sweeps stamp the fringe shadow onto this clip.
    for side in (-1,1):
        cheekpoint = move_to_skin([[102*side,121]],mat)[0]
        if cheekpoint[2]<0:
            continue
        short = .64 if side*band.yaw>0 else 1.
        mist(p,35,3,cheekpoint,(63*short,40,theta-side*.19),'#fa7f90',.31,clip=mask)
        mist(p,35,3,cheekpoint,(40*short,23,theta-side*.19),'#ff8c8f',.18,clip=mask)
        for j in range(7):
            c = move_to_skin([[side*(93+4*j),117-.48*j]],mat)[0,:2]
            p.ink(35,3,[c+[1.2,-2],c+[-1.3,3]],'#c66978',.75,(.05,.87,.1),alpha=.34,clip=mask)
        ledge = smooth_band([(44,-27),(73,-37),(116,-32),(145,-12)],side,band)
        for j in range(5):
            p.ink(35,3,ledge,'#cf6378',44-j*7,(0,.85,1.,.66,0),alpha=.048,clip=mask)
    window = surface_window(p,band,mat)
    near = 1 if band.yaw<=0 else -1
    for side in (near,-near):
        clips = [mask]
        if side!=near and window:
            clips.append(window)
        gaze.get('paint_eye',eye)(p,band,side,mat,gaze,clips,side==near)
    expression(p, mat, mask, band)
    return mask


def eye(p, band, side, mat, gaze, clips, near, *, aperture_only=False):
    ts = .5-.5*np.cos(np.linspace(0,np.pi,95))
    upper, lower, _ = eyes(band,side,ts)
    # The eyelid is the aperture. The coloured strip extending beyond its
    # corners is another contour, shared with the Blender sweep.
    anchors=(np.array([45.,52.4,92.,LASH_OUT])-LASH_IN)/(LASH_OUT-LASH_IN)
    lash_x,lb,lt=blade(np.unique(np.r_[ts,anchors]))
    foot=orbital(band,np.column_stack([side*lash_x,lb]))
    crest=orbital(band,np.column_stack([side*lash_x,lt]))
    contour=np.vstack([foot,crest[::-1],foot[:1]])
    lid = clip_front(np.vstack([upper,lower[::-1]]))
    if len(lid)<3:
        return
    window = [*clips, p.clip(lid)]
    def local(points, n=34):
        return orbital(band,spline(points,n)*[side,1])
    step = 36 if near else 39
    def trace(stage,layer,curve,color,width,pressure=(0.,.92,1.,.09),**kw):
        break_at_rim(p,stage,layer,curve,color,width,pressure,clip=clips,**kw)

    trace(8,9,upper,'#382d3d',2.15,until=13)
    trace(8,9,lower,'#655872',1.2,until=13)
    trace(8,9,crest,'#493d57',1.7,until=13)
    brow = smooth_band(BROW,side,band)
    trace(8,9,brow,INK,1.3,until=15)
    basis = M.painted(side,mat,**gaze)
    c, pos, normal, across, down = basis
    diameter = M.iris_radius
    mounted = gaze.get('rest') or gaze.get('follow')
    def project(q):
        if mounted:
            return M.pigment(side,q) @ np.stack([across,down,normal])
        return (pos-c) + diameter*np.asarray(q) @ np.stack([across,down])
    def on_surface(q):
        return c[:2]+project(q)[:,:2]
    disk = ellipse(0,0,1,1,96)
    neutral = M.gaze(side,mat,ahead=True)
    initial = neutral[1]+diameter*disk@np.stack(neutral[3:])
    iris = on_surface(disk)
    grazing = mounted and normal[2]<M.iris_radius/M.eye_radius
    if grazing:
        # At a grazing angle the projected arc includes the globe tangent,
        # not the rear rim of the pigment. Join the two visible arcs.
        import cv2
        tangent = M.eye_radius*ellipse(0,0,1,1,240)
        arc = tangent[tangent@normal[:2] >= M.arm]
        rim = project(disk)
        cloud = np.vstack((rim[rim[:,2]>=0,:2],arc))
        if len(cloud)>=3:
            iris = c[:2]+cv2.convexHull(cloud.astype('f'))[:,0,:]
    colorclip = [*window,p.clip(iris)]
    p.fill(11,10,initial,'#8c8a90',until=11,clip=clips)
    p.fill(12,10,iris,'#96969e',until=12,clip=clips)
    corrected = on_surface([[0.,0.]])[0]
    if np.linalg.norm(neutral[1][:2]-corrected)>.05:
        p.ink(12,40,[neutral[1][:2],corrected],'#9e4854',1.7,(1,1),until=12)
        for pt,clr in ((neutral[1],'#e1a874'),(corrected,'#216e79')):
            p.fill(12,41,ellipse(*pt[:2],2.6,2.6),clr,until=12)
    p.fill(13,8,lid,'#fffbff',clip=clips,until=13)
    p.fill(13,10,iris,'#78777d',clip=window,until=13)
    trace(13,15,upper,INK,3.2,until=14)
    trace(13,15,lower,INK,1.25,until=14)
    # The dark skirt of the upper lid is drawn before the pupil, one hatch at a time.
    p.ink(14,10,iris,INK,1.5,(.4,.7,1.,.6,.8),clip=window,until=step-1)
    for j,x in enumerate(np.linspace(-.99,.99,86)):
        y = -np.sqrt(1.-x*x)
        dy = (.28+.13*np.cos(j*2.36)+.2*np.sin(j*5.11)) * (-y)**.4
        path = on_surface([[x,y],[x*.978,y+.10],[x*.92+.025*np.sin(j*32),y+.36+dy]])
        p.ink(14,11,path,'#261d2d',1.42,(1.,.85,0.),alpha=.90,clip=colorclip,until=step-1)
    p.fill(15,12,on_surface(ellipse(0.,-.12,.31,.53)),INK,clip=colorclip,until=step-1)
    p.fill(15,14,clip_front(contour),INK,clip=clips,until=step-1)
    trace(15,15,crest,INK,1.9,(.51,.92,1.,.41),until=step-1)
    trace(15,16,lower,INK,.98,(0.,.23,.65,.0),until=step-1)
    for offset in (-6.,-10.):
        xs,ys,*_ = lids(ts)
        line = orbital(band,np.column_stack([side*xs,ys+offset]))
        trace(15,14,line,INK,.86,(0.,.57,.75,.10,0.),until=step-1)
    # Delicate waterline and warm occlusion of the sclera.
    white = p.wash(upper[44],lower[44],[(0.,'#926571'),(.18,'#caa3ac'),
        (.40,'#ebe1e6'),(.67,'#fffaf5'),(1.,'#fff2ef')])
    p.fill(step,9,lid,white,clip=clips,swatch='#efe3e4')
    trace(step,13,lower,'#ce8183',1.46,(0.,.21,.47,.54,.29,0.),alpha=.58)
    trace(step,13,lower[49:72],'#b06873',.84,(0.,.67,.32,.0),alpha=.66)
    trace(step,13,lower[22:57],'#fffdf9',.92)
    iristone = p.wash(pos-diameter*down,pos+diameter*down,IRIS_STOPS)
    p.fill(step+1,10,iris,iristone,clip=window,center=pos,swatch='#24223e')
    # Use the same pressure paths and pigment recipe as the 3D eye disc.
    for brush in getattr(p,'iris_marks',iris_marks)():
        q = np.asarray(brush['points'])
        spine = on_surface(q)
        edge = stroke_outline(q,np.asarray(brush['pressure'])*brush['width'])
        outline = clip_front(project(edge))[:,:2]+c[:2] if grazing else on_surface(edge)
        if len(outline)>=3:
            p.ink(step+1,11,spine,brush['color'],diameter*brush['width'],
                  brush['pressure'],alpha=brush['opacity'],clip=colorclip,outline=outline)
    if aperture_only:
        # A moving D176 socket supplies its own wing, lower marks and brow.
        return
    # A single, softly falling white wing. Its two returns have finite
    # radii. The silhouette deliberately stops before the old crossed tips.
    step += 2
    crease=local([(54,-39),(77,-43),(106,-43),(130,-33)])
    trace(step,13,crease,'#ac676b',1.,(0.,.49,.66,0.),alpha=.68)
    trace(step,13,local([(59,-42),(80,-46),(109,-46)]),'#fff6ef',1.23)
    lash=p.wash(crest[38],foot[45],[(0.,'#fffdfa'),(.66,'#fffefd'),(1.,'#e9e3f2')])
    p.fill(step,15,clip_front(contour),lash,clip=clips,swatch='#fffafa')
    edge=np.searchsorted(lash_x,52.5)
    cherry=np.vstack([crest[:edge],foot[:edge][::-1]])
    p.fill(step,16,clip_front(cherry),'#ae3644',clip=clips)
    trace(step,17,local([(52.6,-31.5),(52.,-26.1),(52.9,-21.2)]),'#6c2840',1.32,
          (.52,1.,.65))
    trace(step,17,local([(41.9,-25.7),(44.5,-27.4),(48.6,-27.8)]),'#ffb6a1',1.18)
    trace(step,18,contour,'#3a2133',2.32,(.91,.87,1.,.65,.61,.84,.69,.81,.91))
    trace(step,19,crest[47:81],'#6d4054',.68,(.18,.82,.51,.02))
    trace(step,19,foot[56:84],'#e6a39c',.76,(0.,1.,.6,0.),alpha=.77)
    for j in (49,54,59):
        x,y = lower[j,:2]
        d = np.array([side*1.5,1.8+.65*np.sin(j)])
        if lower[j,2]>0:
            p.ink(step,18,[[x,y],[x+d[0]*.26,y+.65],[x+d[0],y+d[1]]],'#b86c74',
                  .87,(.68,.82,.02),clip=clips,alpha=.55)
    trace(16,20,brow,INK,2.1,(.09,.82,1.,.12),until=41)
    trace(28,20,brow,INK,1.22,(.02,.85,.92,.07),alpha=.82,until=41)
    trace(42,20,brow,'#884d63',2.45,(.12,.99,.74,.04))
    # Refine the brow on the skin layer; a later mark is not a nearer one.
    trace(42,20,brow,'#483451',1.55,(.04,.86,.97,.05),alpha=.64)
    trace(49,20,foot[35:73],'#ac575e',.68,(0.,.84,.12),alpha=.77)
    trace(49,20,lower[44:55],'#fffaf3',1.29)
    for across0,down0 in FRECKLES:
        q = orbital(band,ellipse(across0,down0,2.15,2.15,28)*[side,1])
        visible = clip_front(q)
        if len(visible)>2:
            p.fill(17,22,visible,INK,until=34,clip=clips)
            p.fill(35,22,visible,'#5e3043',clip=clips)
            p.fill(49,22,visible,INK,clip=clips,alpha=.85)


def expression(p, mat, mask, band):
    sign = 1 if band.yaw<=0 else -1
    def skin(coords):
        return move_to_skin(spline(coords),mat)
    nose = skin([(sign*1.,107), (sign*1.65,114), (sign*3.4,118)])
    mouth = skin([(-9,165.6),(-4,165.),(2,164.9),(8.8,165.35)])
    p.ink(16,12,nose,INK,1.28,(.02,.9,.06),until=33,clip=mask)
    p.ink(16,12,mouth,INK,1.51,(.03,.87,1.,.13),until=33,clip=mask)
    mist(p,35,8,nose[19],(8.,13.,-.09),'#e48275',.34,clip=mask)
    mist(p,35,8,nose[8],(4.,6.),'#fff8e9',.87,clip=mask)
    mist(p,35,8,mouth[15],(23,9,0.),'#fa968e',.34,clip=mask)
    p.ink(35,12,nose,'#ac5b60',1.48,(.01,.84,.16),clip=mask)
    p.ink(35,12,mouth,'#6d3846',1.84,(0.,.91,1.,.21),clip=mask)
    p.ink(35,12,skin([(-6,169.4),(.7,169.7),(5,169.1)]),'#fff9ee',1.53,(0.,.93,.06),clip=mask)
    p.ink(49,12,mouth[4:27],'#3e222f',1.15,(.07,1.,.72,.04),clip=mask)
