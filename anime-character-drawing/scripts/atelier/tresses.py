"""Ribbon illustration from the identical neutral, eight-point hair sweeps."""
from random import Random

import numpy as np

from cascade import back_paths, shell_sections
from occlusion import crown
from fringe import front_paths, sections
from master import M, frame, ease, spline
from profile_ink import envelope
from visage import INK

# Diagnostic tint, blocking, ink, colour and filament phases.
GROUP = {
    'back': ('#7f72b8',19,23,30,31),
    'side': ('#5eb89a',20,24,43,44),
    'bang': ('#ed8076',21,25,45,47),
    'crest':('#ec7667',22,26,46,47)
}
SILVER, LILAC, LINING = '#eeeaf3', '#b6a8c3', '#82758f'
DYE = '#352d40'


def hair(p, band, skin, standing=None, *, temple=None, fringe=None, shell_projection=None, dressed=None):
    strict_side = standing is not None and abs(band.yaw)>=78.
    mat = frame(band)
    def project(q):
        return M.local(q) @ mat.T
    # A dark open shell under the cascades, never over the face.
    shell3 = (shell_projection or standing or project)(shell_sections(n=53))
    shell = envelope(shell3[:(14 if standing is None else len(shell3)),:53],panels=True)
    p.fill(18,-250,shell,'#8174b2',until=27,fade=((23,.32),))
    p.fill(23,-251,shell,'#fffefe',until=29)
    p.ink(23,-249,shell,INK,2.,(.4,1.,.8,1.,.87),until=29)
    nape = p.wash(shell3[0,26,:2],shell3[9,26,:2],
                  [(0.,'#d8cfdf'),(.31,LILAC),(.36,LINING),(1.,LINING)])
    p.fill(30,-250,shell,nape,swatch=LINING)
    p.ink(30,-249,shell,DYE,1.8,(.5,1.,.86,.96,.5))
    # In a turning head the near temple crosses in front of the skull.
    # Retain only that visible curved patch, including the occluded roots.
    for path in crown(shell3,mat):
        p.fill(18,50,path,'#8276b5',until=27,fade=((23,.32),))
        p.fill(23,49.5,path,'#fffefd',until=29)
        p.ink(23,51,path,INK,1.22,(.31,.54,.33,.56),until=29)
        p.fill(30,50,path,'#e5dfeb' if strict_side else LILAC)
        if not strict_side:
            p.ink(30,51,path,DYE,1.38,(.45,.82,.2,.49))
        cut = p.clip(path)
        for i in (2,9,43,50):
            q = spline(shell3[:12,i],39)
            p.ink(31,52,q,LINING,6.5,(.0,.71,.34,.04),alpha=.58,clip=cut)
    locks = []
    def loose():
        for path in back_paths(42)+front_paths(48):
            group = path['group']
            project_lock = standing if standing and group=='back' else project
            if temple and (group=='side' or (fringe and group=='crest')):
                project_lock = temple
            if fringe and group=='bang':
                project_lock = fringe
            yield path,project_lock(sections(path))
    for path,rings in loose() if dressed is None else dressed:
        group = path['group']
        if not standing and (rings[:,:,1].min()>505 or rings[:,:,0].min()>485 or rings[:,:,0].max()<-460):
            continue
        z = np.mean(rings[:,:,2],axis=1)
        score = np.percentile(z,57)
        if group=='back':
            rank = 54 if strict_side and np.min(z)>110. else -220
        elif group=='side':
            rank = -50 if np.median(z[len(z)//3:])<0. else 100
            if path['name'] in ('ear-wing','low-wing','turn','feather') and rank>0:
                rank = 70 if strict_side else -20
        elif group=='bang':
            rank = 450 if not path['name'].startswith('wisp') else 600
        else:
            rank = 700
        locks.append((rank,score,path,rings))
    # Restart the local order at each plane. Otherwise the number of visible
    # cascades can push a far-side wing across the near ear during a turn.
    count = {}
    for rank,score,path,rings in sorted(locks,key=lambda l:(l[0],l[1])):
        layer = rank+count.get(rank,0)*.25
        ribbon(p,path,rings,layer,skin,standing=standing is not None,basis=mat)
        count[rank] = count.get(rank,0)+1


def ribbon(p, lock, rings, layer, skin, *, standing=False, basis=None):
    group = lock['group']
    tint, draft, ink, wash, detail = GROUP[group]
    rear, bang = group=='back',group=='bang'
    silk = lock['width'] < 8 or lock['name'].startswith('wisp')
    rand = Random(lock['name']+str(lock['side'])).uniform
    line = envelope(rings,1)
    if len(line)<4:
        return
    cut = p.clip(line)
    if (bang or lock['name'] in ('cheek','cheek-silk','jaw')) and layer>0:
        if hasattr(p,'fringe_cast'):
            p.fringe_cast(line,rings,basis,skin,bang)
        else:
            # A contact shadow follows the *actual* hem and wisps, not a painted
            # horizontal bar above the eyes. Fade the penumbra at the ends.
            for dx,dy,opacity in ((1.,3.,.085),(2.,5.,.057),(3.,7.,.046),(4.,9.,.034),(5.,11.,.022),(6.,13.,.015)):
                p.fill(35,3.3,line+[dx,dy],'#c75774',alpha=opacity,clip=skin,center=line[len(line)//2])
    a,b = rings[:,0,:2],rings[:,4,:2]
    center = rings[:,2,:2]
    t = np.asarray(lock['s'])
    peak = np.max(np.linalg.norm(a-b,axis=1))
    if peak<.1:
        return
    def surface(q, s):
        # Cross the lens in its own coordinates. Neither the strokes nor the
        # boundary between light and shadow are painted in screen space.
        left,right,shine = [np.column_stack([np.interp(s,t,col) for col in v.T])
                            for v in (a,b,center)]
        return left+(right-left)*q[:,None]+(shine-.5*(left+right))*(4*q*(1.-q))[:,None]

    def curve(f, start=0., end=1., sway=0., n=23):
        s = np.linspace(start,end,n)
        return surface(f+sway*np.sin(s*3.42+.54),s)

    def facet(knots, color, depth=.02):
        # Curve even the long edges around a returning lock, retaining the
        # sharp corners of the brush cut across the short axis.
        uv = np.asarray(knots)
        lengths = np.abs(np.roll(uv,-1,0)-uv) @ [5.,44.]
        u,v = np.concatenate([np.linspace(x,y,max(1,int(n)),endpoint=False)
                             for x,y,n in zip(uv,np.roll(uv,-1,0),lengths)]).T
        if lock['side']<0:
            u = 1.-u
        p.fill(wash,layer+depth,surface(u,v),color,clip=cut)

    # Block, then remove the checks from the clean drawing; no raster reveal.
    p.fill(draft,layer,line,tint,alpha=rand(.77,.93),until=27,fade=((23,.33),))
    p.fill(ink,layer-.01,line,'#fffefe',until=wash-1)
    p.ink(ink,layer+.01,line,INK,1.15 if rear else 1.45,(.21,.73,.89,.46,1.,.81,.17),until=wash-1)
    for _ in range(2 if silk else 5 if bang else 4):
        f = rand(.04,.92)
        start = rand(.04,.69)
        end = min(1.,start+rand(.18,.78))
        p.ink(ink,layer+.02,curve(f,start,end,rand(-.09,.09)),INK,
              rand(.28,.8),(.0,.93,.63,.01),alpha=.83,clip=cut,until=wash-1)
    p.ink(27,layer+.03,curve(.044,.02,.36),INK,1.82,(.05,.95,.61,.01),clip=cut,until=wash-1)
    name = lock['name']
    turned = name in ('ear-wing','low-wing','turn','feather')
    crest = group=='crest'
    if rear and standing:
        # Delay the cool cut until the root is clear of the silver crown.
        tone=p.wash(center[0],center[-1],[(0.,'#e5dfeb'),(.31,'#dcd6e7'),
                    (.62,'#d6cde1'),(1.,'#c4b8d2')])
        p.fill(wash,layer,line,tone,swatch='#d6cde1')
        facet([(-.03,.19),(.19,.48),(.38,.57),(.23,.55),(.37,.76),
               (.61,.87),(.11,1.),(-.02,.99)],'#aa9ab8')
        if lock['width']>17:
            facet([(1.04,.36),(.78,.68),(.56,.71),(.77,.61),(.58,.83),(.75,.94),
                   (1.04,.84)],'#eeebf1')
    elif rear:
        # The waves behind the shoulders open out of a common cool nape.
        # Keep the underside broad: most of the dark here is occlusion, not ink.
        p.fill(wash,layer,line,'#a698b4')
        facet([(-.04,.02),(.58,.29),(.26,.71),(.08,.64),(.31,.86),
               (.13,.995),(-.04,1.)],LINING)
        if lock['width']>17:
            facet([(1.05,.31),(.52,.63),(.33,.68),(.73,.58),
                   (.39,.77),(.58,.91),(.76,.96),(1.05,.97)],'#d6cddd')
    else:
        if bang and hasattr(p,'fringe_light'):
            p.fringe_light(lock,line,cut,surface,wash,layer)
        else:
            p.fill(wash,layer,line,SILVER)
        if bang:
            # Find the fall of the silver canopy by altitude on each actual
            # leaf (a wisp starts half-way up it). Vary the length of the
            # cut, not the direction of the key, across neighbouring leaves.
            z = sections(lock)[:,2,2]
            j = np.argmax(z)
            end = np.interp(729.+rand(-2.4,2.4),z[j:][::-1],t[j:][::-1])
            scale = (1.-end) * rand(.44,.89)
            bite = rand(.18,.42)
            if silk:
                teeth = [(-.06,end-.02),(.38,end+.035),(1.06,end-.035)]
            else:
                teeth = [(-.06,end-.14*scale),(bite,end+.13*scale),
                         (bite+.045,end-.28*scale),(.56,end+.22*scale),
                         (.60,end-.06*scale),(.92,end+.12*scale),(1.06,end-.17*scale)]
            facet(teeth+[(1.06,1.),(-.06,1.)],LILAC)
            if not silk:
                # The light returns to just one side of the cut.
                facet([(.91,end-.18*scale),(.97,.96),(.91,.999),
                       (.85,end+.12*scale)],'#f8f5fa',.035)
                facet([(-.03,.52),(.08,.78),(.15,.97),(-.03,1.)],'#9586a1',.04)
        elif crest:
            # A single dark fork underneath the broad, unbroken crown.
            if silk:
                p.fill(wash,layer+.01,line,'#c5b8d0')
            else:
                facet([(-.03,.01),(.54,.09),(.29,.29),(.24,.63),
                       (.08,.88),(-.03,.98)],LILAC)
                facet([(-.03,.03),(.25,.12),(.08,.34),(-.03,.46)],LINING,.04)
        elif silk:
            facet([(-.03,.17),(.63,.63),(1.03,.94),(1.03,1.),(-.03,1.)],LILAC)
        else:
            fold = rand(.65,.75)
            # A low scallop on a turned-out wing, a deeper cut where a
            # cheek lock doubles back. Reserve the centre for clean silver.
            h = .48 if turned else .86
            facet([(-.05,.26),(.12,.45),(.06,fold-.09),(.31,fold+.08),
                   (.24,fold-.04),(.62*h,fold+.04),(.78*h,fold-.02),
                   (.74*h,fold+.10),(h,.92),(.29,1.),(-.05,1.)],LILAC)
            if not turned:
                facet([(-.04,.41),(.09,.66),(.15,.82),(.44,.94),
                       (.06,.88),(-.04,.81)],'#9d8eac',.035)
            facet([(.69,.64),(.89,.86),(.78,.96),(.68,.84),(.76,.88)],
                  '#fbf9ff',.04)

    # Assign pen pressure by the sweep station nearest each contour knot.
    # This keeps roots buried, even if a returning tip reverses on the page.
    station = t[np.argmin(np.sum((line[:,None]-center[None])**2,axis=2),axis=1)]
    opening = .57 if bang else .29 if turned else .12 if crest else .38
    strength = ease(station,opening-.17,opening+.19)
    pressure = (.025+.975*strength)*(.94-.32*ease(station,.87,1.))
    if bang and not silk:
        pressure *= 1.-.7*ease(station,.97,1.)
    size = 1.12 if silk else 1.35 if rear else 1.88
    pigment = '#62536e' if rear else DYE
    p.ink(wash,layer+.08,line,pigment,size,pressure,alpha=.86 if silk else .97,
          clip=cut if name in ('cheek','cheek-silk','jaw') else None)

    # A dark slit and a broken glint, not a repeated stack of airbrush pens.
    if not silk:
        side = lock['side']
        def pen(stage, u, start, stop, tint, width, pressure, sway=0.):
            path = curve(u if side>0 else 1.-u,start,stop,sway*side,39)
            p.ink(stage,layer+.09,path,tint,width,pressure,clip=cut)
        if bang:
            pen(48,.036,.45,.96,'#281f31',2.2,(0.,.25,.88,.78,.25,.04),-.018)
            if name in ('leaf-1','leaf-3','leaf-6'):
                pen(47,.52,.61,end+.08,'#fffefd',2.2,(.01,.83,1.,.18,.0),-.035)
        elif crest:
            pen(48,.045,.035,.58,DYE,2.54,(0.,.92,.84,.38,.03))
            pen(47,.53,.06,.37,'#fffefd',2.75,(0.,.87,.4,.0),.04)
        elif rear:
            pen(detail,.17,.32,.84,LINING,2.55,(0.,.56,.74,.0),.07)
        else:
            if not turned:
                pen(48,.04,.39,.93,DYE,2.3,(0.,.71,.98,.69,.0),-.03)
                pen(detail,.50,fold-.075,fold+.13,'#faf8fd',2.96,(.0,.98,.73,.0),-.035)
            elif name in ('ear-wing','turn'):
                pen(detail,.33,.56,.75,'#fffefd',1.68,(.0,.9,.48,.0),.17)
    if bang and not silk:
        p.ink(42,layer+.04,curve(.3,.6,1.,.15),'#f3c1ba',peak*.31,
              (0.,.6,.89,.12),alpha=.4,clip=cut,until=44)
