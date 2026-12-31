"""Standing figure: cut the shirt on its own curves, then dress the shoulders."""
import numpy as np

import bodice
from linen import (BELL, PLEATS, SKEW, TIE_KNOT, TIE_LINE, TIE_WING, YOKE,
                   cape, lapel, leaf, rim)
from master import spline
from profile_ink import envelope
from proportions import shape

INK, COAT, LIT = '#272032', '#2b282c', '#484248'
WHITE, FOLD, EDGE = '#fffdfc', '#d7c7dc', '#9d879f'
UNIT = np.linspace(0., 1., 21)
RING = np.linspace(0., 2*np.pi, 65)


def _pens(p, project, stage, layer, fit=None):
    def xy(points):
        a = np.asarray(points, float)
        standing = shape(a.reshape(-1, 3), 'Torso').reshape(a.shape)
        if fit is not None:
            standing = fit(standing)
        return project(standing)[..., :2]

    def fill(k, q, color, **kw):
        p.fill(stage, layer+k, q, color, **kw)

    def ink(k, q, color=INK, width=1., pressure=(.22, .96, .82, .15), **kw):
        p.ink(stage, layer+k, q, color, width*np.sqrt(project.scale/1.3), pressure, **kw)
    return xy, fill, ink


def _join(a, b):
    return np.vstack([a, b[::-1]])


def _sides(yaw):
    # At grazing incidence the near return hides the far half of the trim.
    near = -1 if yaw > 0 else 1
    return (-near, near) if abs(yaw) < 64 else (near,)


def _orbit(yaw):
    # Off-axis shoulders have an elliptical horizon, not a circular one.
    _, w, f, b, *_ = YOKE[-1]
    angle = np.radians(yaw)
    axis = -np.arctan2((b-f)*.5*np.sin(angle), w*np.cos(angle))
    return np.linspace(axis-1.535, axis+1.535, 161)


def draw(p, project, side, stage, layer, *, cut=None):
    xy, fill, ink = _pens(p, project, stage, layer, None if cut is None else cut.fit)
    trim = xy
    if hasattr(cut,'panel'):
        trim,_,_ = _pens(p, project, stage, layer, cut.panel)
    yaw = project.yaw
    outline = envelope(xy([bodice.section(z) for z in bodice.levels()]))
    garment = p.clip(outline)
    fill(0, outline, p.wash(outline.min(0), outline.max(0),
         [(0., LIT), (.48, COAT), (.87, '#1b1821')]))
    ink(.1, outline, width=1.62, pressure=(.84, 1., .66, .98, .86))

    # Find the two apparent tangents of the white panel in the actual lens.
    # Beyond a tangent, projecting the full seam paints across the near side.
    z = np.linspace(663., 568., 96)
    x = bodice.chart(z)[2][:, None]*np.linspace(-1., 1., 97)
    if cut is None:
        q = project(np.stack((x, bodice.surface(x, z[:, None]), np.broadcast_to(z[:, None], x.shape)), -1))
    else:
        # Project the full meridians through the side seam. Tangencies
        # depend on azimuth: never paint the old black inset over the side.
        station = np.array([bodice.section(bodice.design_z(v)) for v in z])
        columns=np.arange(-24,25)
        q = xy(station[:,columns])
        x = np.broadcast_to(np.linspace(-32.,32.,q.shape[1]),q.shape[:2])

    dx, dy = np.gradient(q[..., :2], axis=1), np.gradient(q[..., :2], axis=0)
    front = dx[..., 0]*dy[..., 1] > dx[..., 1]*dy[..., 0]
    if cut is not None:
        front &= abs(columns)<=cut.linen_edge(z)[:,None]
    i = np.arange(len(z))
    lo, hi = front.argmax(1), x.shape[1]-1-front[:, ::-1].argmax(1)
    if hasattr(p,'held_linen'):
        q,lo,hi=p.held_linen(q,columns,cut.linen_edge(z))
    left, right = q[i, lo, :2], q[i, hi, :2]
    white = _join(left, right)
    fill(1, white, p.wash((left[0]+right[0])*.5, (left[-1]+right[-1])*.5,
         [(0., FOLD), (.43, WHITE), (.65, WHITE), (.68, '#efe6ee'), (1., FOLD)]), clip=garment)
    for idx, edge in ((lo, left), (hi, right)):
        u = x[i, idx]*(.83-.11*np.cos((z-576.)*.074))
        panel = np.column_stack((u, bodice.surface(u, z), z))
        if cut is None:
            inner=project(panel)[:, :2]
        else:
            # Trace two actual meridians on the exposed side of the sleeve.
            toward = 1 if idx is lo else -1
            inner=q[i,np.clip(idx+2*toward,lo,hi),:2]
        fill(1.1, _join(edge, inner), FOLD, clip=garment)
        ink(1.2, edge, width=1.12, clip=garment)
        if abs(u[-1]) > 9.:
            dart = inner[-23:-1]
            ink(1.2, dart, EDGE, .94, (.0, .67, .39, .0), clip=garment)
    ink(1.3, xy([cape(1., a) for a in _orbit(yaw)]), EDGE, 7.1, (.02, .77, 1., .62, .02),
        clip=[garment, p.clip(white)], alpha=.60)

    # Each gathered leaf has its own fold direction and an overlapping lip.
    rim_uv = spline([(0, 0), (.83, 0), (.98, .11), (1, .57), (.96, .97), (.52, 1), (0, 1)], 43)
    k = 6. if abs(yaw) > 68 else 2.
    for s in _sides(yaw):
        for j in reversed(range(len(PLEATS)-1)):
            if k == 6.:
                # In profile the crest is in front of the edge. Trace the
                # union of its projected arcs, not the folded-back UV border.
                folds = trim(leaf(j, UNIT[None, :], UNIT[:, None], s))
                lip = envelope(folds, 1)
                fill(k, lip, p.wash(folds[0, 0], folds[-1, 0],
                     [(0., FOLD), (.35, WHITE), (.74, WHITE), (1., FOLD)]))
                ink(k, lip, '#493c50', .92, (.59, .84, .74, .65))
                continue
            crease = .45+.17*SKEW[j]
            tuck = spline([(0, .29), (.73, crease), (.41, crease+.08), (.06, .57), (.34, .94), (0, 1)], 27)
            u, v = np.clip(np.vstack([rim_uv, tuck]), 0., 1.).T
            panel, pinch = np.split(trim(leaf(j, u, v, s)), [len(rim_uv)])
            fill(k, panel, WHITE)
            fill(k, pinch, FOLD, clip=p.clip(panel))
            ink(k, panel[7:], '#46394a', .94, (.04, .85, .53, .99, .21))
            ink(k, pinch[:8], '#69576f', .85, clip=p.clip(panel))

    # Band, folded return and studs. In profile a disc becomes a sliver;
    # its shank and rolled edge still stand out from the linen.
    ribbon = trim(bodice.attached(np.array([-7., -6.4, 6.4, 7.])[:, None], bodice.BAND_LEVELS,
                                np.array([.55, bodice.BAND, bodice.BAND, .55])[:, None]))
    for j in (0, 2):
        fill(3, _join(ribbon[j], ribbon[j+1]), EDGE)
    fill(3.1, _join(ribbon[1], ribbon[2]), '#f5eef5')
    for s in _sides(yaw):
        ink(3.2, ribbon[1 if s < 0 else 2], width=.98, pressure=(.15, .9, .91, .5))
    for h in bodice.BUTTONS:
        discs = xy([bodice.button(h, r, d, RING) for r, d in bodice.BUTTON_PROFILES])
        if cut is not None:
            discs=project(np.array([cut.disc(h,r,d,RING) for r,d in bodice.BUTTON_PROFILES]))[..., :2]
        button = envelope(discs, 1)
        fill(4, button, COAT)
        ink(4.1, button, width=.96, pressure=(.64, .96, .8))
        ink(4.2, discs[-1][51:62], '#dfcdd8', 1.06, (.05, .97, .04))


def draw_collar(p, project, side, stage, layer, *, fit=None):
    xy, fill, ink = _pens(p, project, stage, layer, fit)
    yaw = project.yaw
    a = _orbit(yaw)
    neck, top, hem, inset = xy([[cape(t, v) for v in a] for t in (0., .17, 1., .957)])
    stand = xy([(15.58*np.sin(v), .86-19.44*np.cos(v), 637.1) for v in a])
    fill(0, _join(stand, neck), WHITE)
    fill(0, _join(neck, top), FOLD)
    ink(.1, np.vstack([stand, top[::-1], stand[:1]]), '#493545', 1.17, (.74, .97, .87, .68))
    sides = [xy([cape(t, v) for t, *_ in YOKE[1:]]) for v in (a[0], a[-1])]
    shawl = np.vstack([top, sides[1][1:], hem[::-1], sides[0][::-1], top[:1]])
    mask = p.clip(shawl)
    fill(1, shawl, p.wash(top.mean(0), hem.mean(0), [(0., '#1b1821'), (.62, COAT), (1., '#383238')]))
    for angle in (np.arange(-5, 5)+.5)*np.pi/5:
        if abs(angle+np.radians(yaw)) > 1.55:
            continue
        facets = [cape(.42, angle-.08), cape(.68, angle-.14)]
        facets += [cape(.965, v) for v in np.linspace(angle-.2, angle+.12, 15)]
        facets += [cape(.76, angle+.11), cape(.64, angle+.22)]
        fill(1.1, xy(facets), LIT, clip=mask)
    fill(1.2, _join(hem, inset), '#bdafb9', clip=mask)
    ink(1.3, inset, '#493b4b', .84)
    ink(1.4, shawl, width=1.54, pressure=(.66, .89, 1., .95, .67))

    for s in _sides(yaw):
        corners = [(0., v) for v in UNIT]+[(u, 1.) for u in UNIT[1:]]
        corners += [(1., v) for v in UNIT[-2::-1]]+[(u, 0.) for u in UNIT[-2::-1]]
        flap = xy(np.array([lapel(u, v) for u, v in corners])*[s, 1, 1])
        fill(2, flap, WHITE)
        fill(2, flap[[2, 45, 41, 49, 60, 70]], FOLD, clip=p.clip(flap))
        ink(2, flap, width=1.25, pressure=(.48, 1., .73, .63, .54))

    # The bell can have a longer free fall than the shoulder fabric.
    if hasattr(getattr(p,'cut',None),'jabot'):
        xy,_,_ = _pens(p, project, stage, layer, p.cut.jabot)
        return _white_bell16(p, project, xy, fill, ink)
    rings = xy([[rim(r, v) for v in RING] for r in BELL[:7]])
    bell = envelope(rings[:6])
    cut = p.clip(bell)
    fill(3, bell, FOLD)
    fill(3.1, _join(rings[:6, -9], rings[:6, 6]), WHITE, clip=cut)
    ink(3.2, rings[:5, -11 if yaw > 0 else 10], EDGE, 1.7)
    ink(3.3, bell, width=1.32, pressure=(.82, .97, .68, .93))
    if abs(yaw) < 82:
        for j, color in ((5, WHITE), (6, '#716477')):
            fill(3.4, rings[j], color)
            ink(3.4, rings[j], width=1.04, pressure=(.85, .72, .96))
        # Embroider the two arms of the cross on the tapered surface.
        rows = np.asarray(BELL[4::-1])
        half = [(1.1, 613.55), (1.1, 610.58), (3.62, 610.58),
                (3.62, 608.42), (1.1, 608.42), (1.1, 601.65)]
        x, z = np.array(half+[(-x, z) for x, z in half[::-1]]+half[:1]).T
        w, f, b = [np.interp(z, rows[:, 3]+rows[:, 4], c) for c in rows[:, :3].T]
        cross = xy(np.column_stack((x, f+.5*(b-f)*(1.-np.sqrt(1.-(x/w)**2)), z)))
        fill(4, cross, WHITE, clip=cut)
        ink(4, cross, width=.83, pressure=(.96, .93, .99), clip=cut)

    for s in _sides(yaw):
        wing = xy(np.array(TIE_WING)*[s, 1, 1])
        stripe = xy(np.array(TIE_LINE)*[s, 1, 1])
        fill(5, wing, COAT)
        fill(5, _join(wing[:3], stripe), '#5f595e')
        ink(5, stripe, FOLD, 1.95, (.26, .96, .72, .17))
        ink(5, np.vstack([wing, wing[:1]]), width=1.02, pressure=(.63, .95, .84, .67))
    if abs(yaw) < 82:
        knot = np.array(TIE_KNOT)
        pearl = xy(knot.mean(0)*.34+.66*knot-[0., 1.1, 0.])
        fill(6, xy(knot), INK)
        fill(6, pearl, WHITE)
        fill(6, pearl[[1, 2, 3]], FOLD)


def _white_bell16(p, project, xy, fill, ink):
    """The cone uses linen stations; facing and return use the pre-fall ink chart."""
    from cape_fit16 import bell

    def sewn(x, y, z):
        return project(bell(np.column_stack((x, y, z))))[..., :2]

    if abs(project.yaw) > 96.:
        return
    rings = xy([[rim(r, v) for v in RING] for r in BELL[:7]])
    cone = envelope(rings[:6])
    shade = p.clip(cone)
    fill(3, cone, WHITE)
    if abs(project.yaw) >= 80.:
        ink(3.1, cone, width=1., pressure=(.8, .96, .75))
        return
    # Lift the pen across the open return, not along a straight hull chord.
    up = (rings[6, 16]-rings[6, 48])[[1, 0]]*[-1., 1.]
    lip = (rings[6, 29]+rings[6, 35])*.5
    h = ((cone-lip)@up)/((rings[0, 0]-lip)@up)
    ink(3.1, cone, width=1.04, pressure=np.clip(10.*h-.08, 0., .91))
    # Draw both sides of the turning lip. The short inner stitches end
    # on the return, while the long pair carries the white centre band.
    inside = np.vstack((rings[6, :30], rings[6, 35:]))
    opening = p.clip(inside)
    fill(3.2, inside, '#faf9fa')
    z = np.linspace(645.24, 655., 33)
    y = np.interp(z, [645.5, 650., 651., 655.], [-41.6, -40., -39.4, -38.7])
    gap = 3.82-.126*np.clip(z-645.5, 0., 8.7)
    u = np.linspace(6.1, 14.7, 29)
    for s in (-1, 1):
        edge = rings[6, 16:30] if s > 0 else rings[6, 48:34:-1]
        end = sewn(s*gap[:1], y[:1], z[:1])
        ink(3.3, np.vstack((edge, end)), width=.76, pressure=(.64, .91, .95))
        arc = sewn(s*u, -41.63-.0034*u*u, 645.98+.000062*u**4)
        ink(3.3, arc, width=.54, pressure=(.95, .87, .6, .09), clip=opening)
        ink(3.4, sewn(s*gap, y, z), width=.68, pressure=(.84, .98, .94), clip=opening)
        rib = sewn(s*(gap+2.36+.025*(z-649.)), y, z)
        ink(3.5, rib[3:], width=.55, pressure=(.8, .92, .96, .7), clip=opening)
    tuck = sewn(-.39+.042*(z-648.), y, z)
    ink(3.6, tuck[7:], width=.53, pressure=(.01, .67, .87, .55), clip=opening)
    front = np.r_[48:64, :17]
    ink(3.7, rings[6, front], width=.84, pressure=(.43, .94, .95, .52))
    ink(3.8, rings[4, front], width=.59, pressure=(.04, .95, .93, .11), clip=shade)

    # Centre line between the two painted boundaries of the outlined cross.
    half = [(.76, 612.79), (.76, 609.79), (3.6, 609.79),
            (3.6, 608.47), (.76, 608.47), (.76, 601.81)]
    x, z = np.array(half+[(-x, h) for x, h in half[::-1]]+half[:1]).T
    rows = np.asarray(BELL[4::-1])
    w, f, b = [np.interp(z, rows[:, 3]+rows[:, 4], c) for c in rows[:, :3].T]
    cross = xy(np.column_stack((x, f+.5*(b-f)*(1.-np.sqrt(1.-(x/w)**2)), z)))
    ink(4, cross, width=.72, pressure=(.98,), clip=shade)

    for s in _sides(project.yaw):
        fill(5, xy(np.asarray(TIE_WING)*[s, 1, 1]), WHITE, clip=shade)
    fill(5.1, xy(TIE_KNOT), WHITE)
    x = np.linspace(-6.6, 6.6, 65)
    h = 678.31-1.21*np.hypot(x, .42)
    ink(5.2, sewn(x, -35.1-.47*(678.-h), h), width=.73, pressure=(.08, .92, .99, .91, .06))
    x = x[6:-6]
    ink(5.3, sewn(x, -38.1+.05*x*x, 675.14-.144*x*x), width=.65, pressure=(.12, .96, .9, .11))
