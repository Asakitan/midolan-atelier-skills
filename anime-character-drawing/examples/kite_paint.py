"""Kite's portrait pens. Coordinates are Y-up; all output is straight sRGB."""
import numpy as np

from charfit.marks import unpack
from charfit.volumes import loft, measure_sections


def _rise(x, low, high):
    t = np.clip((x-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def _lay(c, tint, load):
    c += (np.asarray(tint)-c)*load[..., None]


def _nib(d, width, aa):
    return _rise(width-np.abs(d), -aa, aa)


def _spark(x, y, width, height, lean, pinch):
    """Long point and short flanks of a tilted, pinched diamond."""
    a, b = abs(x-lean*y)/width, abs(y+lean*x)/height
    # Distance to the local tangent, so each point gets the same nib.
    slope = np.hypot((1.+pinch*b)/width, (1.+pinch*a)/height)
    return _rise((a+b+pinch*a*b-1.)/slope, .006, -.006)


def iris_colors(x, y, rp_fraction):
    """Local unit iris disc, with the same light direction in both eyes.

    Positive Y is up. Supply unmirrored chord coordinates of any common
    shape; the eye aperture and outer clipping belong to the caller.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    r = np.hypot(x, y)
    c = np.broadcast_to([19., 18., 31.], x.shape+(3,)).copy()
    # An indigo upper lid over a copper crescent. Keep the limbus in ink.
    low = -y-.14*x*x+.052*x
    _lay(c, [40, 29, 46], _rise(low, -.52, .05))
    _lay(c, [97, 43, 43], _rise(low, -.15, .16))
    _lay(c, [171, 73, 30], _rise(low, .06, .40))
    _lay(c, [241, 143, 45], _rise(low, .27, .67))
    _lay(c, [255, 197, 72], _rise(low, .56, .84))
    rim = .916+.013*x-.016*y
    _lay(c, [77, 36, 47], .86*_rise(r, rim-.145, rim)*_rise(-y, .12, .46))
    _lay(c, [20, 16, 27], _rise(r, rim-.008, rim+.008))

    # Broken compass facets. Each pen has its own azimuth from six o'clock,
    # travel, pressure and skew. Leave the middle quiet at thumbnail size.
    copper, honey, gold = [118, 44, 33], [246, 148, 46], [255, 222, 132]
    for angle, start, end, width, lean, colour in (
            (-76, .66, .85, .011, -.020, honey), (-67, .49, .87, .030, .039, copper),
            (-60, .55, .87, .013, .043, honey), (-50, .56, .88, .022, .031, honey),
            (-45, .56, .84, .010, -.016, gold), (-33, .49, .87, .016, -.020, gold),
            (-27, .61, .89, .033, -.024, honey), (-16, .68, .82, .019, .026, gold),
            (-11, .57, .91, .008, -.007, gold), (-5, .48, .76, .035, .029, honey),
            (6, .55, .86, .018, -.018, honey), (14, .68, .89, .021, .010, gold),
            (23, .55, .86, .029, -.042, gold), (29, .65, .84, .012, -.009, gold),
            (43, .49, .87, .012, -.030, honey), (55, .67, .87, .008, .014, gold),
            (65, .53, .88, .018, .014, honey), (77, .54, .81, .008, -.016, honey)):
        a = np.radians(angle)
        t = np.clip((r-start)/(end-start), 0., 1.)
        pressure = np.minimum(t/.28, (1.-t)/.72)
        gap = x*np.cos(a)+y*np.sin(a)+lean*(t-.5)
        load = _nib(gap, width*pressure, .008)*_rise(pressure, 0., .25)
        _lay(c, colour, .88*load*(y < 0.))

    # A broken lip of light across the lower facets, just outside the pupil.
    wave = r-rp_fraction-.112+.056*x
    tail = _rise(y, -.09, -.46)*_rise(x, -.82, -.36)*_rise(x, .61, .44)
    cut = _rise(x, -.14, -.32)+_rise(x, .04, .14)
    _lay(c, gold, .75*tail*cut*_nib(wave, .019*tail, .007))
    _lay(c, [13, 13, 24], _rise(r, rp_fraction+.008, rp_fraction-.008))
    # Keep both sharp edges away from the pole of the globe's UV chart.
    arc = _rise(x, .24, .51)*_rise(x, .87, .50)
    _lay(c, [70, 71, 97], .72*arc*_nib(y-.405+.17*x, .023*arc, .008))
    _lay(c, [255, 255, 249], _spark(x+.215, y-.213, .389, .524, .22, 22.))
    _lay(c, [253, 251, 255], _rise(np.hypot((x+.51-.30*(y-.428))/.067, (y-.428)/.09), 1.08, .93))
    _lay(c, [231, 230, 255], _rise(np.hypot(x+.405, y-.567), .036, .022))
    _lay(c, [255, 248, 215], _spark(x-.54, y+.39, .121, .153, -.24, 9.))
    _lay(c, [255, 246, 218], _rise(np.hypot(x-.64, y+.27), .042, .029))
    return c/255.


def eye_art(eye, ri, rp, grid, rgb):
    """The globe uses polar UVs; do not repeat the iris on its rear pole."""
    u, v = np.broadcast_arrays(*grid)
    theta, phi = (1.-v)*np.pi, 2.*np.pi*u
    radius = np.sin(theta)*(eye.radius/ri)
    y = radius*np.sin(phi)
    c = np.broadcast_to(rgb('water'), y.shape+(3,)).copy()
    # The neutral charts are yawed about 25 degrees: finish the return to the
    # socket lining before the visible equator, not the UV equator.
    _lay(c, rgb('water_fold'), .54*_rise(y, .10, .77)*_rise(theta, 1.05, .66))
    front = (theta < .5*np.pi) & (radius <= 1.)
    c[front] = iris_colors(radius[front]*np.cos(phi[front]), y[front], rp/ri)
    return c


def fold_art(grid,rgb):
    """Split chart of the first inside roll. Ease to white before either seam."""
    u,v=grid
    c=np.broadcast_to(rgb('water'),u.shape+(3,)).copy()
    t=((u%0.5)-.02)/.23
    gate=_rise(t,0.,.1)*_rise(t,1.,.88)*_rise(v,.85,.07)
    _lay(c,rgb('water_fold'),.76*gate)
    return c


def skin_art(plan, grid, rgb, cast=None):
    """Draw on the front half of the actual loft, never on a hair patch."""
    rings, _ = loft(plan['design']['head_sections'], 144, subdivisions=3)
    rows = measure_sections(rings)
    u, v = np.broadcast_arrays(*grid)
    colours = np.broadcast_to(rgb('skin'), u.shape+(3,)).copy()
    y = rows[0, 0]+(v-.025)/.95*(rows[-1, 0]-rows[0, 0])
    # Underside: leave the jaw its own plane rather than ending in a flat
    # shelf against the neck. Latitudes tighten as they approach the chin.
    back = abs(u-.5)
    edge = .17+.044*_rise(y,-43.,-28.)+.036*_rise(-y,49.,57.)
    shade = _rise(back, edge, edge+.024)*_rise(y,-19.,-30.)
    _lay(colours, rgb('neck_shadow'), .87*shade)
    face = (back<.25) & (y>-49.) & (y<63.)
    if not np.any(face):
        return colours
    y = y[face]
    x = np.sin((u[face]-.5)*2.*np.pi)*np.interp(y, rows[:, 0], rows[:, 3]*.5)
    a = abs(x)
    c = 255.*colours[face]
    # Soft colour on the apples of the cheeks; only four short, angled taps.
    guard=plan['design'].get('paint_guard')
    if guard:
        hi,fade,lo=guard
        stable=_rise(y,lo-fade*.47,lo-fade-2.0)
    else:
        stable=1.
    d = np.hypot((a-39.)/14., (y+20.8-.12*(a-39.))/8.1)
    _lay(c, [255, 217, 216], stable*_rise(d, 1.12, .26))
    for dx, dy, size, lean in ((-4.5, -.70, 1.04, .32), (-2., -.32, 1.41, .41),
                               (.51, .11, 1.22, .42), (3.4, .43, .81, .51)):
        v0 = y+21.35-dy
        _lay(c, [203, 89, 98], .17*_nib(a-39.-dx-lean*v0, .128, .09)*_rise(abs(v0), size, .02))

    if cast is not None:
        # Warm reflected colour under the forelock, weaker along the cheeks.
        # Keep the entire moving sleeve free of stationary contact pigment:
        # the outermost ink row reaches Y=16.4 at rest. Otherwise the next
        # skin row stretches a coloured rectangle over the eye at full blink.
        free=_rise(a,57.,65.)
        high=_rise(y,16.6-6.*_rise(a,47.,60.),22.5)*.72
        if guard:
            high=_rise(y,hi+fade-.2,hi+fade+4.5)*.72
            free*=_rise(y,hi+fade-.8,hi+fade+3.)
        fade=_rise(y, -48., -38.)*_rise(y,63.,51.)*np.maximum(high,.23*free)
        _lay(c,[222,169,184],fade*cast(x,y))

    # Pen pressure follows inner -> outer corners even on the opposite eye.
    for record in plan['eyes'].values():
        eye, _, _, _ = unpack(record)
        inner, outer = eye.surface(eye.corners)
        t = np.clip((x-inner[0])/(outer[0]-inner[0]), 0., 1.)
        arch = 4.*t*(1.-t)
        high = 17.9+plan['design'].get('brow_lift',0.)+2.3*t+arch*(3.15+.45*t)+.26*eye.side
        pressure = (.55-.24*t)*arch**.54
        _lay(c, [40, 30, 42], _nib(y-high, pressure, .09)*_rise(arch, 0., .12))

    # Pilot's left, just outside the active rows of the blink field.
    spot=(49.6,20.7) if guard else (51.,16.)
    _lay(c, [84, 45, 59], _rise(np.hypot(x-spot[0], y+spot[1]), .58, .40))
    _lay(c, [255, 222, 217], _rise(np.hypot(x/4.7, (y+15.)/3.5), 1., .04))
    fit=plan['design'].get('calibration')
    tip = y-(fit['nose_y'] if fit else -15.5)
    _lay(c, [169, 73, 77], .56*_nib(x-.83+.30*tip, .205, .09)*_rise(abs(tip), .99, .20))
    # A single ink smile, weighted below the centre and released at each end.
    mx,my,mw=fit['mouth'] if fit else (-.27,-30.5,5.25)
    t = (x-mx)/mw
    height = my+(.34 if fit else .61)*t*t+.13*t
    weight = np.sqrt(np.maximum(0., 1.-abs(t)**3))
    _lay(c, [44, 24, 37], _nib(y-height, .427*weight, .088)*_rise(weight, .03, .36))
    _lay(c, [194, 92, 104], .27*_nib(y-my+1.65-.035*x*x, .112, .085)*_rise(a, 2.29, .32))
    colours[face] = c/255.
    return colours


def quill(t):
    """Pressure, tip lift and open paper along a medial-to-lateral stroke."""
    u=np.clip(t,0.,1.)
    grain=np.sqrt(4.*u*(1.-u))
    edge=(.09+1.40*grain**.63*(.70+.23*u+.22*np.cos((u-.28)*np.pi))+
          .16*np.exp(-((u-.071)/.065)**2)+.35*np.exp(-((u-.795)/.16)**2))
    direction=np.where(u<.691,.085,.107)
    wing=1.40*np.maximum(0.,1.-abs(u-.691)/direction)**1.6
    paper=(_rise(u,.081,.14)*_rise(u,.945,.82))**.52
    # A rounded inner stop and a shorter outer return, not two spikes.
    edge+=.31*np.exp(-((u-.033)/.056)**2)+.29*np.exp(-((u-.963)/.058)**2)
    return edge,wing,paper


def quill_ink(grid,rgb):
    # The top edge belongs to the first moving skin rows. Negative space
    # follows the taper and the tuft; it is not a metallic stripe.
    u,v=grid
    t=.5-.5*np.cos(2.*np.pi*u)
    d=(v-.04)*4./.92
    c=np.broadcast_to(rgb('skin'),t.shape+(3,)).copy()
    top=(u<=.5).astype(float)
    edge,wing,paper=quill(t)
    height=edge+wing
    travel=np.minimum(t/.042,(1.-t)/.035)
    cap=np.hypot(np.minimum(0.,travel-1.),(2.*d/edge-1.))
    rounded=np.where(travel<1.,_rise(cap,1.04,.958),1.)
    whole=_rise(d,height+.031,height-.031)
    ink=top*rounded*whole
    _lay(c,[.144,.076,.14],ink)
    axis=d-.54*edge
    _lay(c,[.59,.16,.232],ink*_rise(np.hypot((t-.069)/.060,axis/.425),1.04,.885))
    # A single flexible warm stroke with a tapered return. The outer line
    # is heavier on the bottom, vanishes at the tip and keeps the fin.
    valley=.53*edge+.035+.055*np.sin(8.*t)
    breadth=paper*np.maximum(.0,.5*edge-.245)
    bare=_rise(d,valley-breadth-.032,valley-breadth+.032)
    bare*=_rise(d,valley+breadth+.78*wing+.032,valley+breadth+.78*wing-.032)
    _lay(c,[1.,.992,.985],ink*bare*_rise(paper,0.,.12))
    # Release between the two low-pressure touches on the outer return.
    k=_rise(t,.26,.82)*_rise(t,.996,.946)
    lower=(.032+.125*k+.11*np.exp(-((t-.85)/.066)**2))
    _lay(c,[.488,.21,.33],(1.-top)*(.28+.57*k)*_rise(d,lower+.046,lower-.046))
    return c


def lash_art(grid,rgb,pen='quill'):
    """Pressure and the compass wing on a separate chart of the real lid surface.

    u follows arc samples around the whole aperture. One unit of d is a support
    row on the mesh. Do not assign this texture to a hovering card.
    """
    if pen=='quill':
        return quill_ink(grid,rgb)
    if pen!='compass':
        raise ValueError('Choose the quill or the original compass pen')
    u,v=grid
    t=.5-.5*np.cos(2.*np.pi*u)
    g=np.sqrt(np.maximum(0.,4.*t*(1.-t)))
    d=(v-.04)*4./.92
    c=np.broadcast_to(rgb('skin'),t.shape+(3,)).copy()
    # A broad pilot wing with a cut in the direction of travel. A tiny
    # coloured tang below it keeps the two corners from looking interchangeable.
    top=(u<=.5).astype(float)
    edge=(.18+1.57*g**.49*(.84+.34*t))
    notch=1.38*np.maximum(0.,1.-abs(t-.687-.034*d)/.080)
    height=edge+notch
    aa=.023
    _lay(c,rgb('line'),top*_rise(d,height+aa,height-aa))
    bright=_rise(t,.052,.082)*_rise(t,.938,.87)
    ribbon=_rise(d,.31,.35)*_rise(d,edge+notch*.73-.18,edge+notch*.73-.24)
    _lay(c,rgb('pearl'),top*bright*ribbon)
    cut=_rise(t,.735,.748)*_rise(t,.851,.842)*_rise(d,.45,.52)*_rise(d,edge-.2,edge-.26)
    _lay(c,rgb('accent'),top*cut)
    # The lower contour releases in the middle, rather than closing a black oval.
    low=.09+.14*_rise(t,.55,.90)
    _lay(c,[.68,.36,.42],(1-top)*(.35+.42*t)*_rise(d,low+.065,low-.065))
    tip=_rise(t,.85,.965)*_rise(t,1.,.98)
    _lay(c,rgb('rim'),(1-top)*tip*_rise(d,.39,.33))
    return c
