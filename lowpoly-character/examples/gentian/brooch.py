"""Gentian's shoulder spray, button strip and short scalloped strand.

All parts live in the same orthographic drawing chart as the tailored body.
Only the frontal petal bounds and fastening stations come from the paper.
The shallow cups, calyx, stitch points and stand-off are construction choices.
"""
import numpy as np

from charbuild.patterns import Piece, sample, skin, tube
import bodice
import sleeves


def _group(name, elements, pen, tone='carbon'):
    """Keep a whole spray or strand editable without dozens of scene nodes."""
    vertices, faces, colors = [], [], []
    offset = 0
    for p, f, pigment in elements:
        vertices.append(p)
        faces.extend([[i + offset for i in cell] for cell in f])
        colors.extend([pigment] * len(f) if isinstance(pigment, str) else pigment)
        offset += len(p)
    return Piece(name, np.vstack(vertices), faces, colors, pen=pen, tone=tone)


def _roundel(x, v, d, radii, tones, n=10):
    """Small faceted beads. The cap toward decreasing profile u is the face."""
    t = np.arange(n) * (2*np.pi / n)
    phi = np.array([1.13, .50, -.13, -.77, -1.22])[:, None]
    rings = np.stack((np.cos(phi)*np.cos(t), np.cos(phi)*np.sin(t),
                      np.sin(phi)*np.ones_like(t)), -1)
    p, f = skin(rings*radii + [x, v, d])
    colors = [c for c in tones[:4] for _ in t]
    colors += [tones[0]]*n + [tones[4]]*n
    return p, f, colors


def _buttons(settings):
    # Five white flowers, then the much smaller silver terminal. The y profile
    # varies rapidly across the first pair, so each ring follows the jacket.
    row = settings['motif']['fastenings']
    a = np.arange(30) * (2*np.pi / 30) - np.pi/2
    lobe = .5 + .5*np.cos(5*(a + np.pi/2))
    flowers = []
    for (x, v, width, height), lift, tilt in zip(row[:-1], (3.95, 3.9, 4.4, 5., 4.85),
                                                (-.06, .09, -.08, .03, -.04)):
        axis = np.stack((np.cos(a+tilt), np.sin(a+tilt)),1)
        shape = axis * (.68 + .32*lobe[:,None])
        shape = (shape - shape.min(0))/np.ptp(shape, axis=0) - .5
        layers = []
        for radius, stand, fold in ((.53, -.25, 0.), (.89, .15, 0.),
                                    (1.04, .39, .06), (.96, .65, .12),
                                    (.61, .83, .17), (.24, .86, .04),
                                    (.158, .74, 0.)):
            # The five fluted tips rise above a round silver centre.
            disk = axis*.50 if radius < .3 else shape
            s, t = ([x,v] + disk*[width,height]*radius).T
            d = bodice.front_u(s,t) - (stand + fold*lobe)*lift
            layers.append(np.stack((s,t,d),1))
        p, f = skin(layers)
        n = len(a)
        lobes = ['pearl' if value > .03 else 'lace' for value in lobe]
        folds = ['white' if value > .55 else 'lace' for value in lobe]
        colors = ['metal']*n + ['silver']*n + ['lace']*n + lobes + folds
        colors += ['silver']*n + ['metal']*(2*n)
        flowers.append((p, f, colors))
    yield _group('Button.PearlFlowers', flowers, .39)
    x, v, w, h = row[-1]
    dash = _roundel(x, v, bodice.front_u(x, v)-1.84, (w/2, h/2, 2.3),
                    ('metal','silver','lace','pearl','white'))
    yield _group('Button.Drop', [dash], .31)


# Bead centres in the front chart, independent of the measured flower strip.
# The last loop turns over the shoulder and buries its end in the puff.
_BEADS = np.array([
    [285.4,210.7,1.21], [289.1,214.1,1.45], [293.4,217.4,1.62],
    [295.7,218.85,.84], [299.1,220.35,2.18], [303.6,222.,1.79],
    [307.6,223.35,2.22], [313.35,223.50,2.36], [318.3,221.7,2.23],
    [322.,218.5,1.98], [324.8,215.,1.88],
])


def _garment(x,v):
    lo, hi = bodice.body_bounds(v)
    cloth = np.where((lo <= x) & (x <= hi), bodice.front_u(x,v), np.nan)
    return np.fmin(cloth, sleeves.front_u(x,v))


def _strand():
    x, v, r = _BEADS.T
    bed = _garment(x,v)
    depth = bed - r - 1.08
    # The chord across the armhole must bridge the crease, not drop into it.
    depth[7:10] -= [1.15, 2.65, 2.]
    centres = np.stack((x,v,depth),1)
    start = [279.95, 207.9, bodice.front_u(279.95,207.9)-1.8]
    end = [[325.9,211.3,665.], [325.3,207.8,668.],
           [322.4,204.6,672.5], [318.,204.3,675.]]
    thread = np.vstack((start, centres, end))
    radii = [.63] + [.55]*len(centres) + [.89,1.08,1.05,.72]
    p, f = tube(thread, radii, sides=7, steps=2)
    yield Piece('Pearls.Thread.L',p,f,'lace',pen=.22)
    colors = ('metal','silver','lace','pearl','white')
    beads = [_roundel(s,t,d,(rad,rad,rad),colors) for (s,t,d),rad in zip(centres,r)]
    yield _group('Pearls.Drape.L', beads, .30)


def _support():
    # Soft shoulder arc. Outside the sleeve silhouette a petal can overhang
    # its root; do not pull its edge back to the sleeve's equator.
    rows = sleeves.puff_sections()['R']

    def depth(x,v):
        dome = np.interp(v,rows[:,0],rows[:,3])
        dome = np.minimum(dome,666.) + .010*np.minimum(x-222.,0.)**2
        left, _ = bodice.body_bounds(v)
        jacket = bodice.front_u(np.maximum(x,left+4.5),v)
        t = np.clip((x-218.)/21.,0.,1.)
        weight = t*t*(3.-2.*t)
        return (1.-weight)*dome + weight*jacket

    return depth


# Each row corresponds to one observed lobe in the paper: growth direction,
# relief, then the amount of hidden overlap restored at the narrow root.
# The eighth station is a pointed side leaf, so it is swept separately.
_CUPS = (
    (-.26,-1.,.55,1.13), (.18,-1.,1.17,1.04), (.78,-1.,.24,1.18),
    (1.,-.72,.39,1.15), (-.57,-1.,.44,1.28), (-.7,-1.,1.82,1.07),
    (-.1,-1.,2.12,1.08), None, (-.70,-1.,.71,1.13),
    (.58,-1.,1.75,1.17), (-.64,1.,2.58,1.05), (1.,.72,2.06,1.17),
    (.45,1.,1.25,1.17), (-1.,-.4,.55,1.02), (-.77,1.,.70,1.07),
    (.15,1.,1.90,1.31), (-.06,1.,1.47,1.09),
)

# Herbarium blue rather than white speculars. The light leaves have separate
# flank and vein swatches; all markings remain part of the physical mesh.
_INK = '#173B69'
_UNDER = '#1E5599'
_CUP = ('#338EF0','#3596F3','#308DEF','#3293F1')


def _petal(paper, index, seat):
    x, v, w, h = paper
    dx, dy, lift, overlap = _CUPS[index]
    n = 20
    a = np.arange(n)*(2*np.pi/n)
    # Tuck the root; a shallow notch keeps the free rim soft rather than
    # stamping a circular disk. The cup rolls slightly across its long axis.
    b = np.cos(a)
    notch = .205 if index in (6, 8, 10) else .11
    u = b - notch*np.maximum(b,0.)**28 + .095*np.sin(2*a+.87*index)
    t = np.sin(a)*(.91+.31*b)
    shape = np.stack((u*dx-t*dy, u*dy+t*dx),1)
    shape = (shape-shape.min(0))/np.ptp(shape,axis=0) - .5
    shape *= [w*overlap,h*overlap]
    nonuniform = .40*b + .16*t
    layers = []
    for scale, distance in ((.34,-.75),(.94,.53),(1.,1.64),(.915,2.02),(.79,2.40),(.37,2.74)):
        sx, sv = ([x,v] + shape*scale).T
        d = seat(sx,sv) - lift - distance - scale*nonuniform
        layers.append(np.stack((sx,sv,d),1))
    p,f = skin(layers)
    field = _CUP[index%len(_CUP)]
    # A narrow turned lip keeps the pen continuous between adjacent cups
    # even where a normal-offset silhouette lies inside the overlap.
    light = (shape[:,0]/w + .85*shape[:,1]/h)*2
    rim = ['#54A8F6' if k < -.84 else '#2B81CF' if k > .93 else field for k in light]
    colors = ['#2B71BC']*n + [_UNDER]*n + ['#184276']*n + rim + [field]*n
    colors += ['#2B71BC']*n + [field]*n
    return p,f,colors


# Pairs of points on opposite edges, from tucked base toward the tip.
# The three lower leaves should remain visible as a separate paler tier.
_LOWER = (
    [[207,229,209,231], [198,233,209,240], [193,240,202,246],
     [192.1,247.6,192.9,248.4]],
    [[212,233,213,233.2], [205,239,219,243], [201.6,250,217,254],
     [202.6,264,203.4,263.6]],
    [[229,228,231,227.6], [224,236,237,233], [221,246,241.3,242],
     [227,252,240.6,250], [240.9,256.8,241.7,256.2]],
)


def _leaf(edges, seat, side=False):
    left, right = np.split(sample(edges,2),2,axis=1)
    # Fold the roof onto a narrow raised vein. The section closes under
    # the edge, so the underside remains coloured when the piece turns.
    section = np.array([[-1.,0.],[-.64,-.84],[-.08,-1.24],[.08,-1.45],
                        [.65,-.81],[1.,0.],[.52,.91],[-.47,.8]])
    mid = (left+right)*.5
    half = (right-left)*.5
    # Ease the two ridge rails together before changing the crease colour.
    # A small residual width keeps the facets well formed up to the end.
    s = np.linspace(0.,1.,len(left))
    ridge = np.clip(abs(.5-s)*4.,.11,1.)
    rails = np.tile(section[:,0],(len(left),1))
    rails[:,2:4] *= ridge[:,None]
    xy = mid[:,None,:]+half[:,None,:]*rails[:,:,None]
    width = np.linalg.norm(half,axis=1)
    strength = np.minimum(width*.41,1.)
    d = seat(xy[:,:,0],xy[:,:,1]) - 1.13 + strength[:,None]*section[:,1]
    if side:
        d -= .95*(1.-s[:,None])
    p,f = skin(np.dstack((xy,d)))
    if side:
        paint = ['#2D86D8','#3795EE','#2466AC','#3A95EF','#338CDE']
    else:
        paint = ['#54A0E5','#5DACF0','#3980BC','#55A4E8','#448FD3']
    colors = []
    for i in range(len(left)-1):
        # The short crease dies away before the tip.
        front = paint.copy()
        if s[i] >= .48:
            front[2] = front[3]
        colors.extend(front+[_UNDER]*3)
    colors += [_UNDER]*16
    return p,f,colors


def _calyx(seat):
    # A thin, blue underside under the lobes; only its margins are exposed.
    # Two rings enter the puff. The spanning shoulder seam is never a decal.
    rim = np.array([[197,226],[207,215],[211,206],[218,201],[225,195],
                    [233,199],[241,202],[239,210],[247,219],[237,225],
                    [232,231],[218,241],[211,236],[205,237],[203,232]])
    # Two points per edge round the underside where it peeks above the sleeve.
    rim = np.stack((.78*rim+.22*np.roll(rim,1,axis=0),
                    .78*rim+.22*np.roll(rim,-1,axis=0)),1).reshape(-1,2)
    center = np.array([222,219])
    layers = []
    for scale, sink in ((.22,6.),(.52,3.6),(.85,1.7),(.93,-.5),(.57,-2.),(.18,-2.9)):
        x, v = (center + scale*(rim-center)).T
        # The folded side leaf sits above this backing, never below it.
        turn = np.clip((x-228.)*.26,0.,3.4)
        layers.append(np.stack((x,v,seat(x,v)+sink+turn),1))
    colors = ('#24588C','#275E9C','#245388',_UNDER,_UNDER,'#24588C',_UNDER)
    paint = [c for c in colors for _ in rim]
    return Piece('Brooch.Calyx.R',*skin(layers),paint,pen=.22,tone=_INK)


def _spray(paper):
    seat = _support()
    yield _calyx(seat)
    x, v, w, h = paper[7]
    # The right-folded leaf is measured relative to the eighth colour patch.
    wing = np.array([[-11.8,-2.1,-11.8,-1.1], [-2.8,-10.6,-1.8,9.7],
                     [4.9,-6.7,5.7,5.6], [11.3,.5,11.45,1.3]])
    wing *= [w/17.,h/18.]*2
    wing += [x,v]*2
    leaves = [_leaf(edges,seat) for edges in _LOWER]
    leaves.append(_leaf(wing,seat,side=True))
    yield _group('Brooch.VeinedLeaves.R',leaves,.56,_INK)
    cups = [_petal(row,i,seat) for i,row in enumerate(paper) if _CUPS[i] is not None]
    yield _group('Brooch.Hydrangea.R',cups,.36,_INK)
    pins = [_roundel(x,v,seat(x,v)-lift,(r,r,1.55),
                      ('lapis','cornflower','stream','water','#ADF6FF'),n=8)
            for x,v,r,lift in [(228.,216.,1.08,4.7),(218.8,230.2,.88,3.15)]]
    yield _group('Brooch.Centres.R',pins,.13,_INK)


def pieces(plan, data):
    """Fixed trims, seated on the same tailored surfaces as the body."""
    yield from _spray(data['paper']['petals'])
    yield from _buttons(data['paper'])
    yield from _strand()
