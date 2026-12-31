"""I00 / I04: swept darts, three folded returns, and a soft white stay."""
import numpy as np

from placket_fit16 import _pivots


PAPER, FOLD, CAST, INK, STUD = np.array([[251, 251, 251], [239, 237, 240],
    [217, 214, 220], [21, 20, 25], [13, 13, 16]], float) / 255.
# Start, pull, and release on four sewn meridians; a rising sleeve and
# a larger side arc must not tug the two darts towards the wrong rail.
PULLS = ((34.,.38,12.92,12.06,12.94,13.44), (16.,.39,10.82,10.52,10.31,10.22),
         (30.,.31,12.65,12.29,11.92,11.47), (16.,.32,13.86,13.61,14.11,14.27))
TUCKS = (((.04,9.45), (.48,6.85), (.87,10.18)),
         ((.07,10.15), (.51,11.03), (.93,10.76)),
         ((.04,31.8), (.59,28.82), (.88,30.4)),
         ((.08,31.8), (.53,33.54), (.97,34.3)),
         ((.07,52.6), (.46,49.8), (.7,52.7)),
         ((.10,53.3), (.62,54.16), (.97,53.71)))
RELIEF = ((.09,3.0,.47,-.53), (.03,15.5,.54,.75),
          (.07,23.4,.43,-.58), (.05,37.9,.66,.83), (.06,44.5,.55,.73))


def chart(name):
    """Local (u,v,piece) in tailor._placket order; no unwrap seam dependence."""
    if name != 'Placket':
        return None
    u, v = np.meshgrid([0., .23, .55, .84, 1.], [0., .19, .45, .70, .92, 1.])
    groups = [np.column_stack((u.ravel(), v.ravel(), np.full(u.size, i)))
              for i in range(6)] * 2
    a, t = np.meshgrid([-7.4, -6.4, 0., 6.4, 7.4], np.linspace(0., 1., 19))
    band = np.column_stack((a.ravel(), t.ravel(), np.full(a.size, 6)))
    studs = np.broadcast_to([0., 0., 7.], (4*5*16, 3))
    return np.vstack([*groups, band, studs])


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _mix(a, b, w):
    return a + (b-a)*w[:, None]


def joins(z):
    """Continue the top rail and the first free lip under the cape."""
    h = np.clip(z-635.94, -.64, 4.)
    return 5.95-.025*(z-637.), 15.58-1.54*h+.39*h*h


def linen_edge(z):
    """Return seam, in sewn meridians. Roll just behind the front tangent."""
    # Around the armhole take in the back first, not the broad white front.
    # Keep the concealed shoulder socket fixed and ease out again at the stay.
    return 19.05+1.40*_rise(z, 604., 578.)-5.20*_rise(z, 618., 640.)


def _seats(band, p):
    """A narrow cast on each local tangent, not a highlight on the disc."""
    x = p[:, 0]
    for centre, tangent, _ in _pivots():
        t = (p-centre)@tangent
        # The little flat shoe stays at the foot of the real stud when
        # a grazing angle exposes it. Keep one colour, never a metal ring.
        cast = _rise(np.hypot((x-.06)/3.12, (t+.20)/2.72), 1.09, .92)
        seat = _rise(np.hypot(x/2.86, t/2.45), 1.06, .94)
        band = _mix(band, CAST, .59*cast)
        band = _mix(band, STUD, seat)
    return band


def _blouse(base, p, j):
    x, z = np.abs(p[:, 0]), p[:, 2]
    # Carry white through the profile, right up to the hidden sleeve seat.
    edge = linen_edge(z)
    shoulder = 642.3-5.2*np.sin(5.*np.arcsin(np.minimum(1., x/59.5)))**2
    turn = _rise(j-.04*(z-604.), 14.4, 15.65)
    low = _rise(z-.013*(x-8.)**2, 585., 582.)
    cloth = _mix(base, FOLD, np.maximum(.49*turn, .27*low))
    cast = _rise(z-shoulder, -5.6, -3.7)
    under = _rise(x+.007*(z-609.)**2, 23., 21.)*_rise(j, 12., 8.)
    cloth = _mix(cloth, CAST, np.maximum(.26*cast, .17*under))
    # The raised panel stops a few units before the cape. Keep these
    # two short stitches on the supporting shirt, including in profile.
    rail, lip = joins(z)
    a = _rise(abs(x-rail), .79, .41)*_rise(z, 636.1, 636.85)
    b = _rise(abs(x-lip), .77, .36)*_rise(z, 635.32, 635.95)
    cloth = _mix(cloth, INK, np.maximum(a, b)*_rise(z, 645., 642.)*_rise(j, 9., 7.))
    # The four darts ride the actual cloth columns, not a fixed X.
    side = (p[:,0] > 0.).astype(int)
    h = z-578.
    for k in range(2):
        run, width, a, b, c, d = np.asarray(PULLS)[2*side+k].T
        t = np.clip(h/run, 0., 1.)
        centre = (1.-t)**3*a+3.*(1.-t)*t*((1.-t)*b+t*c)+t**3*d
        pressure = _rise(h, -3., .7)*_rise(t, 1., .40)
        half = width*(.16+.34*pressure)
        stroke = _rise(abs(j-centre), half+.047, half-.047)
        cloth = _mix(cloth, INK, .88*np.sqrt(pressure)*stroke)
    cloth = _stitch(cloth, p, _rise(j, 16.8, 15.))
    back = _mix(STUD, INK, .18+.42*_rise(j-edge, 0., 2.8))
    return _mix(cloth, back, _rise(j-edge, -.11, .15))


def outer(h):
    """One long free curve, not six detached oval lips."""
    t = np.clip(h/58., 0., 1.)
    lobe = np.cos(np.pi*h/21.04)**2*_rise(h, 0., 7.)
    return 15.58+.57*t+1.65*np.sin(np.pi*t)+.85*lobe


def stay(x):
    return 580.20-.00317*x*x


def _stitch(cloth, p, gate=1.):
    # surface16 has already inverted waist16.level. This one unbroken bow
    # crosses the supporting shirt, the trim and the vertical rail.
    x = abs(p[:,0])
    line = _rise(abs(p[:,2]-stay(x)), .50, .17)*_rise(x, 32., 26.)
    return _mix(cloth, INK, .86*line*gate)


def _bend(u, h, a, b, c, width):
    """Two ink segments with pressure peaking at the crease."""
    def segment(i,j,start):
        x, y = 10.*(u-i[0]), h-i[1]
        dx, dy = 10.*(j[0]-i[0]), j[1]-i[1]
        t = np.clip((x*dx+y*dy)/(dx*dx+dy*dy), 0., 1.)
        pressure = _rise(t if start else 1.-t, 0., .86)
        half = width*(.24+.26*pressure)
        d = np.hypot(x-t*dx, y-t*dy)
        return _rise(d, half+.11, half-.11)*(.63+.37*pressure)
    return np.maximum(segment(a,b,True), segment(b,c,False))


def _ruffles(base, p):
    # Work in a single swept plane across the six sewn leaves. Let each
    # pair read as one gathering: three staggered open triangles, not scales.
    h = 636.-p[:,2]
    x = abs(p[:,0])
    rim = outer(h)
    u = (x-6.05)/(rim-6.05)
    nib = _rise(abs(x-rim), .73, .40)
    side = np.sign(p[:,0])
    for k, (a,b,c) in enumerate(TUCKS):
        stroke = _bend(u,h,a,(b[0], b[1]+.16*side),c,.98 if k%2==0 else .87)
        nib = np.maximum(nib,stroke)
    for start, mark, reach, pitch in RELIEF:
        stroke = _bend(u,h,(start, mark-.8*pitch), (.29, mark+.2*pitch),
                       (reach, mark+3.25*pitch), .79)
        nib = np.maximum(nib, stroke)
    cloth = _mix(base, FOLD, .49*_rise(u,.25,.09))
    return _mix(cloth, INK, nib)


def shade(name, rgb, p, n, *fields):
    """Art-directed sRGB applied after the v015 standing wash."""
    if name not in ('Torso', 'Placket'):
        return rgb.copy()
    # Preserve a small, neutral value signal; discard the old violet glints.
    base = PAPER - .030*np.minimum(.32, 1.-rgb.mean(axis=1, keepdims=True))
    if name == 'Torso':
        out = _blouse(base, p, fields[0])
    else:
        u, v, code = fields
        piece = np.rint(code).astype(int)
        out = np.broadcast_to(STUD, base.shape).copy()
        leaf = piece < 6
        out[leaf] = _ruffles(base[leaf], p[leaf])
        rail = piece == 6
        a = np.abs(u[rail])
        band = _mix(base[rail], CAST, _rise(a, 6.42, 6.92))
        line = _rise(abs(a-6.22), .84, .53)
        # Carry the top stitch across the turned part of the band.
        tip = _rise(v[rail], .016, .005)*_rise(a, 6.05, 6.34)
        out[rail] = _mix(_seats(band, p[rail]), INK, np.maximum(line, tip))
        out = _stitch(out, p, piece < 7)
    return out.astype(rgb.dtype, copy=False)
