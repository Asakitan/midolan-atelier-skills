"""Kite's fitted sleeve and soft turned cuff in the full-figure drawing space."""
import numpy as np

from wardrobe import close


def _darts(angle, width):
    """Keep the six valley faces thin at their tips without extra overlay mesh."""
    step = np.pi/24.
    d = (angle/step-1.5) % 8.-4.
    return angle+np.where(abs(d) < .6, step*d*(width-1.), 0.)


def _coat(shoulder, elbow, seam, angle):
    """Cloth sections relative to the arm, not to its projected visible strip."""
    # Fraction along a joint segment, centre correction (XZ), half spans,
    # seam tilt and gather. A negative fraction extends into the shoulder.
    head = [
        (-.116, -6.0,  1.8,  2.8,  3.5, 0., 0.),
        (-.100, -4.2,  1.2,  8.5,  9.8, 0., 0.),
        (-.072, -2.0,   .3, 10.2, 13.6, 0., 0.),
        (-.034, -1.6,  -.2, 11.8, 15.7, 0., 0.),
        ( .034,  -.5, -1.8, 11.0, 16.9, 0., 0.),
        ( .205,   .1, -2.1, 10.3, 16.8, 0., 0.),
        ( .325,  1.1, -1.7,  9.9, 17.2, 0., 0.),
        ( .419,   .8, -1.3, 10.6, 18.0, 0., 0.),
        ( .590,  -.6,   .1, 12.9, 19.2, 0., 0.),
        ( .718, -1.7,   .6, 15.3, 20.3, 0., 0.),
        ( .846, -1.1,   .6, 16.6, 21.5, 0., 0.),
        ( .946, -1.0,   .2, 17.7, 22.4, 0., .10),
        (1.000,  -.5,   .2, 18.1, 23.0, 0., .23),
    ]
    forearm = [
        (.085, -.2,  .5, 18.2, 23.7, 0., .20),
        (.16,  -.3,  .4, 18.7, 24.6, 0., .09),
        (.36,  -.1,  .3, 19.1, 26.1, 0., 0.),
        (.55,   .1,  .4, 19.7, 27.5, 0., 0.),
        (.73,   .3,  .2, 20.1, 28.9, .08, .15),
        (.83,   .7,-1.2, 20.0, 28.4, .30, .44),
        (.89,   .5,-1.6, 19.3, 27.1, .55, .78),
        (.94,   .2, -.9, 18.5, 25.6, .75, .98),
        (.98,   .0,  .0, 16.6, 22.6, .93, .49),
        (1.,    .0,  .0, 16.0, 21.7, 1., 0.),
    ]
    for start, end, rows in ((shoulder, elbow, head), (elbow, seam, forearm)):
        for t, dx, dz, width, depth, pitch, tuck in rows:
            cx, v, cz = start+t*(end-start)
            # Lower gathers widen below a dart, narrowing again into the binding.
            a0 = angle
            if start is elbow:
                width0 = np.interp(t, [.55, .73, .83, .94, 1.], [1., .08, .65, .98, .28])
                a0 = _darts(angle, width0)
            x, z = np.cos(a0), np.sin(a0)
            a = (abs(x)**2.12+abs(z)**2.12)**(-1./2.12)
            pleat = np.sin(6.*a0+.4) + .2*np.sin(4.*a0)
            a *= 1.+.038*tuck*pleat
            y = v-pitch*(5.1*x+4.5*z)
            yield np.column_stack([cx+dx+width*x*a, 135.-y, cz+dz+depth*z*a])


def _bell(seam, wrist, lip, angle, t, turn=0.):
    """Sweep a cuff from the exact shared seam, then turn its edge back inside."""
    angle = _darts(angle, np.interp(t, [0., .109, .42, .88, 1.], [.28, .075, .70, 1.54, 1.40]))
    x, z = np.cos(angle), np.sin(angle)
    h = seam[1]+t*(lip[1]-seam[1])
    u = np.array([seam, wrist, lip])
    cx, cz = [np.interp(h, u[:, 1], u[:, axis]) for axis in (0, 2)]
    # Leave room inside for a palm. On the skirt side, draw in the rear
    # quadrant, rather than narrowing the entire bell or moving the wrist.
    b = t*(1.21-.21*t)
    width = 16.+b*np.where(x > 0., 18.7, 8.7)
    depth = 21.7+b*np.where(z > 0., 16.8, 19.9)
    shape = 2.12-.12*t
    r = (abs(x/width)**shape + abs(z/depth)**shape)**(-1./shape)
    inward = np.maximum(0., -.79*x-.613*z)
    r -= b*inward**4*(r-23.6)
    # Broad folds and shorter darts share a phase with the sewn-facing panels.
    fold = .74*np.sin(6.*angle+.4)+.26*np.cos(9.*angle-.3)
    r *= 1.+t*(.065*fold-.024*np.cos(3.*angle))
    r -= turn
    lift = 9.6*np.maximum(x, 0.)**4+1.6*z*z
    hem = lip[1]-lift+1.25*fold
    v = (1.-t)*(seam[1]-5.1*x-4.5*z)+t*hem
    return np.column_stack([cx+r*x, 135.-v, cz+r*z])


def arms(figure):
    """A closed shell per arm; cuff, lining and dark upper sleeve share edges."""
    shoulder, elbow, wrist, seam, lip = (
        np.asarray(figure['joint'][key], dtype=float)
        for key in ('shoulder', 'elbow', 'wrist', 'seam', 'lip'))
    sides = 48
    angle = np.arange(sides)*(2.*np.pi/sides)
    rings = list(_coat(shoulder, elbow, seam, angle))
    # Tailored inset below the arm, no specular ramps. The folds are carried
    # by the shell; only a few narrow sewn faces change colour.
    paints = []
    cell = angle+np.pi/sides
    for i in range(len(rings)-1):
        panel = np.full(sides, 'jacket', dtype='<U12')
        panel[np.cos(cell+.48) < -.62] = 'deep'
        panel[np.cos(cell-.52) > .77] = 'midnight'
        if i >= len(rings)-6:
            panel[np.sin(6.*cell+.4) < -.91] = 'deep'
        if i == len(rings)-2:
            panel[:] = 'collar'
        paints.extend(panel.tolist())

    def add(t, turn, paint):
        rings.append(_bell(seam, wrist, lip, angle, t, turn))
        paints.extend(np.broadcast_to(paint, (sides,)).tolist())

    # A dark binding with a single gold inlay; it belongs to the cloth,
    # not to the hand. No floating strips or coincident colour overlays.
    add(.045, .0, 'midnight')
    add(.077, .0, 'accent')
    add(.109, .0, 'jacket')
    shade = np.where(np.sin(6.*cell+.4) < -.91, 'linen', 'white')
    for t in (.18, .32, .47, .61, .76, .88, .95):
        add(t, .0, shade)
    add(.967, .0, 'linen')
    add(.991, .0, 'white')
    add(1., .18, 'linen')
    add(1., 1.15, 'sock_fold')
    for t in (.967, .88, .76, .61, .47, .32):
        add(t, 1.15, 'linen' if t > .85 else 'sock_fold')
    # The inner stay ends just before the glove, not at the outer hem.
    # Keep a dark return under the wrist when seen from a low viewpoint.
    v = wrist[1]-4.5
    x, _, z = seam+(wrist-seam)*((v-seam[1])/(wrist[1]-seam[1]))
    rings.append(np.column_stack([x+12.*np.cos(angle), np.full(sides, 135.-v),
                                  z+14.*np.sin(angle)]))
    paints.extend(['collar']*sides)
    paints.extend(['jacket', 'deep']*sides)
    vertices, faces = close(np.array(rings))
    for sign, key in ((1., 'L'), (-1., 'R')):
        mesh = vertices*np.array([sign, 1., 1.])
        winding = faces if sign > 0 else [[row[0], *row[:0:-1]] for row in faces]
        yield 'Flight sleeve.'+key, 'Base', paints.copy(), (mesh, winding)
