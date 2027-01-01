"""Reen: a closed opaque stocking from the concealed join to two floor contacts.

Front u, downward v, and nose-left profile u in the standing chart. One
station family, not a different foot or a lateral rescale for each view.
"""
import numpy as np

from charbuild.patterns import Piece, lathe, sample, skin


# v, front min/max for R then L, profile anterior/posterior. The first two
# rings mark a hidden join. The coat hides the side until v761:
# the common depth guideline comes from the centre of the two exposed
# outlines in the front and turned drawings, d = d_eye + (u_turn - u_eye
# - cos(yaw)*(u_front-x0)) / -sin(yaw). The thickness is designed to meet
# the visible calf, not a measurement of a limb beneath the outer coat.
_UPPER = [
    # Free prior between the skirt waist and the upper visible section.
    # The joint sits in a dark structural yoke, not at a free edge in space.
    (426., 196.5, 233.5, 241.5, 278.5, 906.0, 953.0),
    (445., 192.5, 235.2, 239.8, 282.5, 903.4, 957.5),
    (486., 184.0, 234.5, 240.5, 291.1, 901.0, 956.0),
    (540., 179.5, 231.0, 243.9, 295.6, 903.2, 953.3),
    (595., 181.2, 227.5, 247.4, 294.1, 905.4, 952.4),
    (616., 183.4, 226.6, 248.2, 291.6, 904.7, 949.3),
    (639., 186.1, 226.2, 248.6, 288.5, 904.5, 947.3),
    (656., 189.1, 226.3, 248.7, 285.9, 907.9, 949.0),
    (681., 192.4, 226.5, 248.8, 283.0, 912.8, 950.8),
    (698., 193.3, 226.6, 249.0, 281.8, 917.5, 953.5),
    (712., 192.0, 225.6, 250.1, 282.5, 921.0, 957.5),
    (729., 189.5, 223.1, 252.4, 284.9, 925.8, 964.0),
    (745., 186.6, 221.3, 253.6, 287.9, 930.3, 970.7),
    (762., 183.9, 220.5, 253.8, 290.5, 933.5, 976.5),
]

# Intervening bends of the cloth between the standing chart's lower rows.
_BENDS = [
    (961., 197.6, 227.9, 246.5, 277.3, 927.4, 974.6),
    (966., 196.9, 229.5, 244.9, 277.8, 919.9, 975.7),
    (978., 195.7, 232.8, 241.3, 278.8, 899.1, 976.7),
    (984., 196.4, 233.0, 241.2, 278.1, 891.2, 975.4),
    (985.5,197.0, 232.5, 241.6, 277.6, 890.55,974.7),
]


def _sections(sheet):
    def read(view):
        return sheet[view]['body']['sections']['leg_sections']

    depth = {v:(s0,s1) for v,s0,s1 in read('side')}
    rows = _UPPER + [(v,*pair,*depth[v]) for v,*pair in read('front')] + _BENDS
    rows = np.array(sorted(rows),float)
    # Preserve the measured rows. Insert a half-step only where a straight
    # segment would miss a curved guide by more than a tenth of a unit.
    dense = sample(rows, 2, along=rows[:,0])
    keep = np.ones(len(dense), bool)
    chord = .5*(rows[:-1]+rows[1:])
    keep[1::2] = np.max(np.abs(dense[1::2]-chord), axis=1) > .10
    return dense[keep]


# Sixteen intervals down one edge, front to back. Radii transition through
# a broad forepart, a softer medial hollow, and a narrower rounded heel.
# Drift is towards the other foot; no individual features under the cloth.
_WIDTH = np.array([0.,.263,.518,.75,.915,.985,.998,.963,.877,
                   .79,.727,.712,.68,.585,.407,.214,0.])
_DRIFT = np.array([.068,.065,.057,.047,.034,.019,.007,-.020,-.09,
                  -.176,-.25,-.279,-.291,-.297,-.296,-.292,-.29])


def _sole(depth_fraction, floor, centre, offset):
    # The drawn sole slightly overlaps the ruled ground. Roll both
    # ends onto the same physical support, without lowering the ankle.
    # Each rail advances into a transverse contact strip. Its paired
    # opposite rail has the same v and profile u, including in the arch.
    q = depth_fraction

    def track(front, back):
        return (890.55 + (974.7-890.55)*q +
                (front-890.55)*(1.-q)**3 + (back-974.7)*q**3)

    z = track(897.3, 967.3)
    bridge = np.clip((z-921.0)/34.0, 0., 1.)
    rise = 2.25*np.sin(np.pi*bridge)**2
    # Distance above the floor, projected limits and width retained.
    for gap, front, back, press in [
        (4.35, 890.45, 974.00, .968),
        (3.25, 890.95, 973.00, .920),
        (2.23, 891.94, 971.84, .842),
        (1.36, 893.33, 970.42, .744),
        ( .48, 897.30, 967.30, .56),
        ( .00, 897.30, 967.30, .56)]:
        t = 1.-gap/(floor-985.5)
        y = floor-gap - rise*t*t*(3.-2.*t)
        if gap <= .48:
            # Keep a little thickness on the first arch segment, then
            # let the contact line taper into the external outline.
            y = floor - np.maximum(gap, rise + gap*.15)
        yield np.stack([centre+press*offset, y, track(front,back)],-1)


def _stocking(rows, side, floor):
    sign = 1 if side=='R' else -1
    col = 1 if side=='R' else 3
    n = 2*(len(_WIDTH)-1)
    i = np.arange(n)
    h = np.minimum(i,n-i)
    a = 2*np.pi*i/n
    q = (1.-np.cos(a))*.5
    rim = _WIDTH[h] * np.sign(np.sin(a))
    drift = _DRIFT[h]*sign

    rings = []
    for row in rows:
        v,l,r,f,b = row[[0,col,col+1,5,6]]
        t = np.clip((v-923.)/55.,0.,1.)
        t = t*t*(3.-2.*t)
        # Change section, not scale, as the opening turns into the foot.
        # Normalise the two supports jointly: the heel can remain over
        # the ankle while the forepart draws in on the standing sheet.
        shape = (1.-t)*np.sin(a) + t*(rim+drift)
        scale = (r-l)/np.ptp(shape)
        cx = l - scale*shape.min()
        x = cx + scale*shape
        z = f + (b-f)*q
        rings.append(np.stack([x, np.full(n,v), z],-1))

    rings.extend(_sole(q,floor,cx+scale*drift,scale*rim))
    p,faces = skin(rings)
    # Replace only the terminal fan: a radial fan through its
    # centroid would fill the arch and spoil the two true support areas.
    rev = faces[-n][0] != len(p)-1
    base = len(p)-2-n
    faces = faces[:-n]
    p = p[:-1]
    for j in range(n//2):
        rail = (j, j+1, (-j-1)%n, (-j)%n)
        strip = list(dict.fromkeys(base+k for k in rail))
        faces.append(strip[::-1] if rev else strip)

    # Keep the front largely flat. A single cool half-tone turns away
    # at the rear of the leg and rolls underneath, with no cuff or seam.
    centres = .5*(q+np.roll(q,-1))
    rear = np.where(centres > .72,'#DED9E6','stocking')
    # At a flat contact, an outward hull would have to extend below the
    # floor. Carry its width inward on the final tangent bevel instead.
    colors = rear.tolist()*(len(rings)-2)
    colors.extend(['#494057']*n)
    colors.extend(['fold']*n + ['#DED9E6']*(n//2))
    pressure = np.clip((floor-p[:,1])/.67,0.,1.)
    return Piece('Leg.'+side,p,faces,colors,pen=.63,tone='carbon',pressure=pressure)


def pieces(plan, data):
    """Two continuous stockings sharing the physical side view and floor."""
    seat=lathe([(371.,202.,273.,897.,960.),(388.,199.,276.,894.,964.),
                (413.,193.,282.,891.,968.),(438.,191.,284.,896.,963.),
                (454.,196.,279.,902.,958.)], steps=2)
    yield Piece('Garment.Yoke',*seat,'shale')
    rows = _sections(data['sheet'])
    for side in ('R','L'):
        yield _stocking(rows,side,float(plan['design']['floor']))
