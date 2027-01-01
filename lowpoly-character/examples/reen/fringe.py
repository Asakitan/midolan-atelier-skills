"""Reen | forked forelock and two flying, pale points in the drawing chart.

The high glints, central curl and double point share vertices with the
black canopy. Their paths can leave the forehead but never the hair. The
shorter diagonal lock actually peels off over the temple. Both are solids.
"""
import numpy as np

from charbuild.patterns import Piece, sample
from charfit.gates import Axes, front_depth
from charfit.corrective import ease


def comb_relief(points,design):
    """Keep a shared forehead curve; tuck the two movable ends independently.

    On this sheet, columns 1–3 give the front tip, the oblique flower and
    the profile wing. Constrain the hidden return against the skin first.
    Move both sides of the ribbon together to retain strand thickness.
    """
    axes=Axes(**design['axes'])
    n=len(points)//2
    x,y,_=axes.solid(points[:n]).T
    back=axes.solid(points[n:])[:,2]
    D=axes.spacing
    inside=ease((.52*D-y)/(.36*D))*ease((.595*D-abs(x))/(.37*D))
    temple=ease((.18*D-y)/(.10*D))*ease((abs(x)-.76*D)/(.075*D))
    w,lat=np.array(design['skull'])[:,[1,0]].T
    covered=((inside+temple)>0.)&(abs(x)<np.interp(y,lat,w))
    room=np.maximum(0.,back-.028*D)
    room[covered]=np.maximum(0.,room[covered]-front_depth(design['skull'],x[covered],y[covered]))
    motion=.88*room*inside+np.minimum(room,.071*D)*temple
    new=points.copy()
    new[:n,2]+=motion
    new[n:,2]+=motion
    left=ease((-x-.02*D)/(.13*D))*ease((.61*D-abs(x))/(.26*D))*ease((.28*D-y)/(.25*D))
    shift=np.tile(left,2)
    new[:,1]-=shift*.034*D
    new[:,0]+=shift*.036*D
    return new


class _Comb:
    """Grow ruled panels from existing row *indices*, then turn the rim."""

    def __init__(self):
        self.rows = []
        self.faces = []
        self.paint = []
        self.n = 0

    def card(self, controls, colors, seam=None, count=4, *, ridge=None):
        # Native stations: v, return depth, then alternating u and side u.
        # Equal subdivision per *lane* lets one tip branch into several
        # without a duplicate seam or an unrelated root under the parting.
        a = np.asarray(controls, float)
        rows = sample(a, 3, along=a[:, 0])
        last = seam
        for v, thick, *pairs in rows[int(seam is not None):]:
            x, s = np.reshape(pairs, (-1, 2)).T
            u, d = sample(np.c_[x, s], count, along=x).T
            if ridge is not None:
                # Roll a crest just to the inside of the short flick.
                # The light patch then reads in profile without a white
                # sliver at the extreme silhouette.
                j = ridge * count
                lift = np.interp(v, [116., 132., 168., 178.], [0., 1., 1., 0.])
                peak = np.interp(v, [116., 124., 132., 140., 148., 154., 162.,
                                     168., 173., 178.],
                                    [895.5, 887.4, 882., 878.2, 874.8, 872.9,
                                     871., 870.9, 871.5, 873.6])
                aim = d[j] + 3.1
                crest = np.array([aim, .46*aim+.54*peak, peak,
                                  .67*peak+.33*d[j+4]])
                d[j:j+4] += lift * (crest - d[j:j+4])
            line = np.c_[u, np.full_like(u, v), d, np.full_like(u, thick)]
            row = np.arange(self.n, self.n + len(line))
            self.n += len(line)
            self.rows.append(line)
            if last is not None:
                # Chart normal of the visible skin is toward decreasing d.
                self.faces.extend(np.c_[last[:-1], row[:-1], row[1:], last[1:]].tolist())
                lanes = ['hair' if v <= 99.7 or (c == 'g' and v <= 104.2) else
                         'streak' if c in 'pg' else 'hair' for c in colors]
                self.paint.extend(np.repeat(lanes, count).tolist())
            last = row
        return last

    def close(self, name, width, inside, rim, design=None):
        lines = np.vstack(self.rows)
        points = lines[:, :3]
        n = self.n
        # The chart is one-to-one on each branch. Translation to the
        # return skin preserves its taper rather than blunting the points.
        back = points.copy()
        back[:, 2] += lines[:, 3]
        if design is not None:
            axis, table = design['axes'], np.asarray(design['skull'])
            x = points[:, 0] - axis['u0']
            y = axis['v0'] - points[:, 1]
            on = ((np.abs(x) < np.interp(y, table[:, 0], table[:, 1])) &
                  (y >= table[0, 0]) & (y <= table[-1, 0]))
            # Thin the return at the bright trailing edge. Move the face
            # of the curl only where its return would become paper-thin.
            limit = axis['side_u0'] - front_depth(table, x[on], y[on]) - 1.
            back[on, 2] = np.minimum(limit, back[on, 2])
            points[on, 2] = np.minimum(points[on, 2], back[on, 2] - 1.35)
        front = np.asarray(self.faces)
        ends = {}
        for q in self.faces:
            for i, j in zip(q, q[1:] + q[:1]):
                if (j, i) in ends:
                    del ends[j, i]
                else:
                    ends[i, j] = None
        turn = [[j, i, i+n, j+n] for i, j in ends]
        sides = self.faces + (front[:, ::-1] + n).tolist() + turn
        paint = self.paint + [inside]*len(front) + [rim]*len(turn)
        nib = np.clip(.18 + .35 * lines[:, 3], .26 if design else .72, 1.)
        nib *= np.interp(points[:, 1], [99., 116., 163., 188.], [.42, .68, .97, 1.])
        return Piece(name, np.vstack((points, back)), sides, paint, width,
                     'hair_ink', np.tile(nib, 2), joint='Head')


def _fringe(design):
    # Across each row: cap return, glint, side, central dark/pale/dark,
    # side, glint, cap return. The wing roots and arc ends are asymmetric.
    # Where the side drawing differs, the master's eye openings take
    # priority. The inferred depth tucks the top edge into the dark part.
    top = [
        (97.8, 3.2, 221.,930., 227.,926., 227.2,925.9, 231.,925., 235.7,924.5, 236.,924.5, 240.,925., 245.,926., 245.3,926.1, 254.,930.),
        (99.7, 4.8, 219.,925., 227.5,917., 227.7,916.9, 232.,915., 235.6,914., 236.,914., 240.3,914.5, 244.8,916.7, 245.,916.8, 256.,925.),
        (102.6, 5., 215.,921., 222.5,915., 233.9,910.2, 234.7,910.1, 235.5,910., 235.9,910., 238.8,910.7, 239.5,911.1, 252.,915.5, 259.,921.),
        (104.2, 5., 212.,920., 220.,913., 229.,909., 232.7,907.8, 235.3,907.5, 235.6,907.5, 242.,909., 244.5,910., 255.,914., 263.,920.),
        (108., 5., 205.,918., 215.7,910., 222.,907., 227.8,904., 232.,904., 234.1,905., 248.5,905., 253.5,907., 260.,910., 270.,918.),
        (116., 5., 195.,918., 207.6,904., 211.,901.9, 221.2,895.6, 225.8,897., 231.6,897.9, 254.,896.8, 265.4,901.3, 268.1,902.7, 280.,918.),
        (124., 5.2, 188.,919., 201.6,898.7, 203.7,897.2, 215.,889.4, 221.1,890., 230.1,891.7, 258.,892.75, 272.3,897.4, 274.2,898.8, 287.,919.),
        (132., 4.7, 183.,919., 197.2,897., 198.6,895.7, 212.6,883.3, 217.7,884.1, 229.6,887., 261.,889.65, 277.1,895.7, 278.7,897.1, 292.,919.),
        (140., 4.3, 180.9,920., 194.1,897., 195.6,895.7, 211.5,879.5, 215.5,880.3, 230.1,886.3, 263.,889.6, 280.6,896., 282.,897.3, 295.,920.),
        (148., 4., 179.,920., 191.9,900.2, 193.1,899., 210.3,875.6, 216.4,877., 231.9,885.5, 264.6,890.8, 282.7,899., 284.,900.2, 297.,920.),
        (153., 3.8, 178.,920., 190.9,903., 192.,901.8, 209.5,874., 218.,876.5, 233.6,885.1, 265.4,891.1, 283.5,901.8, 284.7,903., 298.,920.)]
    f = _Comb()
    edge = f.card(top, 'bpbbgbbpb', ridge=3)
    def start(i, j):
        return (*top[-1][:2], *top[-1][2+2*i:4+2*j])
    f.card([
        start(0, 3),
        (160., 3.6, 177.,921., 189.9,906.4, 191.,905.2, 208.,891.),
        (169., 3.5, 176.6,924., 189.9,909., 191.,907.8, 204.8,897.),
        (177., 3.2, 177.5,925., 190.6,910.5, 191.5,909.4, 201.5,904.5),
        (183., 2.8, 180.,926., 191.4,912., 192.2,911., 198.8,910.4),
        (188., 2., 185.,925., 192.5,914., 193.1,913., 196.7,913.),
        (192., 1.3, 191.4,924., 193.8,918., 194.,917.7, 195.,916.),
        (193., .7, 193.9,921., 194.1,920., 194.2,919.8, 194.55,919.)],
        'bpb', edge[:13])
    f.card([
        start(6, 9),
        (160., 3.6, 267.,895.5, 284.6,905.2, 285.7,906.4, 299.,921.),
        (169., 3.5, 270.3,901., 284.8,908., 285.8,909.3, 300.,924.),
        (177., 3.2, 274.3,907.7, 284.2,910.4, 285.3,911.7, 299.,925.),
        (183., 2.8, 277.4,912.2, 283.2,912., 284.1,913.2, 296.,926.),
        (188., 2., 279.5,915.2, 281.9,914.5, 282.8,915.6, 291.,926.),
        (191., 1., 280.7,917., 281.3,918., 281.8,918.5, 285.,925.),
        (192.2, .6, 281.1,919., 281.4,919.7, 281.5,920., 281.7,921.2)],
        'bpb', edge[24:])
    # Let the temple and inner part pull apart above each eye. The two
    # little spurs on the inner edge are shorter than the wine lash.
    middle = [
        start(3, 6),
        (158., 3.9, 209.4,872., 220.4,876.6, 235.7,885.5, 264.2,891.4),
        (162., 3.8, 210.9,871.5, 222.8,877.2, 237.8,885.8, 263.,892.2),
        (164., 3.8, 210.4,871.3, 223.9,878.4, 238.65,886.3, 264.3,893.2),
        (166.8, 3.6, 208.8,871.2, 225.9,880., 239.82,887., 266.6,894.4),
        (167.4, 3.6, 212.1,871.3, 226.35,880.5, 240.12,887.2, 260.7,892.7),
        (170., 3.5, 213.5,871.5, 228.25,881.9, 241.6,888.2, 259.2,892.5),
        (176., 3.1, 218.1,872.6, 234.8,885., 245.75,889.9, 255.5,892.9),
        (179., 2.7, 220.55,873.5, 239.5,886.9, 248.1,891.3, 253.4,893.3),
        (181.35, 2.4, 222.75,874.2, 243.65,888.2, 250.1,892.7, 250.5,893.3)]
    ends = f.card(middle, 'bpb', edge[12:25], ridge=0)
    # Stop on the white of the L eye, just short of the pink contour.
    crest = (182.45, 2.1, 223.9,874.85, 246.8,889.8, 251.3,893.5)
    edge = f.card([middle[-1][:-2], crest], 'bp', ends[:9])
    f.card([(*crest[:2], *crest[4:]),
            (183.6, 1.25, 250.2,892.1, 252.55,894.35),
            (184.6, .32, 253.5,895.41, 253.68,895.56)],
           'p', edge[4:])

    # Split at the upward notch. The points are not equal in length:
    # one almost kisses the R flower and the other cuts down past it.
    foot = (191.65, 1.9, 225.9,883.2, 246.35,891.9)
    fork = f.card([crest[:-2], (184.7, 2.3, 226.2,876.55, 247.52,890.1),
                   (187.6, 2.45, 228.4,879.5, 245.2,890.9),
                   foot], 'b', edge[:5])
    f.card([(*foot[:4], 235.35,885.7),
            (193.4, 1.1, 225.1,885.1, 229.7,886.5),
            (194.95, .25, 224.45,888., 224.68,888.15)],
           'b', fork[:3], 2)
    f.card([(*foot[:2], 235.35,885.7, *foot[4:]),
            (195., 1.3, 242.1,889., 247.75,893.1),
            (198.5, .3, 248.8,894.7, 249.,894.85)],
           'b', fork[2:], 2)
    return f.close('Fringe.Part', .48, 'jet', 'hair', design)


def _flick():
    # A second, short streak crosses the thin temple glint. Its outer
    # point swings back toward the temple but remains in front of the
    # longer cheek panel. The back carries its own cool half-tone.
    curl = _Comb()
    curl.card([
        (123.6, 1.15, 215.55,891.6, 215.95,891.35),
        (128., 1.1, 214.,884.55, 215.2,884.55),
        (136., 1.65, 210.4,878.6, 213.9,876.8),
        (144., 1.8, 205.9,876.1, 212.6,874.4),
        (152., 1.7, 200.9,877.5, 210.3,871.95),
        (160., 2.7, 195.5,885., 207.6,874.8),
        (167., 3., 189.8,891., 204.1,881.2),
        (173., 2.8, 183.1,898., 199.3,888.5),
        (179., 2.4, 175.9,905.4, 192.9,897.5),
        (183., 1.7, 170.7,909.3, 184.1,904.4),
        (185.5, .95, 167.,911.5, 175.4,909.),
        (187., .3, 165.35,913.1, 165.55,913.05)], 'p')
    return curl.close('Flick.Temple.R', .42, 'fold', 'silver')


def pieces(plan, data):
    """One head-bound parting and its overlapping, independent flick."""
    lock = _fringe(plan['design'])
    lock.points = comb_relief(lock.points, plan['design'])
    yield lock
    yield _flick()
