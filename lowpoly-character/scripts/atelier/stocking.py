"""Continuous hosiery. Coordinates in the neutral sheet, +y back and +z up."""
import math

import numpy as np

import foot_form
import stature
from lowpoly import Shape, oval
from paint import _fade, _soft, _wash, rgb
from foot_plan import ANKLE_CUT, VIEW_CUT, ROLLS, _CALF, _TURN, _CROWNS, _TUCKS, _turn, _wrap


def legs():
    """A single manifold per leg. Param = transverse position and roll."""
    s = Shape('Legs')
    params = []

    def face(*indices):
        s.face(indices, 'stocking', [params[i] for i in indices])

    def section(previous, xyz, q, roll, foot=False):
        row = s.add(zip(*xyz))
        params.extend(zip(q, roll))
        if not previous:
            s.ladder(row, 'stocking')
            return row
        n = len(previous)
        step = len(row) // n
        for j, a in enumerate(previous):
            b = previous[(j + 1) % n]
            c, d = row[step * j], row[step * ((j + 1) % n)]
            if step == 1:
                face(a, b, d, c)
            else:
                # Local 2:1 refinement instead of carrying the tip density
                # up both legs. Every vertex is shared, including the seams.
                mid = row[step * j + 1]
                face(a, b, mid)
                face(a, mid, c)
                face(b, d, mid)
        for j in ((-n // 4, n // 4) if foot else (-n // 4,)):
            s.seams.append((previous[j], row[step * j]))
        return row

    def axes(n):
        a = np.arange(n) * (math.tau / n)
        return np.sin(a), np.cos(a)

    row = None
    q, d = axes(24)
    for height, left, right, front, back in _CALF:
        x, y, z = np.array(oval(24, left, right, front, back, height), float).T

        row = section(row, (x, y, z), q, d)

    # The ankle cut separates the two foot islands from the calf in the
    # atlas. The geometry stays welded across the entire circumference.
    s.seams.extend(zip(row, row[1:] + row[:1]))
    for front, high, back, low in _TURN:
        q, d = axes(48 if front <= -13 else 24)
        row = section(row, _turn(front, high, back, low, q, d), q, d, True)
    q, d = axes(96)
    # Shorter rolls at the two shoulders keep the closing strip round
    # instead of converging to a crease at each end.
    turn = 1 - .105 * _fade(np.abs(q), .89, 1.)
    for angle in np.radians(ROLLS):
        row = section(row, _wrap(q, d, angle * turn), q, d * np.cos(angle * turn), True)

    # Close the last few degrees with transverse quads and a triangle at
    # each end, not a pinched fan. Cut just under the rolled leading edge.
    side = len(row) // 4
    for j in range(-side, side):
        a, b = row[j], row[j + 1]
        c, d = row[2 * side - j - 1], row[2 * side - j]
        face(*dict.fromkeys((a, b, c, d)))
        s.seams.append((c, d))
    s.v = foot_form.fit(s.v, np.asarray(params)[:, 0], stature.shape, ANKLE_CUT)
    return s.mirror()


def _hose(c, m, x, y, z, u, v):
    """Model-space pigment. Keep the fibre highlights continuous across cuts."""
    c[:] = rgb('#F9F2F5')
    hem = 184 + .012 * (np.abs(x) - 32) ** 2
    _wash(c, rgb('#C8B4C7'), .79 * _fade(z - hem, -5, 16) + .43 * _fade(v, .77, -.48))
    _wash(c, rgb('#FFFDFB'), .73 * _soft(u - .34, .34) * _fade(v, .08, .84))
    _wash(c, rgb('#FFFFFF'), .57 * _soft(u - .28 + .04 * _soft(z - 135, 34), .042)
          * _soft(z - 122, 54) * _fade(v, .6, .92))
    fold = z - .23 * (y - 11) - .008 * (y - 11) ** 2
    span = _soft(y - 10, 12) * _fade(u, -.4, .9)
    _wash(c, rgb('#AC8CA8'), .31 * span * (_soft(fold - 53, 1.2) + .51 * _soft(fold - 48, 1.6)))
    _wash(c, rgb('#FFFDFC'), .49 * span * _soft(fold - 54.6, .89))

    bottom = _fade(z, 13, 2) * _fade(v, .42, -.21)
    _wash(c, rgb('#C5A8BA'), bottom * (.64 + .28 * _soft(y + 8, 18)))
    _wash(c, rgb('#FFF5ED'), .54 * bottom * _soft(np.abs(u) - .79, .16))
    hollow = u + .4 + .022 * y - .00084 * y * y
    _wash(c, rgb('#997389'), bottom * (.23 * _soft(hollow, .18) * _soft(y, 12)
          + .52 * _soft(hollow, .018) * _soft(y + 9, 8)))
    _wash(c, rgb('#FFF9F3'), bottom * (.23 * _soft(hollow + .07, .039) * _soft(y + 6, 11)
          + .47 * _soft(u + .67 + .016 * y, .034) * _soft(y, 10)))

    # Soft yarn tension travels obliquely through the arch. Two small
    # return strokes, with different lengths, disappear before the heel.
    fold = y - 7.1 + 4.4 * u + 2.5 * u * u
    stretch = bottom * _soft(u + .29, .46) * _fade(u, -.97, -.69)
    _wash(c, rgb('#A47F95'), .18 * stretch * _soft(fold, .54))
    _wash(c, rgb('#FFF9FA'), stretch * (.36 * _soft(fold - .75, .36)
          + .18 * _soft(fold - 2.9 - .8*u, .71)))
    rim = _soft(u + .815 + .003 * (y + 12), .067) * _soft(y + 18, 19)
    _wash(c, rgb('#FFF9F9'), bottom * .47 * rim)

    # Follow the turn of the fabric under the leading edge. Pressure is
    # strongest underneath, and fades out well before the back of the ball.
    wrap = v / np.sqrt(np.maximum(.15, 1 - u * u))
    arc = y + 32.1 - 3.1 * u - 2 * u * u
    cloth = _fade(arc, .8, -2)
    group = bottom * _soft(u + .11, .64)
    _wash(c, rgb('#9E798D'), .29 * group * _soft(arc, 1.27))
    _wash(c, rgb('#FFF7F0'), group * (.33 * _soft(arc - 1.1, .32) + .12 * _soft(arc - 2.3, .24)))
    _wash(c, rgb('#F4D7DF'), .59 * cloth * _soft(wrap, .76))
    for p, w, weight in _CROWNS:
        swell = _soft((u - p + .03 * wrap) / w, .83)
        _wash(c, rgb('#FFEEF0'), .83 * weight * cloth * swell * _soft(wrap + .25, .66))
    for p, w, weight in _TUCKS:
        line = (u - p + (.046 - .05 * p) * wrap + .067 * wrap ** 2) / w
        soft = _soft(line, 1.16) * _soft(wrap + .41, .37)
        stroke = _soft(line, .29) * _soft(wrap - .04, .30)
        _wash(c, rgb('#8F6D7E'), weight * cloth * (.46 * soft + .48 * stroke))
        # A short tapered tuck on the leading turn, never a dark line
        # from the top of the foot all the way through to the underside.
        pressure = _soft(wrap - .23 + .11*p, .22 + .08*weight)
        _wash(c, rgb('#5D414E'), .63 * weight * cloth * pressure * _soft(line, .127))
        _wash(c, rgb('#FFFDF8'), .71 * weight * cloth * _soft(line + .76, .28) * _soft(wrap + .24, .38))
    pull = wrap - .27 + .08 * u - .063 * u ** 2
    _wash(c, rgb('#FFFEFA'), cloth * (.71 * _soft(pull, .11) * _soft(u + .36, .68)
          + .81 * _soft(pull - .15, .036) * _soft(u - .4, .44)
          + .69 * _soft(pull + .39 + .15 * u, .051) * _soft(u + .55, .28)))
    # The binding wraps onto the medial side and ends before the arch.
    _wash(c, rgb('#FFFAF5'), .61 * cloth * _soft(wrap + .56 + .29*u, .045)
          * _soft(u + .51, .36))


PAINT = {'Legs': _hose}
