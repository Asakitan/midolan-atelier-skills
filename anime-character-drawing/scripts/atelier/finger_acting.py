"""Finger phrasing for the 120-frame, 30 Hz sheet. No mesh or rig dependencies.

The arm score supplies the underlying grip and lift. These overlapping beats
change timing, not joint limits: finger_rig.controls still owns opposition,
the V opening plane and each phalanx's flexion.
"""
from math import sin, tau


def _ease(f, a, b):
    t = min(1., max(0., (f-a)/(b-a)))
    return t*t*t*(10. + t*(6.*t-15.))


def _hold(f, a, b, c, d):
    return _ease(f, a, b) * _ease(f, d, c)


def _rest(name, f, side, curls):
    # The ulnar pair drapes first, the thumb last. Slightly lead the loaded
    # hand on the step; otherwise let the fingers trail the chest by a beat.
    result = []
    for x, lag, reach in zip(curls, (5, 4, 2, 0, -2), (.05, .045, .08, .11, .14)):
        t = f - lag - (2 if side == 'R' else 0)
        breath = _hold(t, 3, 47, 51, 113)
        if name == 'Step':
            breath += (.56 if side == 'R' else .29)*_hold(t, 31, 52, 59, 82)
        # Ease through the small negative lobe of the side-to-side sway
        # without introducing a snap where extension reaches neutral.
        u = max(0., .79*x + .31*reach*breath)
        result.append(u*u/(u+.006))
    return tuple(result)


def _wave(f, curls, spread):
    open_hand = _hold(f, 19, 41, 83, 106)
    swing = _hold(f, 34, 45, 77, 91)
    phase = tau*(f-40.)/22.  # wrist beat; the fingers trail its reversal
    fan = .45*spread + open_hand*(.535 - .049*swing*sin(phase-.47))
    result = []
    # Index leads the unfurl. Little finger starts folding back first.
    for i, lag in enumerate((2, 0, 1, 3, 5)):
        lift = _hold(f, 6, 17, 20+lag, 35+lag)
        lower = _hold(f, 86-lag, 97-lag, 98, 114+lag)
        ripple = .5 + .5*sin(phase - tau*(1.+.65*lag)/22.)
        flex = (.15, .17, .21, .25, .29)[i]
        loose = (.021, .033, .043, .057, .079)[i]
        grip = flex*(lift + .89*lower) + open_hand*loose*(.29 + .71*ripple*swing)
        result.append(.28*curls[i] + .72*grip)
    return tuple(result), fan


def _peace(f, curls, spread):
    # Fold from the outside in. The thumb crosses only after the outer pair
    # has tucked; on release it clears the returning index first.
    squeeze = _hold(f, 29, 45, 49, 66)
    settle = _hold(f, 62, 79, 82, 94)
    thumb = .56*_hold(f, 11, 38, 84, 113) + .21*_hold(f, 33, 49, 82, 101)
    thumb += .028*squeeze - .019*settle
    ring = .921*_hold(f, 8, 32, 88, 114) + .05*squeeze + .023*settle
    little = .955*_hold(f, 6, 29, 90, 117) + .038*squeeze + .028*settle

    # Middle springs up four frames before index. A small yielding catch
    # follows extension, rather than a second lift or a rigid held V.
    def spring(lag, strength):
        tuck = _hold(f, 9, 26, 27+lag, 41+lag)
        catch = _hold(f, 41+lag, 48+lag, 49+lag, 60+lag)
        release = _hold(f, 88-lag, 101-lag, 101, 117-lag)
        return strength*(tuck + .68*release) + .024*catch + .012*settle

    target = (thumb, spring(4, .46), spring(0, .54), ring, little)
    grip = tuple(.10*x + .90*y for x, y in zip(curls, target))
    fan = .52*spread + .48*_hold(f, 28, 45, 84, 104) - .023*settle
    return grip, fan


def gesture(name, f, side, curls, spread):
    """Return ((thumb, index, middle, ring, little), fan), normalised 0..1."""
    curls = tuple(map(float, curls))
    spread = float(spread)
    if name == 'Wave' and side == 'R':
        return _wave(f, curls, spread)
    if name == 'Peace' and side == 'L':
        return _peace(f, curls, spread)
    return _rest(name, f, side, curls), spread
