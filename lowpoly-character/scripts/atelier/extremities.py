"""Connected gloves. The stocking loft has an independent ankle and sole chart."""
import math

import numpy as np

from arm_plan import PALM, grasp_transform, mount_hand
from proportions import neutral, shape
from hand_form import WRIST as _WRIST, LEVELS, THUMB, digit_plan, digit_sections
from lowpoly import Shape, oval
from paint import _fade, _soft, _wash, rgb
from stocking import legs, _hose
from sleeve import cuff_shadow


def _band(s, a, b, lo, hi, seam, omit=()):
    """Join existing loops, leaving the requested thumb window unmeshed."""
    n = len(a)
    for j in range(n):
        if j not in omit:
            k = (j + 1) % n
            u, v = j / n, (j + 1) / n
            s.face((a[j], a[k], b[k], b[j]), 'stocking',
                   [(u, lo), (v, lo), (v, hi), (u, hi)])
    s.seams.append((a[seam], b[seam]))


def _digit(s,root,joints,radius,digit):
    """Connect a glove to the drawn elliptic sections, one eight-point ring at a time."""
    s.seams.extend(zip(root,root[1:]+root[:1]))
    seam=3 if digit==THUMB else 6
    levels=np.asarray(LEVELS)
    if digit==THUMB:
        levels[:3]=(.50,.65,.81)
    _,sections=digit_sections(joints,radius,digit,levels)
    if digit==THUMB:
        # The opening is oblique. Ease its first ring off the palm before
        # following the two exposed links; never weld the thumb to a finger.
        window=np.asarray([s.v[k] for k in root])
        sections[0]=.44*window+.56*sections[0]+[-.65,-.55,-.6]
        sections[1]=.12*window+.88*sections[1]
    a,previous=root,0.
    for level,loop in zip(levels,sections):
        b=s.add(loop)
        _band(s,a,b,previous,level/3.,seam)
        a,previous=b,level/3.
    s.tip(a,tuple(joints[-1]),'stocking',seam=seam)
    for face in s.uv[-8:]:
        face[0],face[1]=(face[0][0],previous),(face[1][0],previous)


def hands():
    """One continuous surface per hand; three vertices shared at each web."""
    s = Shape('Hands')
    palm = []
    start = 5
    for i, (z, x, y, w, d) in enumerate(_WRIST):
        contour = oval(20, x - w, x + w, y - d, y + d, z, 2.35)
        if i == start + 1:
            # Slot 18 is inside the thumb window; keep the index but no loose vertex.
            ids = s.add(contour[:18] + contour[19:])
            ids.insert(18, None)
        else:
            ids = s.add(contour)
        palm.append(ids)
    s.ladder(palm[0], 'stocking')
    for i, (a, b) in enumerate(zip(palm, palm[1:])):
        _band(s, a, b, -1, -1, 10, (17, 18) if i in (start, start + 1) else ())

    # The thumb grows through a 2x2 opening instead of intersecting the palm.
    thumb = [palm[start + i][j] for i, j in ((0, 18), (0, 19), (1, 19), (2, 19),
                                              (2, 18), (2, 17), (1, 17), (0, 17))]
    s.seams.extend((palm[start][i], palm[start][i + 1]) for i in range(10, 17))
    plan = digit_plan(_WRIST)
    _digit(s,thumb,plan.thumb,plan.thumb_radius,THUMB)

    # Five web lines, from the radial to the ulnar edge of the hand.
    webs = []
    for i, (x, y, z, h) in enumerate(plan.webs):
        edge = -1 if i == 0 else 1 if i == 4 else 0
        webs.append(s.add([(x - h, y - edge * .85, z - .12*h), (x, y + edge * .48, z + .9),
                           (x + h, y - edge * .85, z + .12*h)]))
    rim, underside = [webs[0][1], webs[0][2]], [webs[0][0]]
    for i, radius in enumerate(plan.radii):
        a, b = webs[i:i + 2]
        joints = plan.joints[i]
        base = joints[0]
        dorsal, inner = s.add([base + [r * radius, 0, 0] for r in (1.36, -1.31)])
        rim.extend((dorsal, b[2]))
        underside.extend((inner, b[0]))

        _digit(s, [a[1], a[2], dorsal, b[2], b[1], b[0], inner, a[0]],
               joints, radius, i)
    _band(s, palm[-1], rim + [webs[-1][1]] + underside[::-1], -1, -1, 10)
    s.v = mount_hand(s.v, _WRIST)
    return s.mirror()


def _glove(c, m, x, y, z, u, v):
    c[:] = rgb('#FFFCFA')
    # The lip rises to the outside. Cast a sloped shadow on the wrist, with
    # the same edge across the thumb root and the palm's separate UV island.
    cuff = cuff_shadow(x,y,z)
    # Recover palm-local coordinates after the rigid mounting rotation.
    # Only the cast of the sleeve belongs in the new standing coordinates.
    centres,rot=grasp_transform(_WRIST)
    points=shape(np.column_stack((np.abs(x),y,z)),'Hands')
    local=(points-PALM)@rot+centres[-1]
    ax,along,up=neutral(*local.T).T
    _wash(c, rgb('#CABDD0'), .72*_fade(cuff,-2.,2.2)+.18*_fade(along,-40.,-24.))
    _wash(c, rgb('#9D8DA9'), .49*_fade(cuff,3.,11.))
    thenar=along+43.-.7*(up-350.)-.03*(up-350.)**2
    _wash(c, rgb('#9F869D'), .77 * _soft(thenar, .64) * _soft(up - 349, 4) * _fade(ax, 114, 111))

    # Digit v follows the three arcs, independent of added support rings.
    # Keep the ink on the closing side of a bend and the lit plane unbroken.
    back, side = np.sin(math.tau * u), np.cos(math.tau * u)
    finger = _fade(v, .01, .15) * _fade(v, .99, .8)
    pocket = _soft(back, .46) * _fade(v, .61, .03)
    turn = v - .045 * side
    crease = (_soft(turn - 1/3, .014) + .28 * _soft(turn - 2/3, .013)) * _soft(back + 1, .19)
    shade = _fade(back - .28 * side + .18 * np.cos(3 * math.tau * v), -.3, -.71)
    _wash(c, rgb('#CDC1D4'), .78 * shade * finger)
    _wash(c, rgb('#795D70'), (.42 * pocket + .48 * crease) * finger)
    # A single soft reflected plane around the four outer knuckles. Keep
    # a short highlight over each rounded link rather than a white tube.
    _wash(c, rgb('#D3C4D7'), .37 * _soft(back - .29, .49) * finger)
    ridge = _soft(turn - .39, .09) + .7 * _soft(turn - .69, .10)
    catch = _soft(turn-.315,.028)*_soft(back-.73,.22)
    _wash(c,rgb('#ae91aa'),.35*catch*finger)
    _wash(c, rgb('#FFFFFF'), (.51 + .46 * ridge) * _fade(back, .44, .88) * finger)


PAINT = {'Hands': _glove, 'Legs': _hose}
