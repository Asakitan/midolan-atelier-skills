"""Glove planes and curved crease washes on the existing standing-hand atlas."""
import numpy as np


def _ease(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _soft(x, width):
    return np.exp(-np.square(x/width))


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _silk(t, side, back, end, thumb):
    """A crease turns under the cloth; the opposite side catches a short light."""
    palm = _ease(-back, .03, .86)
    crown = _ease(back, .04, .8)
    # Break the long, straight highlight between bends. Roll it across the
    # pad, away from the crease, rather than putting dots on the fingertips.
    arc = t - .085*side + .038*side*side
    turn = np.cos(2.*np.pi*arc)
    tone = .04+.21*palm+.29*_ease(side+.21*turn, .12, .80)
    tone += .16*_soft(side+.68+.15*turn, .31)*crown
    tone -= .11*palm*_soft(side+.27, .62)*_ease(turn, .66, -.77)
    for knot, pressure in ((1., 0. if thumb else 1.), (2., .64)):
        bend = arc-knot
        tone += pressure*(
            .31*palm*_soft(bend, .06)*_soft(side-.13, .61)
            + .155*crown*_soft(bend+.055, .125)*_soft(side-.27, .47)
            - .107*crown*_soft(bend-.12, .18)*_soft(side+.09, .66))
    cap = _ease(t, 2.34, 2.96)
    return tone*(1.-cap) + cap*(.14+.17*side-.085*end)


def _finger(p, n, chain, i):
    """Register strokes by each link's stations and its rotating cross section."""
    axis = _unit(chain[-1]-chain[0])
    t = np.interp(p @ axis, chain @ axis, np.arange(4.))
    j = np.minimum(t.astype(int), 2)
    u = (t-j)[:, None]
    centre = chain[j]*(1.-u) + chain[j+1]*u
    direction = _unit(chain[[1, 2, 3, 3]]-chain[[0, 0, 1, 2]])
    tangent = _unit(direction[j]*(1.-u)+direction[j+1]*u)
    seed = [.76, -.65, 0.] if i == 0 else [1., 0., 0.]
    across = _unit(np.cross(tangent, seed))
    back = np.cross(across, tangent)
    side, crown, end = ((n*d).sum(1) for d in (across, back, tangent))
    # Blend across the web instead of assigning it to whichever ray is nearer.
    radius = (.61, .47, .48, .44, .40)[i]
    reach = np.linalg.norm(p-centre, axis=1)/radius
    weight = _ease(reach, 1.65, 1.06)*_ease(t, .54 if not i else 0., 1.13 if not i else .42)
    return weight, _silk(t, side, crown, end, i == 0)


def shade(rgb, points, normals, axes):
    """Use the positive-X thumb-to-little joint chains, not the bounds of a UV tile."""
    axes = np.asarray(axes)
    roots = axes[1:, 0]
    origin = roots.mean(axis=0)
    span = roots[-1]-roots[0]
    pitch = np.linalg.norm(span)/3.
    down = _unit((axes[1:, 1]-roots).mean(axis=0))
    back = _unit(np.cross(down, span))
    frame = np.column_stack((back, np.cross(back, down), down))

    # Both hands share an ink frame: dorsal, toward the little finger, distal.
    side = np.where(points[:, 0] < 0., -1., 1.)
    p, n = points.copy(), normals.copy()
    p[:, 0] *= side
    n[:, 0] *= side
    p, n = (p-origin) @ frame / pitch, n @ frame
    x, y, z = p.T
    dorsal, outer, distal = n.T
    joints = (axes-origin) @ frame / pitch
    palm = _ease(-dorsal, .05, .86)
    backlight = _ease(dorsal, .03, .8)

    # Shape the thumb cushion and the little-finger heel around a common
    # hollow. Repaint the oblique palm fold as a turning plane, not a slash.
    saddle = joints[0, 1]
    t = z-saddle[2]
    edge = y-.49*saddle[1]+.27*t+.17*t*t
    pads = _soft(y+.96+.16*t, .54)+.71*_soft(y-1.31+.16*z, .53)
    bed = .09+.14*_ease(outer, .06, .9)+.12*_ease(distal, .04, .74)
    bed += palm*(.31*_soft(y-.13, 1.01)*_soft(z+1.12-.28*y, .79)
                 +.30*_soft(edge, .31)*_soft(t-.71, .73)-.18*pads*_soft(z+1.5, 1.24))
    bed += backlight*(.145*_ease(y+.31*z, -.32, 1.16)
                      -.14*_soft(y+.67+.19*z, 1.14)*_soft(z+1.24, .9))

    # Fan out the metacarpals and drop a tapered pocket between each pair.
    # The hidden segment behind each web ends at a different knuckle height.
    pocket = np.zeros_like(z)
    pigment, cover = np.zeros_like(z), np.zeros_like(z)
    for i, chain in enumerate(joints):
        near = ((p >= chain.min(0)-1.1) & (p <= chain.max(0)+1.1)).all(axis=1)
        weight, ink = _finger(p[near], n[near], chain, i)
        pigment[near] += weight*ink
        cover[near] += weight
        if i:
            a = chain[0]
            v = z-a[2]
            u = y-a[1]-.14*a[1]*v
            arch = v + (.62, .72, .79, .74)[i-1] + .41*u*u
            bed += backlight*(.17*_soft(u-.32, .31)*_soft(arch-.13, .53)
                              -.16*_soft(u+.14, .395)*_soft(arch, .52))
            bed -= .13*palm*_soft(u, .36)*_soft(v+.31+.42*u*u, .29)
        if i > 1:
            a, b = .5*(chain[:2]+joints[i-1, :2])
            w = _ease(z, a[2], b[2])
            dx = x-a[0]-w*(b[0]-a[0])
            dy = y-a[1]-w*(b[1]-a[1])
            pocket += .50*_soft(dy, .18)*_soft(dx, .58)*_soft(z-a[2]-.17, .84)

    cast = _ease(z-.17*y-.12*x+.09*y*y, -1.02, -2.96)
    bed += cast*(.49+.15*outer-bed*.47)
    tone = bed*np.maximum(1.-cover, 0.) + pigment/np.maximum(cover, 1.) + pocket
    linen = [255., 253., 252.] - np.clip(tone, 0., .80)[:, None]*[82., 101., 72.]
    opacity = (.74+.15*palm)*_ease(z, -7.6, -3.2)
    return rgb + (linen/255.-rgb)*opacity[:, None]
