"""Standing-space tailoring after refit14; X lateral, Y back, Z up (2 mm).

The same point maps are used by the drawing pens and by the woven surfaces.
No vertex numbering, camera condition or reassignment of the original UVs.
"""
import numpy as np


def _ease(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def cape(points):
    """Lift the linen wings and tie together; let the yoke drape over the chest."""
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    a = np.abs(x)
    centre = _ease(a, 42., 17.)
    # The white stand opens into a shallow V at the throat, not a horizontal
    # cuff. A common deformation preserves the registration of the two lips.
    front = _ease(-y, 16., 33.)
    stand = .95 + 4.85*_ease(a, .3, 11.)
    lift = centre*_ease(z, 642., 666.)*(stand + (10.25-stand)*front)
    # The stand follows the chest, the nape counter-rotates in a run.
    # Release the sides and back above the shoulder without widening the bow.
    release = centre*_ease(z, 668., 677.)*_ease(y, -16., -3.)
    tuck = .147*centre*_ease(z, 646., 663.) - .054*release

    # Locate the leading scallops by azimuth. Lift the seam and slacken its
    # middle independently; leave the sleeve socket and posterior arc alone.
    angle = np.arctan2(x/59.5, (.78-y)/43.3)
    radius = np.hypot(x/59.5, (.78-y)/43.3)
    lip = _ease(z, 655., 644.)*_ease(-y, 12., 30.)*_ease(radius, 1.12, 1.015)
    wave = np.sin(5.*angle)**2
    fall = (1.22-2.38*wave-.52*centre)*lip
    # Seat the cloth against the rising chest without flattening its turned hem.
    seat = 3.12*_ease(a, 47., 21.)*_ease(-y, 25., 40.)*_ease(z, 658., 646.)
    return np.stack([x*(1.-tuck), y+seat+1.19*release*_ease(y, 1., 13.), z+lift+fall], -1)


def reshape(name, points):
    """Remap one or many standing points without touching the input."""
    if name in ('Collar', 'Jabot'):
        return cape(points)
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    if name == 'Neck':
        # Narrowest above the collar, widening into the jaw and the shoulder.
        # The slim frontal silhouette still has depth when the head turns.
        throat = _ease(z, 662., 683.5)*_ease(z, 714., 685.)
        x = x*(1.-.285*throat)
        y = 1.+(y-1.)*(1.-.145*throat) + .55*throat
    elif name in ('Torso', 'Placket'):
        # The placket follows the very same displacement field as the blouse.
        # Protect the belt, peak of the profile, buttons and underarm seam.
        arc = _ease(z, 620., 638.)*_ease(z, 639., 661.)
        y = y-1.14*arc*_ease(np.abs(x), 43., 23.)*_ease(-y, 12., 31.)
    return np.stack([x, y, z], -1)


def shade(name, rgb, points, normals):
    """Absolute sRGB neck wash: replaces, rather than stacks with, neck_dye14."""
    if name != 'Neck':
        return rgb
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    ny = np.asarray(normals)[..., 1]
    jaw = 691.07 + .030*x*x + .14*np.maximum(y, 0.)
    turn = _ease(.36*ny+.14*y/16., -.5, .5)
    # A broad, shallow reflected gradient with a narrower curved cast under
    # the chin. Cool the nape but keep the front warm against the white stand.
    w = .11 + .17*turn + .15*_ease(z, 682., 691.)
    w += .34*_ease(z-jaw, -4.5, .8) + .10*_ease(z-.3*y, 693., 705.)
    paper = np.array([255., 246., 243.])
    rose = np.array([224., 178., 184.])
    return ((paper + w[..., None]*(rose-paper))/255.).astype(np.float32)
