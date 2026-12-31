"""The straight fringe as one shallow arc, with tapered side apertures."""
import numpy as np

import hymme16 as H
from ruler14 import rise


def reshape(name, p):
    """Single post-registration field for both lock meshes and paper silhouettes."""
    p = np.asarray(p, dtype=float)
    if name != 'Bangs':
        return p.copy()
    x, y, z = np.moveaxis(H.reduce(p), -1, 0)
    u, side = np.abs(x), np.sign(x)
    # Bend the three interior seams together around the brow, not at the cut.
    centre = rise(u, 17., 8.) * rise(z, 785., 758.)
    dx = centre * (1.40*np.sin((x+8.)/4.5) + .73*rise(z, 745., 761.))
    dz = (.23 - .0034*u*u) * rise(u, 21., 17.) * rise(z, 763., 741.)
    # Keep each little point sharp but soften the transition into its shaft.
    root = rise(u, 17., 21.) * rise(u, 32., 27.) * rise(z, 768., 751.)
    tip = rise(z, 747., 741.)
    tilt = np.minimum(u, 23.) - 21.8
    inward = .14 + 1.12*rise(u, 22., 27.)
    dx -= side*root*((.78+.23*tilt)*tip + inward*(1.-tip))
    dx -= .55*side*rise(u, 15., 18.)*rise(u, 21., 19.)*rise(z, 769., 756.)*rise(z, 739.5, 748.)
    dz -= root*(.65-.22*tilt)*rise(z, 748., 741.)
    # Continue the diagonal into each temple; keep the raised eyelid exposed.
    wing = rise(u, 30., 34.) * rise(u, 51., 35.5) * rise(z, 751., 739.)
    wing *= rise(u-y, 76., 72.)  # Let the fine temple wisp clear the cheek lock.
    corner = rise(z, 744., 739.)
    dx += side*wing*(1.84+.42*side+.54*corner)
    dz -= wing*(2.18+.40*side+.62*corner)
    dz += 2.1*rise(u, 34., 42.)*rise(z, 745., 738.)
    dy = .019*x*dx*(1.-.18*wing-.35*root)
    return p + H.GAIN*np.stack([dx, dy, dz], axis=-1)
