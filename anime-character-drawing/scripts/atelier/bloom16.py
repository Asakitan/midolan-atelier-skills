"""The broad Hymme silhouette after fall16 and before the common head fit."""
import numpy as np
from ruler14 import rise


def reshape(name, points):
    p = np.asarray(points, dtype=float)
    q = p.copy()
    if name not in ('HairBack', 'HairShell'):
        return q
    x, y, z = np.moveaxis(p, -1, 0)
    u, side = np.abs(x), np.sign(x)
    # A single fan in both layers. Carry the lower width through the bend
    # rather than splaying only the points. The parting and crown are fixed.
    fan = rise(z, 668., 555.)*rise(z, 277., 341.)*rise(u, 16., 113.)
    width = 28.+20.*rise(z, 459., 374.)
    # Press out the lining fold before the outer layer. This keeps both
    # possible diagonals of the broad inner quads clear in the running pose.
    ease = rise(u, 138., 93.)*rise(z, 591., 505.)*rise(z, 361., 453.)
    curl = rise(u, 126., 52.)*rise(z, 410., 345.)
    q[..., 0] += (side-.14)*width*fan*(1.+.34*ease)*(1.-.52*curl)
    tip = rise(z, 402., 348.)*rise(z, 276., 319.)*rise(u, 39., 85.)*rise(y, 121., 74.)
    q[..., 0] -= side*11.*tip
    # The higher curl drops just below the bodice; the second bank releases
    # below the cuff. Keep the centre points above the hem.
    wing = rise(z, 646., 574.)*rise(z, 472., 556.)
    bell = rise(z, 489., 407.)*rise(z, 305., 372.)
    q[..., 2] -= (14.*wing + 18.*bell)*rise(u, 38., 125.)*rise(y, 40., 93.)
    low = rise(z, 411., 360.)*rise(z, 286., 348.)*rise(u, 43., 92.)*rise(y, 32., 77.)
    q[..., 2] -= (7.+6.*rise(y, 162., 113.))*low
    q[..., 1] += 4.*rise(z, 466., 394.)*rise(z, 298., 353.)*rise(u, 52., 89.)*rise(y, 140., 88.)
    return q
