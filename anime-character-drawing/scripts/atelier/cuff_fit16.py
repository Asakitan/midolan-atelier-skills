"""A little-finger allowance in the neutral cuff, before carriage16.drop."""
import numpy as np

from ruler14 import rise


def reshape(name, points):
    """Raise one rear valley and its own facing, leaving the common seam fixed."""
    q = np.array(points, dtype=float, copy=True)
    if name not in ('Sleeves', 'Cuffs'):
        return q
    x, y, z = np.moveaxis(q, -1, 0)
    # Elliptic azimuth about the sewn mouth. The forearm turns after this cut.
    a = np.arctan2((np.abs(x)-111.)/28., -(y+29.49)/38.8)
    rear = rise(np.cos(a+2.29), np.cos(.78), np.cos(.20))
    # The all-in-one sleeve drawing passes both colours here. All black
    # points, including the shared seam, are above the 445-unit threshold.
    weight = rear*rise(z, 445., 411.)
    q[..., 1] -= weight
    q[..., 2] += 2.5*weight
    return q
