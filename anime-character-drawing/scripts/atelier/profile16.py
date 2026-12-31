"""Preserve the seated eyes, profile and neck; flick just the ear helix."""
import numpy as np

from ruler14 import rise


def reshape(name, points):
    p = np.asarray(points, dtype=float)
    if name != 'Ears':
        return p.copy()
    x, y, z = np.moveaxis(p, -1, 0)
    a = np.abs(x)
    # Portrait D=44.1: half-span ~84.7. Leave a grid for the ink return.
    span = 5.4*rise(a, 47.5, 78.2)
    lift = .46*rise(a, 47.5, 60.)*rise(a, 70., 60.)
    dip = 1.1*rise(a, 64., 74.)*rise(a, 81., 74.)
    # Displace whole sections, including the inset bowl. The free lip
    # curls up slightly; the buried root and sagittal depth stay put.
    return np.stack([x+np.sign(x)*span, y, z+lift-dip], -1)
