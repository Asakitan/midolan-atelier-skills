"""Hymme's straight middle fringe, with two fine crescent points above the lids."""
from functools import lru_cache

import numpy as np

from fringe import LENS_H, LENS_U, front_paths, sections
from proportions import shape
from ruler14 import portrait, rise


def _hem(x):
    u = np.abs(x)
    return (740.4 - .00111*u*u - 2.92*rise(u, 30., 47.)
            + 4.2*np.exp(-((u - 24.66)/4.6)**2))


def _dome(points):
    p = np.array(points, dtype=float, copy=True)
    x = np.abs(p[..., 0])
    z = p[..., 2]
    wing = rise(x, 0., 26.)
    p[..., 1] += (8.5 * wing * rise(x, 54., 32.) * rise(z, 774., 753.)
                  - 3.25 * (1. - wing) * rise(z, 794., 772.) * rise(z, 736., 751.))
    offset = z - _hem(x)
    p[..., 2] -= .60 * offset * rise(offset, 24., 0.)
    return p


@lru_cache(maxsize=1)
def _meridians():
    """Inverse chart for the shared pencil and mesh sweeps, on the descending arc."""
    levels = np.arange(726., 793., .1)
    rows, tips = [], []
    for lock in front_paths(101):
        if lock['group'] != 'bang':
            continue
        q = sections(lock)
        guide = portrait(shape(q.reshape(-1, 3), 'Bangs')).reshape(q.shape)
        t = np.linspace(0., 1., len(q))
        if not lock['pointed']:
            t = 1. - (1. - t)**1.14
        for arc in guide.transpose(1, 0, 2):
            s = np.column_stack([arc, t])[arc[:, 2] < 798.][::-1]
            rows.append(np.stack([np.interp(levels, s[:, 2], v) for v in s.T], axis=-1))
            tips.append(arc[-1])
    return np.stack(rows, axis=1), np.array(tips)


def _station(q):
    bank, tips = _meridians()
    t = 10.*(q[:, 2] - 726.)
    i = t.astype(int)
    p = bank[i] + (t-i)[:, None, None]*(bank[i+1] - bank[i])
    key = np.argmin(np.sum((q[:, None] - p[..., :3])**2, axis=-1), axis=1)
    return key//8, .5*(1.+LENS_U[key%8]), LENS_H[key%8], p[np.arange(len(q)), key, 3], tips[key]


def _ruler(j, u, g):
    # The four central leaves overlap by .44. The outer two are left intact.
    centre = 16.25 + 3.86*(1.-g*g)
    spike = 25.35 + 1.43*g
    width = 5.8 - 4.43*g**4*(4.75-3.75*g)
    a, b, c = -13.+2.*g, -2.8+.33*g, 7.48+.82*g
    l, r = spike-width, spike+width
    start = np.stack([-r, -centre, a-.22, b-.22, c-.22, l], axis=1)
    stop = np.stack([-l, a+.22, b+.22, c+.22, centre, r], axis=1)
    key = (np.arange(len(j)), np.clip(j, 1, 6)-1)
    return (1.-u)*start[key] + u*stop[key]


# Arc position, sagittal depth, altitude and lens relief. Finish the two
# visible side points on a slant, not a round cap or another row of teeth.
_POINT = np.array([
    [.600,-47.0,791.1,1.00], [.660,-48.0,785.1,1.20], [.714,-49.0,778.7,1.52],
    [.768,-50.25,771.8,1.71], [.820,-49.0,764.8,1.65], [.870,-46.7,756.0,1.36],
    [.918,-44.7,748.5,.92], [.963,-42.8,744.2,.54], [1.,-41.4,742.16,.40]])


def reshape(name, points):
    """Fit the registered v015 points with no camera-dependent displacement."""
    raw = np.asarray(points, dtype=float)
    if name != 'Bangs':
        return raw.copy()
    out = _dome(raw)
    mask = (raw[..., 2] >= 726.) & (raw[..., 2] < 787.)
    q, p = raw[mask], out[mask]
    j, u, h, t, end = _station(q)
    g = np.clip((t-.68)/.32, 0., 1.)
    gate = rise(t, .625, .75)
    active = (j >= 1) & (j <= 6)
    point = (j == 1) | (j == 6)
    tuck = (j == 8)*rise(t, .6, .97)
    x = q[:, 0] + active*gate*(_ruler(j,u,g) + .10*h*np.sign(q[:, 0]) - q[:, 0]) - 2.3*tuck

    # Slide the selected meridians around the forehead, not through it.
    radial = q.copy()
    radial[:, 0] = x
    radial[:, 1] = -np.sqrt(np.sum(q[:, :2]**2, axis=1) - x*x)
    p[:, :2] = _dome(radial)[:, :2]
    p[:, 1] += .75*tuck
    cut = 740.35 - .0008*_ruler(j, u, np.ones_like(t))**2
    cut = np.where(j >= 8, _hem(end[:, 0]) + .15, cut)
    p[:, 2] += (active | (j >= 8))*(cut - _dome(end)[:, 2])*rise(t, .66, 1.)

    yc, zc, depth = (np.interp(t, _POINT[:,0], row) for row in _POINT[:,1:].T)
    v = np.where(j == 1, 1.-2.*u, 2.*u-1.)
    y = yc + .60*(np.abs(x) - (25.35+1.43*g)) - h*depth
    z = zc + g*(-1.03*v + .14*v*v) + .48*h*rise(t, .94, .76)
    p[:, 1:] += (point*gate)[:, None]*(np.stack([y,z], axis=1) - p[:, 1:])
    # Hold the root; curl both narrow leaves inwards, following the sagittal
    # radius. The two outer cuts lean in the opposite direction to the shafts.
    stations = np.array([
        [.768, 0.,   0.,    0.,    0.],
        [.820,-.13,  .26,   0.,    0.],
        [.870,-.15,  .33,   0.,    0.],
        [.918,-1.02, .16,   .04,   .24],
        [.963,-2.71, .28,   .73,   .90],
        [1.,  -5.02,-.57,  -.46,  1.21]])
    bend, flare, lift, tilt = (np.interp(t, stations[:, 0], c) for c in stations[:, 1:].T)
    dx = point*(bend + v*flare)
    p[:, 0] += np.sign(q[:, 0])*dx
    p[:, 1] += .53*dx
    p[:, 2] += point*(lift + v*tilt) - .61*rise(np.abs(p[:, 0]), 20., 17.)*rise(p[:, 2], 756., 741.)
    out[mask] = p
    return out
