"""Recut the blouse on the common front/side ruler. Keep fasteners rigid."""
import numpy as np
import bodice as B
import ruler14 as R
from proportions import height
from master import _slopes, interpolate


def _section(up):
    q = B._half_section(up)
    a = np.column_stack((q, np.full(len(q), up)))
    return R.bodice(np.vstack([a, a[-2:0:-1]*[-1., 1., 1.]]))


_BASE = np.stack([_section(up) for up in height(B.levels())])
# New side cut against the true old stations, not a uniform X scale.
_Z = _BASE[::-1, 18, 2]
_W = _BASE[::-1, 18, 0]
_TARGET = np.array([[576.8, 35.93], [582., 36.49], [585., 37.03],
                    [589.5, 38.25], [595.7, 40.67], [600.29, 43.17],
                    [604.24, 45.24]])
_D = _slopes(_TARGET)


def shirt(standing):
    """Re-cut side seams. Keep placket, shoulders and centre-front sag."""
    q = np.array(standing, dtype=float, copy=True)
    x, y, z = np.moveaxis(q, -1, 0)
    w = np.interp(z, _Z, _W)
    want = interpolate(z, _TARGET, _D)[..., 0]
    t = R.rise(np.abs(x), 22., np.maximum(22.1, w))
    a = np.maximum(0., want-w)*t*R.rise(z, 600.29, 595.70)
    q[..., 0] += np.sign(x)*a
    q[..., 1] -= .65*a
    return q


def linen_edge(z):
    """Column measured from the placket, not UV U or a screen-space mask.

    The white field wraps past the side tangent at the exposed ribs. Beneath
    the shoulder petals it meets the sleeve socket on the previous black
    yoke. White extending through the hidden inset reads as a pinhole
    when the far-side sleeve rises.
    """
    return 23.55-9.7*R.rise(np.asarray(z),618.,640.)


def _window(p):
    # Open the central white window without displacing a shoulder socket.
    p[...,2] -= 4.9*R.rise(p[...,2],615.,585.)
    return p


def cape(p):
    out=np.asarray(p,dtype=float).copy()
    x,y,z=np.moveaxis(out,-1,0)
    lift=6.15*R.rise(np.abs(x),42.,22.)*R.rise(y,-12.,-31.)
    z+=lift*R.rise(z,669.,639.)
    return out


def fit(q):
    return _window(shirt(R.bodice(q)))


# Half-width, front, back, rise from the prior design. Row 0 is the inside lip.
_BELT = np.array([[36.98,-43.17,21.65,0.], [37.54,-43.81,22.31,0.],
                  [37.34,-43.66,22.70,0.], [36.48,-42.27,25.16,0.],
                  [39.29,-43.91,30.08,2.25], [40.10,-44.45,31.02,2.0],
                  [41.99,-46.80,34.62,0.]])


def belt(stations):
    """Apply seven fitted widths from inner return through the waist stay."""
    out = np.array(stations, dtype=float, copy=True)
    rows = out.reshape(-1, 80, 3)
    for row, (w, f, b, lift) in zip(rows, _BELT):
        row[:, 0] *= w/row[:, 0].max()
        a, c = row[:, 1].min(), row[:, 1].max()
        row[:, 1] = f+(row[:, 1]-a)*(b-f)/(c-a)
        row[:, 2] += lift
    return _window(out)


def _anchor(up):
    normal = B.outward(0., up)
    q = np.array([0., B.surface(0., up), up]) + B.BAND*normal
    return fit(q[None, :])[0]


def disc(z, radius, depth, angle):
    """Rigid turned rim. The raised placket, not the old button, gives the tangent."""
    up = float(height(z))
    h = .025
    t = _anchor(up+h)-_anchor(up-h)
    t /= np.linalg.norm(t)
    n = np.cross([1., 0., 0.], t)
    q = _anchor(up) + (depth-B.BAND)*n
    a = np.asarray(angle)[..., None]
    return q + radius*(np.sin(a)*[1., 0., 0.] + np.cos(a)*t)


def panels(points):
    """Return the fitted trim with each stud recut on the turned tangent."""
    q = fit(points)
    angle = np.arange(16)*np.pi/8.
    studs = np.vstack([disc(z,r,d,angle) for z in B.BUTTONS for r,d in B.BUTTON_PROFILES])
    q[-len(studs):] = studs
    return q
