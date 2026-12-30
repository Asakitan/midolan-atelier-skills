"""Warm neck wash in the standing chart (+Y back, +Z up, two mm per unit)."""
import numpy as np


def _rise(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3. - 2.*t)


def shade(rgb, points, normals):
    """Repaint Neck once from the original sRGB atlas, independent of tile size."""
    x, y, z = np.asarray(points, dtype=np.float32).T
    ny = np.asarray(normals, dtype=np.float32)[:, 1]
    paper = np.array([255., 246., 245.], np.float32)/255.  # complexion.head
    rose = np.array([225., 178., 184.], np.float32)/255.
    skin = paper + .11*(np.asarray(rgb, dtype=np.float32) - paper)

    # A short gap between the front collar and chin. The penumbra rises
    # with the jaw at the flanks rather than ringing the neck like a choker.
    jaw = 691.07 + .029*x*x + .14*np.maximum(y, 0.)
    cast = _rise((z-jaw+3.3)/4.4)
    # The rear cup joins the underside of the head much higher in profile.
    contact = _rise((z-.29*y-693.)/10.)
    turn = _rise(.5 + .36*ny + .14*y/17.)
    weight = .44*cast + .16*contact + .105*turn
    return skin + (rose - skin)*weight[:, None]
