"""Kite's windblown part, cheek returns and two clips, in the fitted head frame."""
import numpy as np

from charbuild.surfaces import first_hit


def _pins(lock, wing):
    # Register both ends and the bent middle to the actual wing triangles.
    # The backs bite into the lock; the narrow crown stays above the cut.
    for n in (0, 1):
        x = np.linspace(39.5 + 1.25*n, 55.5 + .45*n, 9)
        y = 61.5 - 6.8*n - .42*(x - 40.) - .009*(x - 47.)**2
        start = np.column_stack((x, y, np.full_like(x, 150.)))
        ray = np.broadcast_to([0., 0., -1.], start.shape)
        distance, face, _ = first_hit(start, ray, *wing[3])
        if np.any(face < 0):
            raise ValueError("Re-seat Kite's clips inside the wing")
        path = start + (distance[:, None] - .53)*ray
        yield lock('Barrette.' + str(n), 'accent', path,
                   [2.2] + [3.25]*7 + [2.2], [1.55] + [2.1]*7 + [1.55], (.42, 1., 0.))


def fringe(plan, lock):
    """Keep the pins seated even after editing the paper's main sweep."""
    from bob import locks
    pieces=list(locks(plan,lock,'fringe'))
    yield from pieces
    wing=next(part for part in pieces if part[0]=='Wing')
    yield from _pins(lock,wing)
