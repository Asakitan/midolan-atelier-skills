"""Draped wool, 3 x 8 guide particles, superposed on a solved acting clip.

Positions are in metres during the solve. The input and returned offsets use
the standing rig's 2 mm grid; layer 0 is the yoke and column 0 centre front.
"""
import numpy as np


_UNIT = .002
_WOOL = .30        # kg/m², effective mass including lining
_G = 9.81          # m/s²
_AIR = 1.225       # kg/m³


def _norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def _smooth(x):
    t = min(1., max(0., x))
    return t*t*t*(10.+t*(-15.+6.*t))


def _stay(ring):
    """The normal of the sewn rim carries the rotating part of the preload."""
    rim = ring-np.mean(ring, axis=-2, keepdims=True)
    up = np.sum(np.cross(rim, np.roll(rim, -1, axis=-2)), axis=-2)
    return up/_norm(up)


def _springs(mass):
    """Ring stitches, warp, cross-bias, and the long return of the lining."""
    grid = np.arange(24).reshape(3, 8)
    links = ((grid, np.roll(grid, -1, axis=1), .55),
             (grid[:-1], grid[1:], 2.2),
             (grid[:-1], np.roll(grid[1:], -1, axis=1), .095),
             (grid[:-1], np.roll(grid[1:], 1, axis=1), .095),
             (grid[0], grid[2], 1.2))
    i = np.concatenate([a.ravel() for a, b, k in links])
    j = np.concatenate([b.ravel() for a, b, k in links])
    k = np.concatenate([np.full(a.size, s) for a, b, s in links])[:, None]
    m = mass.reshape(24, 1)
    reduced = m[i]*m[j]/(m[i]+m[j])
    return i, j, k, .32*np.sqrt(k*reduced)


def simulate(rest, target, fps=30):
    """Integrate in world space, returning translations, not absolute poses."""
    ref = np.asarray(rest, dtype=float)*_UNIT
    path = np.asarray(target, dtype=float)*_UNIT
    if ref.shape != (3, 8, 3) or path.shape[1:] != ref.shape or len(path) < 2 or fps <= 0:
        raise ValueError('Expected positive fps and three eight-sector skirt bands')
    steps = max(1, int(np.ceil(120./fps)))
    dt = 1./(steps*fps)

    # Lump a strip of fabric onto each particle, including the unsupported
    # piece above the first ring. Gravity preloads the hanging cloth: its
    # equilibrium weight is carried by the waist, transverse k/m = g/L.
    seam = _norm(np.diff(ref, axis=0))
    drop = np.cumsum(np.concatenate([1.20*seam[:1], seam]), axis=0)
    width = _norm(np.roll(ref, -1, axis=1)-ref)
    height = np.stack([1.05*seam[0], seam.mean(axis=0), .70*seam[1]])
    mass = _WOOL*.5*(width+np.roll(width, 1, axis=1))*height
    i, j, k, visc = _springs(mass)
    # The pre-draped shape balances gravity at rest. As the waistband
    # tilts, part of the vertical stay force turns with it; gravity does not.
    tilt = .32*_G*(_stay(path[:, 0])-_stay(ref[0]))
    spring = np.array([[14., 14., 27.], [2.6, 2.6, 17.], [1., 1., 12.]])[:, None, :]**2
    spring = spring+(_G/drop)*[1., 1., 0.]
    damping = 2.*np.sqrt(spring)*np.array([.32, .21, .14])[:, None, None]
    # The long inner panel runs directly from the upper band to the lip.
    # Keep the middle layer near its matching interpolated displacement.
    ratio = seam[0]/(seam[0]+1.13*seam[1])  # Last carrier sits just above the hem.
    bend = np.stack([ratio-1., np.ones_like(ratio), -ratio])

    x = path[0].copy()
    v = np.zeros_like(x)
    out = np.zeros_like(path)
    tangents = np.gradient(path, axis=0)
    q = path[0]
    for f in range(1, len(path)):
        start, end = path[f-1], path[f]
        remaining = (len(path)-1-f)/fps
        settle = 16.*(1.-_smooth(remaining/.55))
        for step in range(1, steps+1):
            # Hermite interpolation avoids piecewise-constant guide velocities
            # getting mistaken for impulses by the light bottom tier.
            t = step/steps
            q_next = (start + (end-start)*(t*t*(3.-2.*t)) +
                      t*(1.-t)*((1.-t)*tangents[f-1]-t*tangents[f]))
            u = (q_next-q)/dt
            d = x-q
            rel = v-u
            # The vertical component of the weight has already been taken up
            # at rest. Preserve the second-order rise of a swinging pendulum.
            load = d.copy()
            load[..., 2:] -= .5*np.sum(d[..., :2]**2, axis=-1, keepdims=True)/drop
            support = (1.-t)*tilt[f-1]+t*tilt[f]
            force = mass*(support-spring*load-(damping+settle)*rel)

            # Normal pressure and tangential drag against still air; the
            # sampled body motion, not a synthetic wave, drives the wind.
            rim = np.roll(x, -1, axis=1)-np.roll(x, 1, axis=1)
            normal = np.cross(x[2]-x[0], rim)
            normal /= _norm(normal)
            speed = np.sum(v*normal, axis=-1, keepdims=True)
            force -= mass*(1.88*v+(.5*_AIR*1.15/_WOOL)*speed*np.abs(speed)*normal)

            # The authored stride defines the moving stress-free metric.
            # Only the secondary strain, not an intended knee lift, is resisted.
            p, r, vel = (a.reshape(-1, 3) for a in (x, q, rel))
            edge = p[j]-p[i]
            length = _norm(edge)
            direction = edge/length
            stretch = length-_norm(r[j]-r[i])
            rate = np.sum((vel[j]-vel[i])*direction, axis=1, keepdims=True)
            traction = (k*stretch+visc*rate)*direction
            flat = force.reshape(-1, 3)
            np.add.at(flat, i, traction)
            np.add.at(flat, j, -traction)
            force = flat.reshape(ref.shape)
            force -= bend*np.sum(bend*(2.1*d+.050*rel), axis=0)
            v += dt*(force/mass)
            x += dt*v
            q = q_next
        # After viscous settling, match position, speed and acceleration at
        # the closed clip join with a short quintic rest envelope.
        out[f] = (x-end)*_smooth(remaining/.40)
    return out/_UNIT
