"""Crest and seam controls for the long flight skirt in drawing units."""
import numpy as np


def _rise(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def _oval(a, v, half, front, rear, amount=1.):
    depth = (front-rear)*.5
    return np.column_stack((amount*half*np.sin(a), 135.-v+0.*a,
                            (front+rear)*.5+amount*depth*np.cos(a)))


def _belt(a):
    c, s = np.cos(a), np.sin(a)
    top = 276.3+3.*s*s+1.4*np.minimum(c, 0.)**2
    # The lower binding dips to a small point in front, not a level hoop.
    edge = 319.+1.08*np.maximum(c, 0.)**6-4.8*np.minimum(c, 0.)**2
    edge += 3.55*np.maximum(0., 1.-np.abs(s)*7.9)*(c > 0.)
    rows = [
        _oval(a, top, 37.8, 51.7, -6.1),
        _oval(a, 288., 37.05, 51.3, -6.55),
        _oval(a, 300., 36.15, 50.2, -7.),
        _oval(a, 310., 36.35, 50.0, -9.0),
        _oval(a, edge-1.32, 37.55, 50.98, -11.31),
        _oval(a, edge, 37.8, 51.16, -11.86)]
    return rows, edge


def _hem(a, v):
    phase = 12.*a + .28*np.sin(3.*a)*np.sin(2.*a)**2
    return v-1.14-8.15*np.sin(a)**2-2.68*np.cos(phase)-.14*np.cos(2.*phase)


def _shell(stations, a, v):
    # The fabric releases below the stay. Retreat at the forward quarters
    # for the lowered hands; hold the actual side, front and rear tangencies.
    half, front, rear = (np.interp(v, stations[:, 0], col) for col in stations.T[1:])
    t = _rise(v, 316., 582.)
    bias = (.039-.016*t)*np.sin(4.*a)+.013*(t-.52)*np.sin(2.*a)
    angle = a+_rise(v, 315., 385.)*bias
    tuck = _rise(v, 330., 422.)*_rise(v, 600., 498.)
    clear = .13*tuck*np.sin(2.*angle)**2*(np.cos(angle) > 0.)
    pleat = (.006+.034*t)*(.5-.5*np.cos(12.*a))**1.6
    # Turn only the last few units; the facing rolls up behind the crease.
    end = _hem(a, stations[-1, 0])
    turn = 1.15*_rise(v, end-3.8, end)
    return _oval(angle, v, half-turn, front-turn, rear+turn, 1.-clear-pleat)


def _angles():
    # Separate the fold shoulder, valley and compressed return in each repeat.
    u = np.array([0., .124, .317, .5, .576, .866])
    return (np.arange(12)[:, None]+u).ravel()*(np.pi/6.)


def _tones():
    tones = []
    for j in range(72):
        panel, k = divmod(j, 6)
        if k == 3:
            shade = 'crease' if panel in (1, 4, 7, 10) else 'deep'
        elif k == 2 and panel not in (0, 5, 8, 10):
            shade = 'deep'
        elif k == 5 and panel in (0, 3, 7, 11):
            shade = 'midnight'
        else:
            shade = 'jacket'
        tones.append(shade)
    return tones


def _lining(ring, centre, gap):
    inner = ring.copy()
    radius = ring[:, (0, 2)]-[0., centre]
    inner[:, (0, 2)] -= gap*radius/np.linalg.norm(radius, axis=1, keepdims=True)
    return inner


def _stud(rows, j, i):
    """Low rivet on the binding tangent; only its shank enters the cloth."""
    from wardrobe import close

    band = rows[i] if i == 1 else .46*rows[2]+.54*rows[3]
    p = band[j]
    tangent = band[j+1]-band[j-1]
    tangent /= np.linalg.norm(tangent)
    n = np.cross(rows[i+1][j]-rows[i-1][j], tangent)
    n /= np.linalg.norm(n)
    a = np.arange(12)[:, None]*(np.pi/6.)
    circle = np.cos(a)*tangent+np.sin(a)*np.cross(n, tangent)
    rings = [p+u*circle+h*n for u,h in ((1.48,-.46), (1.48,.33), (1.14,.62))]
    mesh = close(np.asarray(rings))
    return ['gold_dark']*12+['gold_edge']*12+['gold_dark','accent']*12, mesh


def pleats(figure):
    """A single continuous shell from the waist edge to the open return."""
    stations = np.asarray(figure['skirt'], dtype=float)
    a = _angles()
    band, edge = _belt(a)
    # Release the tucked skirt at the irregular edge, not through a belt
    # datum plane. The last station supplies the vertical hem allowance.
    release = .5*(stations[1, 0]+stations[2, 0])
    end = _hem(a, stations[-1, 0])
    # One narrow woven rank follows the true hem, including the returns.
    # Interpolate within the same panel; no overlapping decoration card.
    levels = [edge-.26, release, *stations[2:-2, 0], end-10.7, end-9.9,
              end-8.1, end-6.6, end-3.8, end]
    shell = [_shell(stations, a, v) for v in levels]
    inner = [_lining(r, (r[0, 2]+r[36, 2])*.5, 1.22) for r in shell]
    inner[-1][:, 1] += .43
    facing = [_lining(r, (r[0, 2]+r[36, 2])*.5, 1.43) for r in band[:4]]
    piping=[.74*band[0]+.26*band[1],.65*band[0]+.35*band[1]]
    rows = np.stack([band[0],*piping,*band[1:],*shell,*inner[::-1],*facing[::-1]])
    # A toroidal topology: row order reverses on the lining. Never cap the
    # skirt opening with a disc, even if the camera is directly overhead.
    grid = np.arange(rows.shape[0]*len(a)).reshape(rows.shape[:2])
    down = np.roll(grid, -1, axis=0)
    quads = np.stack((grid, down, np.roll(down, -1, 1), np.roll(grid, -1, 1)), axis=2)
    m = len(a)
    paint = ['collar']*m+['gold_edge']*m+['collar']*(4*m)+['gold_edge']*m+['ink_cloth']*m
    for j in range(len(shell)-1):
        row=_tones()
        if j==len(shell)-6:
            row=['gold_dark']*m
        if j==len(shell)-4:
            row=['gold_edge' if t in ('deep','crease') else 'accent' for t in row]
        paint.extend(row)
    paint.extend(['ink_cloth']*m+['crease']*((len(inner)-1)*m))
    paint.extend(['collar']*((len(facing)+1)*m))
    yield 'FlightSkirt', 'Base', paint, (rows.reshape(-1, 3), quads.reshape(-1, 4).tolist())
    for side, j in (('R', -6), ('L', 6)):
        for i in (1, 2):
            colour, stud = _stud(band, j, i)
            yield f'WaistStud.{i}.{side}', 'Base', colour, stud
