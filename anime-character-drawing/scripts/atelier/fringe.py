"""Hair ribbons in sheet units: +x right, +y back, +z up. No view-dependent edits."""

import numpy as np


def _velocities(points):
    """C1 Hermite tangents in chord-length units, with one-sided end tangents."""
    chord = np.diff(points, axis=0)
    lengths = np.linalg.norm(chord, axis=1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise ValueError("A hair guide needs distinct consecutive anchors")
    directions = chord / lengths
    interior = (directions[:-1] * lengths[1:] + directions[1:] * lengths[:-1]) / (
        lengths[:-1] + lengths[1:])
    return np.vstack((directions[0], interior, directions[-1])), lengths


def arc_sample(points, s):
    """Sample a chordal Catmull-Rom spline at fractions of its physical arc length."""
    p = np.asarray(points, dtype=float)
    velocity, length = _velocities(p)
    t = np.arange(16, dtype=float)[:, None] / 16
    a, b = (1 - t) ** 2 * (1 + 2 * t), t ** 2 * (3 - 2 * t)
    span = (a * p[:-1, None] + b * p[1:, None]
            + t * (1 - t) * ((1 - t) * velocity[:-1, None] - t * velocity[1:, None])
            * length[:, None])
    dense = np.vstack((span.reshape(-1, p.shape[1]), p[-1]))
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    targets = np.asarray(s) * distance[-1]
    return np.column_stack([np.interp(targets, distance, axis) for axis in dense.T])


def _unit(v):
    lengths = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise ValueError("Hair guide axis parallel to tangent; specify a transverse axis")
    return v / lengths


def sweep_axes(path, normal=None, *, across=None):
    """Unit cross-section axes. For a hook turning into its normal, anchor across."""
    tangent = _unit(_velocities(np.asarray(path, dtype=float))[0])
    if across is not None:
        normal = np.cross(across, tangent)
    side = _unit(np.cross(tangent, normal))
    return side, np.cross(side, tangent)


# A lens, not a circular hose: the screen-facing arc carries the long ink strokes.
# Indices 0 and 4 are the edges. The seam is hidden at 6 on the underside.
LENS_U = np.array([-1., -.54, 0., .54, 1., .54, 0., -.54])
LENS_H = (1. - LENS_U ** 2) * np.array([0., 1., 1., 1., 0., -1., -1., -1.])
PARAM_U = np.r_[(LENS_U[:5] + 1) / 4, (3 - LENS_U[5:]) / 4, 1.]


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def record_lock(name, group, side, rings, pointed=True):
    """Gather one lens sweep for either the stroke or the mesh adapter."""
    path = (rings[:, 2] + rings[:, 6]) / 2
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    widths = np.linalg.norm(rings[:, 0] - rings[:, 4], axis=1)
    depths = np.linalg.norm(rings[:, 2] - rings[:, 6], axis=1)
    return dict(name=name, group=group, side=side, pointed=pointed, points=path.tolist(),
                width=float(widths.max()), thick=float(depths.max()), s=(distance / distance[-1]).tolist(),
                widths=widths.tolist(), thickness=depths.tolist(), edges=rings[:, (0, 4)].tolist(),
                rings=rings.tolist())


def sections(lock):
    """Read the eight vertices per station, edge → crown → edge → underside."""
    return np.asarray(lock["rings"], dtype=float)


# Sheet anchors, independent of any particular camera. Hair at the cheek is
# forward of the ears but behind the iris; the tips turn inward *below* the eye.
# name, width, depth, widest station, samples, starting / ending normal, knots.
_LOCKS = (
    ("mantle", 40., 14., .52, 17, (.8, -.68, .44), (.75, -.66, .04),
     [(10, -24, 790), (23, -38, 787), (41, -43, 778), (65, -35, 747), (71, -13, 699),
      (70, -7, 660), (68, -11, 635), (55, -25, 615)]),
    # The high flick is flatter than the low one; the third stops short to
    # leave the turned-up tip of the long hair visible behind the shoulder.
    ("ear-wing", 31., 10., .51, 19, (.72, -.6, .4), (.49, -.89, .04),
     [(14, -29, 788), (40, -40, 779), (57, -35, 762), (67, -21, 744), (76, 3, 721),
      (84, 16, 710), (94, 27, 705), (101, 36, 706), (106.5, 43, 710)]),
    ("low-wing", 30., 11., .55, 20, (.81, -.56, .11), (.45, -.91, 0),
     [(43, -20, 776), (64, -.5, 720), (70, 9, 675), (79, 15, 652),
      (93, 24, 641), (103, 33, 638.8), (110, 40, 642), (114, 45, 648)]),
    ("turn", 25., 9., .56, 17, (.86, -.51, .08), (.44, -.89, 0),
     [(58, -6, 738), (68, 4, 693), (73, 11, 650), (87, 18, 626),
      (98, 29, 616), (105.5, 37, 615), (112, 45, 619)]),
    ("feather", 19., 8., .58, 14, (.88, -.48, .1), (.52, -.86, 0),
     [(65, 1, 704), (70, 10, 660), (79, 18, 626), (90, 30, 602),
      (96, 37, 596), (101, 43, 596)]),
    # Sweep away from the eye first, then curl back *past* the cheek plane.
    # The collar lock stays behind both tips, exposing the chin in profile.
    ("collar", 29., 10., .5, 17, (.76, -.66, .21), (.71, -.7, .02),
     [(54, -38, 749), (67, -30, 718), (71, -20, 694), (68, -16, 661), (58, -18, 638),
      (41, -27, 625), (25, -32, 619)]),
    ("jaw", 24., 10., .49, 18, (.83, -.56, .16), (.54, -.86, .03),
     [(22, -38, 784), (49, -54, 756), (62, -45, 727), (65, -26, 695), (61, -24, 674),
      (54, -27, 661), (42, -33.5, 656), (31.2, -37.45, 654.2)]),
    ("cheek", 20.5, 8., .52, 19, (.77, -.63, .25), (.55, -.83, .07),
     [(16, -41, 783), (29, -55, 772), (41, -64, 753), (53, -57, 732), (61, -38, 706),
      (60, -30, 690), (52, -35, 674), (38.9, -43.6, 663)]),
    ("cheek-silk", 4.2, 2.1, .52, 11, (.72, -.7, .12), (.53, -.85, 0),
     [(51, -56, 731), (61, -42, 711), (62, -32, 690),
      (56, -33, 675), (45, -40, 666), (38.6, -41.7, 660.8)]),
    ("side-silk", 5., 2.3, .42, 11, (.83, -.55, 0), (.55, -.83, 0),
     [(71, -15, 693), (77, -16, 657), (72, -21, 635), (65, -25, 625), (58, -27, 620)]),
    # A single broad, low-relief arch. The thinner return turns inside it at
    # the centre part; neither layer ends on the projecting edge of a horn.
    ("arch", 20., 5.8, .27, 21, (.02, -1., 0), (.76, -.64, .1),
     [(0, -24, 788.5), (6, -35, 794.5), (15, -41, 796.5), (25, -45, 794),
      (43, -49, 782), (59, -48, 763), (70, -38, 741), (75, -20, 718)]),
    ("arch-silk", 5.1, 2.6, .32, 13, (.08, -1., 0), (.47, -.89, .19),
     [(3.4, -36, 786), (11, -44, 789), (20, -49, 788.6), (33, -57, 779),
      (44, -63, 763), (49, -61, 749)]),
)

# Unequal short strokes over the fork. Root points start below the main lobes.
_THREADS = (
    (-1, ("arch-thread", 2.8, 1.6, .35, 12, (.04, -1, .1), (.58, -.82, .1),
          [(5, -33, 795), (12, -40, 799), (22, -44, 799), (34, -49, 793),
           (48, -52, 778), (59, -50, 758)])),
    (1, ("arch-thread", 3.2, 1.6, .51, 13, (.14, -1, .1), (.71, -.7, .2),
         [(9, -36, 792), (20, -44, 794), (37, -51, 787), (55, -53, 770),
          (64, -49, 750), (68, -44, 737)])),
)

# Local return of the brush at the end of each sweep. The cheek and jaw
# come forward only below the eye. The shorter inside barb tucks under the
# primary tip, while the collar takes the longer, almost straight stroke.
# start along the original guide, lateral/forward/rise of tip, depth of hook
_RETURNS = {
    "cheek":      (.90, -2.00, 4.2, 1.0, 1.55),
    "cheek-silk": (.78,  1.45, 1.8, 4.4,  .35),
    "jaw":        (.81,  -.35, 5.0,  .4, 2.08),
    "collar":     (.60,  1.25, 1.0,  .4, 1.35),
    "mantle":     (.75,  -.80, 1.4, -.9, 1.85),
}

# Extra sections only at the silhouette turns. Stations precede the tip bias.
# On the cheek the coarse chord would clip the rounded end of the white lash.
_SUPPORT = {
    "cheek": (.625,),
    "arch": (.025, .075, .125, .175, .225),
    "ear-wing": (.75, .806, .861, .917),
    "low-wing": (.711, .763, .816, .868, .921),
    "turn": (.78, .845, .906),
    "feather": (.81, .885),
}


def _lock(spec, side, samples):
    name, width, depth, belly, count, n0, n1, knots = spec
    group = "crest" if name.startswith("arch") else "side"
    bias = 1.05 if group == "crest" else 1.33
    stations = np.linspace(0., 1., samples or count)
    if samples is None and name in _SUPPORT:
        stations = np.sort(np.r_[stations, _SUPPORT[name]])
    s = 1 - (1 - stations) ** bias
    path = arc_sample(knots, s)
    # Offset the tangential part of the trace slightly before making the opposite
    # side. The two roots, aperture and eye-line clearance stay calibrated.
    wave = np.sin(3.7 * s + .71 * width) * _ease(s / .6)
    path[:, 0] = path[:, 0] * side + .7 * wave
    path[:, 2] += side * (.32 if name == "jaw" else 1.2) * wave
    blend = _ease((s - .10) / .77)[:, None]
    edge, front = sweep_axes(path, ((1. - blend) * n0 + blend * n1) * [side, 1, 1])
    # The narrower roots emerge lengthwise from beneath the crown; a full-width
    # blade poking through that shell leaves a transverse notch in profile.
    rising = np.minimum(1., s / belly)
    if name in ("cheek", "jaw", "ear-wing"):
        lift = .10 + .90 * _ease(rising)
    else:
        root = .18 if group == "crest" else .31
        lift = root + (1 - root) * np.sin(rising * np.pi / 2)
        if name == "mantle":
            lift *= .37 + .63 * _ease(s / .32)
    taper = 1 - np.maximum(0., (s - belly) / (1 - belly)) ** 1.85
    breadth = lift * taper
    if name in ("ear-wing", "low-wing", "turn", "feather"):
        # Delay the last narrowing; a pointed fan alone reads as a sawtooth.
        breadth *= 1. + .55 * (1. - taper)
    if name in _RETURNS:
        start, dx, forward, rise, hook = _RETURNS[name]
        t = np.clip((s - start) / (1. - start), 0., 1.)
        path += _ease(t)[:, None] * np.array([side * dx, -forward, rise])
        path[:, 2] -= hook * 6.75 * t ** 2 * (1. - t)
        breadth *= 1. + .48 * t ** 2
    thickness = (.26 + .74 * np.sin(np.pi * s) ** .6) * taper ** .64
    rings = (path[:, None, :]
             - (.5 * width * breadth[:, None] * LENS_U)[..., None] * edge[:, None, :]
             + (.5 * depth * thickness[:, None] * LENS_H)[..., None] * front[:, None, :])
    # Frame the narrowed temple rather than moving the eye centres.
    # Recede at the lash and resume the original cheek curl below it.
    if name in ("cheek", "cheek-silk", "jaw"):
        from master import M
        y = M.eye_y + (M.sheet_eye_z - rings[..., 2]) / M.k
        amount = _ease((y + 39.) / 68.) * _ease((151. - y) / 42.)
        rings[..., 0] -= side * (.78 if name == "jaw" else 3.85) * amount
        rings[..., 1] -= 1.60 * amount
        if name == "cheek" and side > 0:
            # The asymmetric sweep hugs this corner more closely. Allow for
            # the ink on the rounded lash return, not just its centreline.
            rings[..., 0] += .60 * np.exp(-((y - 60.) / 18.) ** 2)

    return record_lock(name, group, side, rings, True)


# Each fringe leaf follows the SAME curved crown. A slightly uneven hem with
# fine points and notches near the white lashes replaces the old tube end caps.
# Radius across, radius in depth, front, altitude, meridian spread, outward tilt.
_CROWN = (
    (15, 10, 3, 791, .45, 90),
    (19, 15, -20, 794, .47, 89),
    (32, 31, -40, 792, .61, 78),
    (46, 48, -58, 785, .75, 56),
    (60, 62, -68, 769, .87, 36),
    (69, 71, -73, 748, .97, 19),
    (74, 76, -77, 728, 1.03, 0),
    (75, 76, -76, 714, 1.02, -7),
    (74, 74, -73, 705, 1., -15),
)
_CUTS = (-63., -45., -30., -18., -3., 11., 29., 44., 63.)
# Wider panels begin at the part. Use shared boundaries on the crown, then
# settle onto the fitted lower meridians before reaching either white lash.
_FAN = (-63., -45., -35., -24., -4., 12., 31., 45., 63.)
# Horizontal contraction, sweep, edge tilt, camber, and drop at the cut.
# Broad cuts alternate with a pair of narrower tongues inside the lash line.
_HEMS = (
    (.90, .03,  .60, .7, -.15),
    (.98, .00, 1.20, .9, -.75),
    (.45, .18,  .10, 1.8, -3.8),
    (.92, -.08, -1.2, .7, .1),
    (.90, .02, .55, .8, -1.),
    (.94, -.04, -.8, 1.2, .3),
    (.66, .02, -1.8, 1.2, -1.9),
    (.90, -.03, -.3, .6, .1),
)
# Parent leaf, start, quadratic lateral trace, fan drift, width and final drop.
_WISPS = (
    (1, .30, .12, -.16, -.74, -.10, .46, 3.4),
    (3, .34, .02,  .73,  .28, -.45, .45, 5.7),
    (5, .48, .17, -.14, -.78,  .34, .51, 4.4),
)


def _leaf(index, samples, wisp=None):
    a, b = np.arcsin(np.array(_CUTS[index:index + 2]) / 74.)
    middle = (a + b) * .5
    phase = 2.4 * index
    # Interpolate the curved meridian by length. Longitudinal dye position
    # uses the actual arc of each finished leaf, including the dipped temples.
    guide = np.asarray(_CROWN)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide[:, :4], axis=0), axis=1))]
    count = samples or (13 if wisp else 19)
    t = 1 - (1 - np.linspace(0., 1., count)[:, None]) ** (1.0 if wisp else 1.14)
    u = LENS_U
    if wisp:
        start, p0, p1, p2, drift, width, drop = wisp
        q = t
        t = start + (1 - start) * q
    fan = _ease((t - .18) / .36) * _ease((.825 - t) / .255)
    left, right = np.arcsin(np.array(_FAN[index:index + 2]) / 74.)
    a, b = a + fan * (left - a), b + fan * (right - b)
    if wisp:
        # Keep the buried root closed; only the free tip collapses to a point.
        pressure = (.24 + 3.52 * q) * (1 - q)
        u = ((1 - q) ** 2 * p0 + 2 * q * (1 - q) * p1 + q ** 2 * p2
             + drift * fan
             + width * (.11 + .89 * q) ** .36 * (1 - q ** 7) * LENS_U)
    rx, ry, near, z = arc_sample(guide[:, :4], t[:, 0]).T[..., None]
    spread, elevation = (np.interp(t * arc[-1], arc, values) for values in guide[:, 4:].T)
    bend = .011 * np.sin(t * np.pi) * np.sin(phase + 3.4 * t) + .023 * np.sin(2 * np.pi * t)
    width, sweep, slope, bow, lift = _HEMS[index]
    cut = _ease((t - .85) / .15)
    overlap = 1.32 + .05 * (1 - _ease(t / .65)) + (width - 1.32) * cut - .13 * fan
    angle = .5 * spread * (a + b + (b - a) * (overlap * u + sweep * cut)) + bend
    x = rx * np.sin(angle)
    y = near + ry * (1 - np.cos(angle))
    lash = 5.1 * np.exp(-((np.abs(x) - 29.) / 6.2) ** 2)
    temple = _ease((np.abs(x) - 40.) / 22.)
    y = y + 9 * temple * _ease((t - .51) / .4)
    edge = bow * (u ** 2 - .5) + slope * u + lift
    z = z + _ease((t - .60) / .4) * (lash - 6.4 * temple + edge - .8 * (x / 43) ** 2)
    tilt = np.deg2rad(elevation)
    depth = (2.1 + .4 * np.sin(phase)) * (.3 + .7 * _ease(t / .3)) * (1 - .80 * _ease((t - .8) / .2))
    depth *= 1. - .27 * fan
    height = depth * LENS_H
    if wisp:
        # A thin picked-out tip starts within its own leaf, peels away gently,
        # then lifts off the stroke. It is not a second opaque forehead layer.
        height = depth * (1 - u ** 2) + 2.75 * _ease(q / .42) - 1.65 + .61 * pressure * LENS_H
        z -= drop * _ease((q - .62) / .38)
    height = height + (.52 * np.sin(phase) + .24 * u) * _ease(t / .5)
    x = x + np.sin(angle) * height * np.cos(tilt)
    y = y - np.cos(angle) * height * np.cos(tilt)
    z = z + height * np.sin(tilt)
    kind = "wisp" if wisp else "leaf"
    return record_lock(f"{kind}-{index}", "bang", int(np.sign(middle)), np.stack((x, y, z), axis=2), bool(wisp))


def _bangs(samples):
    for i in range(len(_CUTS) - 1):
        yield _leaf(i, samples)
    for index, *wisp in _WISPS:
        yield _leaf(index, samples, wisp)


def _fringe(samples):
    for spec in _LOCKS:
        for side in (-1, 1):
            yield _lock(spec, side, samples)
    for side, spec in _THREADS:
        yield _lock(spec, side, samples)


def _fit(locks, distance, eye_height):
    if distance <= 0:
        raise ValueError("Expected a positive interpupillary distance")
    k = distance / 57.
    if k == 1. and eye_height == 688.:
        yield from locks
        return
    for r in locks:
        rings = sections(r) * k + [0., 0., eye_height - k * 688.]
        yield record_lock(r["name"], r["group"], r["side"], rings, r["pointed"])


def front_paths(samples=36, *, distance=57., eye_height=688.):
    """All ribbons in sheet units. None selects per-ribbon modelling resolution.

    For 2D, project each pair of edges through the same camera as the face.
    For depth-aware clipping, use sections(lock) and keep its first five columns.
    """
    locks = list(_fringe(samples))
    ordered = ([r for r in locks if r["group"] == "side"] + list(_bangs(samples))
               + [r for r in locks if r["group"] == "crest"])
    return list(_fit(ordered, distance, eye_height))


def _cap(shape, ring, root):
    """Join matching meridians, not diagonal rungs across the curved cut."""
    shape.seams.extend(zip(ring, ring[1:] + ring[:1]))
    for sector in ((0, 1, 7), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
        order = sector[::-1] if root else sector
        coords = [(.75 + .13 * LENS_U[i], (.01 if root else .99) + .01 * LENS_H[i]) for i in order]
        shape.face([ring[i] for i in order], "shade", coords)


def hair_mesh(name, locks):
    """Convert lens sweeps to a closed Blender shape with longitudinal seams."""
    from lowpoly import Shape
    shape = Shape(name)
    for lock in locks:
        rows, arc = sections(lock), lock["s"]
        pointed = lock["pointed"]
        if pointed:
            rows = rows[:-1]
        start = len(shape.f)
        ids = shape.grid(rows, lambda i, j: "hair" if j < 4 else "shade", seam=6)
        for k in range(start, len(shape.f)):
            i, j = divmod(k - start, 8)
            shape.uv[k] = [(PARAM_U[j], arc[i]), (PARAM_U[j + 1], arc[i]),
                           (PARAM_U[j + 1], arc[i + 1]), (PARAM_U[j], arc[i + 1])]
        _cap(shape, ids[0], True)
        if pointed:
            tip = shape.add([lock["points"][-1]])[0]
            shape.seams.append((ids[-1][6], tip))
            for j, vertex in enumerate(ids[-1]):
                shape.face((vertex, ids[-1][(j + 1) % 8], tip), "hair" if j < 4 else "shade",
                           [(PARAM_U[j], arc[-2]), (PARAM_U[j + 1], arc[-2]), ((PARAM_U[j] + PARAM_U[j + 1]) * .5, 1.)])
        else:
            _cap(shape, ids[-1], False)
    return shape


def bangs(*, distance=57., eye_height=688.):
    return hair_mesh("Bangs", _fit(_bangs(None), distance, eye_height))


def fringe(*, distance=57., eye_height=688.):
    return hair_mesh("HairFront", _fit(_fringe(None), distance, eye_height))
