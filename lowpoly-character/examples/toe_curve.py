"""Read the terminal roll, five design intervals and real outline of v016b.

Run: python -B examples/toe_curve.py INPUT.glb --out NEW.json

This adapter recognises the delivered stocking charts, not arbitrary feet.
It neither runs the original modeller nor assumes that file vertex order is
ring order. q is a design coordinate, not an atlas coordinate or a millimetre.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

HERE = Path(__file__).resolve().parent
PAIR = HERE.parents[1]
sys.path[:0] = [str(PAIR/'anime-character-drawing/scripts'),
                str(PAIR/'lowpoly-character/scripts')]
from charbuild.delivery import read_scene
from charbuild.observatory import save
from charbuild.visibility import closed_surface
from charbuild.surfaces import first_hit


# foot_plan._wrap uses sum(a exp(-((q-p)/w)^2)) for crowns, minus
# .24 times the corresponding tuck sum. These are input knots, NOT extrema
# or measured toes. Later fitting and the fabric's oblique taper both matter.
CROWNS = np.array([[-.646, .237, 1.], [-.171, .169, .91], [.187, .150, .83],
                   [.512, .138, .74], [.795, .116, .59]])
TUCKS = np.array([[-.374, .091, 1.], [.020, .078, .86],
                  [.356, .071, .72], [.659, .065, .59]])
ROLLS = (6, 12, 18, 25, 32, 39, 46, 53, 60, 68, 77, 86)
Q = np.sin(np.arange(-24, 25)*np.pi/48)
UNIT = .002


def require(ok, message):
    if not ok:
        raise ValueError('Expected the v016b Legs atlas: ' + message)


def graph(faces, n):
    edges = (faces.ravel(), np.roll(faces, 1, axis=1).ravel())
    a = coo_matrix((np.ones(faces.size), edges), shape=(n, n)).tocsr()
    return a.maximum(a.T)


def strip(adjacency, indices, start):
    """Order a transverse edge chain by graph distance, not by X."""
    source, = np.flatnonzero(indices == start)
    distance = dijkstra(adjacency[indices][:, indices], indices=source,
                        unweighted=True)
    order = np.argsort(distance)
    require(np.array_equal(distance[order], np.arange(49)), 'unexpected 49-point chain')
    return indices[order]


def unwrap(vertices, faces, uv, sign):
    """An exact XYZ weld recovers the fabric across duplicated UV borders."""
    belongs = sign * vertices[:, 0] > 0.
    require(not np.any(np.ptp(belongs[faces].astype(int), axis=1)), 'connected sides')
    source = np.flatnonzero(belongs)
    remap = np.full(len(vertices), -1, int)
    remap[source] = np.arange(len(source))
    t = remap[faces[belongs[faces].all(axis=1)]]
    islands, labels = connected_components(graph(t, len(source)), directed=False)
    sizes = np.bincount(labels)
    require(sorted(sizes) == [24, 400, 1193, 1240], 'unexpected islands')
    p, weld = np.unique(vertices[source], axis=0, return_inverse=True)
    weld = weld.ravel()
    tri = weld[t]
    adj = graph(tri, len(p))
    count = connected_components(adj, directed=False, return_labels=False)
    result = closed_surface(tri, len(p))
    require(count == 1 and not result['unpaired'] and not result['unused']
            and result['euler'] == 2, 'not a single welded shell')

    # Only the 1240- and 1193-point islands share the toe return edge.
    sole, dorsal = np.argsort(sizes)[-2:]
    upper, lower = (np.unique(weld[labels == k]) for k in (dorsal, sole))
    shared = np.intersect1d(upper, lower)
    ends = shared[np.diff(adj.indptr)[shared] == 4]
    require(len(ends) == 2, 'missing low-valence corners of toe closure')
    seeds = np.searchsorted(shared, ends)
    distance, reverse = dijkstra(adj[shared][:, shared], unweighted=True, indices=seeds)
    on = distance[seeds[1]]
    underside = shared[distance + reverse == on]
    require(on == 48 and len(underside) == 49, 'ambiguous underside return')
    uv_pairs = [uv[source[weld == i]] for i in underside]
    require(all(len(np.unique(pair, axis=0)) == len(pair) == 2 for pair in uv_pairs),
            'missing two distinct UVs at a coincident return point')
    # Faces incident to the interior of the return on the dorsal island.
    top_faces = tri[labels[t[:, 0]] == dorsal]
    close = top_faces[np.isin(top_faces, np.setdiff1d(underside, ends)).any(axis=1)]
    terminal = np.unique(close)
    require(len(terminal) == 96 and len(close) == 94, 'unexpected closure')
    levels = dijkstra(adj, indices=terminal, min_only=True, unweighted=True,
                      limit=len(ROLLS)-1)
    lanes = []
    for i in reversed(range(len(ROLLS))):
        ring = np.flatnonzero(levels == i)
        if i == 0:
            bot = underside
            top = np.union1d(np.setdiff1d(ring, bot), ends)
        else:
            top, bot = np.intersect1d(ring, upper), np.intersect1d(ring, lower)
        hinges = np.intersect1d(top, bot)
        require(len(ring) == 96 and len(hinges) == 2, 'invalid roll')
        start = hinges[np.argmin(sign*p[hinges, 0])]
        lanes.append([strip(adj, top, start), strip(adj, bot, start)])
    rows = np.asarray(lanes)
    require(np.all(adj[rows[:-1].ravel(), rows[1:].ravel()]),
            'missing longitudinal edge')
    require(np.all(adj[rows[-1, 0, 1:-1], rows[-1, 1, 1:-1]]),
            'unjoined terminal rails')
    topology = dict(chart_sizes=sorted(sizes), chart_count=islands,
                    welded_vertices=len(p), welded_triangles=len(tri),
                    welded_components=count, euler=result['euler'],
                    unpaired_edges=result['unpaired'], return_edges=int(on),
                    uv_split_return_points=len(uv_pairs),
                    bridge_triangles=len(close), cross_links=len(underside)-2)
    return p, tri, rows, topology


def outline(p, tri, rail):
    """Prove the dorsal rim is the exact foremost Z over its X range.

    Each projected triangle is bounded by its edges. On each overlap with
    the candidate polyline, the Z difference is linear between endpoints.
    Check every mesh vertex in range and every edge crossing a rim abscissa.
    """
    rim_x, _, rim_z = rail.T
    require(np.all(np.diff(rim_x) > 0), 'non-monotone terminal rail')
    x, _, z = p.T
    within = (x >= rim_x[0]) & (x <= rim_x[-1])
    error = np.max(z[within] - np.interp(x[within], rim_x, rim_z))
    a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    for u, observed in zip(rim_x, rim_z):
        cut = (x[a] < u) & (x[b] > u)
        if cut.any():
            i, j = a[cut], b[cut]
            h = z[i] + (u-x[i])*(z[j]-z[i])/(x[j]-x[i])
            error = max(error, np.max(h) - observed)
    require(error < 1.e-7, 'a different part of the fabric leads')
    return error


def at(curve, q):
    """Piecewise linear q on the transverse edges, not a smooth spline."""
    return np.stack([np.interp(q, Q, col) for col in curve.T], axis=-1)


def dip(lateral, series):
    """Signed shortfall vs a chord evaluated at physical X, not at mean q."""
    return (np.interp(lateral[1::2], lateral[::2], series[::2]) - series[1::2])


def inset(p, tri, marks, lateral, offset):
    # Sample two actual opposing surfaces at fixed X and Z. Delta Z is
    # measured behind each mark's OWN leading point, not a common station.
    rays = np.zeros_like(marks)
    rays[:, 1] = 1.
    start = marks.copy()
    start[:, 2] -= offset
    base, roof = p[:, 1].min()-1., p[:, 1].max()+1.
    start[:, 1] = base
    low = base + first_hit(start, rays, p, tri)[0]
    start[:, 1] = roof
    high = roof - first_hit(start, -rays, p, tri)[0]
    require(np.all(high > low), 'open or missed section')
    return dict(behind_Z_U=offset, upper_Y_U=high, lower_Y_U=low,
                span_Y_U=high-low, upper_dip_U=dip(lateral, high),
                lower_rise_U=-dip(lateral, low), span_dip_U=dip(lateral, high-low))


def troughs(rail, marks, knots, sign):
    """Tuck controls and actual largest chord recess need not coincide."""
    result = []
    for j in range(1, len(knots), 2):
        lo, hi = knots[j-1], knots[j+1]
        q = np.r_[lo, Q[(Q > lo) & (Q < hi)], hi]
        span = at(rail, q)
        x = sign*span[:, 0]
        chord = np.interp(x, x[[0, -1]], span[[0, -1], 2])
        delta = chord - span[:, 2]
        k = delta.argmax()
        result.append(dict(tuck_q=knots[j], tuck_XYZ_U=marks[j],
                           peak_recess_q=q[k], peak_recess_XYZ_U=span[k],
                           peak_recess_Z_U=delta[k]))
    return result


def side_edges(p, tri, sign, z):
    """Both projected outer supports at the same Z, not the roll hinges."""
    a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    # A closed oriented mesh supplies both directions of every edge.
    use = (p[a, 2] <= z) & (z < p[b, 2])
    x, y = p[a[use]], p[b[use]]
    cut = x + (y-x)*((z-x[:, 2])/(y[:, 2]-x[:, 2]))[:, None]
    cut = np.vstack((cut, p[p[:, 2] == z]))
    across = sign*cut[:, 0]
    return dict(medial_XYZ_U=cut[across.argmin()], lateral_XYZ_U=cut[across.argmax()])


def side(vertices, faces, uv, sign, cut):
    p, tri, rows, topology = unwrap(vertices, faces, uv, sign)
    rail = p[rows[-1, 0]]
    gap = outline(p*[sign, 1., 1.], tri, rail*[sign, 1., 1.])
    heel = p[p[:, 1] < cut, 2].min()
    front = p[:, 2].max()
    require(rail[:, 2].max() == front, 'longest support off rim')

    # Apply the original angular labels only after recovering the 96-cycle.
    knots = np.sort(np.r_[CROWNS[:, 0], TUCKS[:, 0]])
    marks = at(rail, knots)
    x = marks[:, 0]*sign
    breaks = np.r_[-1., TUCKS[:, 0], 1.]
    where = at(rail, breaks)
    slope = np.diff(rail[:, 2])
    peak_ids = np.flatnonzero((slope[:-1] > 0.) & (slope[1:] < 0.)) + 1
    peaks = Q[peak_ids]
    maxima = [dict(q=Q[k], XYZ_U=rail[k], above_neighbours_U=[slope[k-1], -slope[k]])
              for k in peak_ids]
    regions = []
    for j, (lo, hi) in enumerate(zip(breaks, breaks[1:])):
        # On a clipped PL interval the maximum is at a knot or endpoint.
        support = np.r_[lo, Q[(lo < Q) & (Q < hi)], hi]
        samples = at(rail, support)
        m = samples[:, 2].argmax()
        center = marks[2*j]
        regions.append(dict(
            region=j+1, q_bounds=[lo, hi], center_q=knots[2*j],
            X_bounds_U=where[j:j+2, 0], center_XYZ_U=center,
            width_X_U=sign*(where[j+1, 0]-where[j, 0]),
            center_from_heel_U=center[2]-heel, setback_U=front-center[2],
            maximum_q=support[m], maximum_XYZ_U=samples[m],
            maximum_on_boundary=bool(m == 0 or m == len(support)-1),
            strict_interior_peak_q=peaks[(lo < peaks) & (peaks < hi)]))
    profile = p[rows]
    # q=+/-1 are hinges shared by the dorsal and plantar halves of each roll.
    # They are not guaranteed to be geometric extrema of a whole section.
    rolls = []
    for angle, (upper, lower) in zip(ROLLS, profile):
        up, down = at(upper, knots), at(lower, knots)
        rolls.append(dict(nominal_deg=angle,
                          medial_XYZ_U=upper[0], lateral_XYZ_U=upper[-1],
                          upper_dip_U=dip(sign*up[:, 0], up[:, 1]),
                          lower_rise_U=-dip(sign*down[:, 0], down[:, 1])))
    return dict(topology=topology, heel_Z_U=heel, front_Z_U=front, length_U=front-heel,
                rim_overshoot_U=gap, rim_XYZ_U=rail, underside_XYZ_U=profile[-1, 1],
                regions=regions, strict_local_maxima=maxima, mark_q=knots, mark_XYZ_U=marks,
                recess_Z_U=dip(x, marks[:, 2]), troughs=troughs(rail, marks, knots, sign),
                edges_at_mark_Z=[side_edges(p, tri, sign, z) for z in marks[:, 2]],
                rolls=rolls,
                insets=[inset(p, tri, marks, x, d) for d in (.5, 2.)])


def measure(path):
    scene = read_scene(path)
    parts = scene.sample()[1]
    found = [k for k in parts if scene.nodes[k][0].get('name') == 'Legs']
    require(len(found) == 1, 'missing or ambiguous Legs')
    node = scene.nodes[found[0]][0]
    cut = node.get('extras', {}).get('stocking_cut_m')
    require(cut is not None and abs(cut/UNIT - 71.) < .001, 'unrecognised ruler')
    v, t = parts[found[0]]
    prim = scene.source.doc['meshes'][node['mesh']]['primitives']
    require(len(prim) == 1 and 'TEXCOORD_0' in prim[0]['attributes'], 'missing atlas UVs')
    uv = scene.source.array(prim[0]['attributes']['TEXCOORD_0'])
    result = {key: side(v/UNIT, t, uv, sign, cut/UNIT)
              for key, sign in (('L', 1), ('R', -1))}
    return dict(schema='toe-curve/1', meters_per_U=UNIT, cut_Y_U=cut/UNIT,
                axes='Bind world XYZ: +X wearer left, +Y up, +Z forward. No ink shell.',
                design=dict(knots='[q, Gaussian width, weight] in medial-to-lateral order',
                            crowns=CROWNS, tucks=TUCKS, rim_q=Q,
                            mapping='sin(j*pi/48), j=-24..24, affine along mesh edges'),
                interpretation=[
                    'Measured object: continuous stocking. No open toe slits after exact XYZ weld.',
                    'Five authoring zones divided by four tuck knots, not five independent tips.',
                    'Outer bins include the turning sides; widths describe the rim, not digits.',
                    'No anatomical roots, digit lengths or internal clearances identified.',
                    'Marks alternate crown and tuck. Depth shortfalls use chords in physical X.',
                    'Positive recess = behind chord; negative = beyond it. A dip is not a hole.',
                    'Trough maxima are per adjacent crown pair. Q labels need not be extrema.',
                    'Edges at mark Z are outermost transverse supports, not digit boundaries.',
                    'Roll pairs use matched q, not common XZ. Insets use the same XZ for both hits.',
                    'Darker strokes can suggest divisions. No texture value used as geometric evidence.'
                ], sides=result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('glb', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    save(args.out, measure(args.glb))


if __name__ == '__main__':
    main()
