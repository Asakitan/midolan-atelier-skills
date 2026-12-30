"""Measure the dressed standing GLB in world mm, not the pre-fit pattern.

python -B tailor_measure.py model.glb [--out measurements.json]
X right, Y back, Z up. The two halves are named by image X, not anatomy.
These are cut and projection measurements, not a fit or beauty score.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from inspect_glb import GLB, instances, mesh_geometry, surfaces


def cut(faces, axis, value):
    """Each straddling triangle contributes one segment (two ordered ends)."""
    below = faces[..., axis] < value
    hit = below != np.roll(below, -1, axis=1)
    a, b = faces[hit], np.roll(faces, -1, axis=1)[hit]
    return a + (b-a) * ((value-a[:, axis]) / (b[:, axis]-a[:, axis]))[:, None]


# Fixed stations from the two side views registered on the belt (Z − 8).
# X is halfway across the fitted white field at the *same ten heights*.
# Retain this ruler across versions; no target depths are used by the measurement.
SEAM_Z = np.array([578.,582.,586.,592.,596.,602.,610.,612.,618.,624.])
SEAM_X = np.array([12.85,13.93,14.86,16.,16.59,17.24,17.72,17.77,17.80,17.65])


def registered(torso, sign=1):
    """Actual GLB shirt, in mm. Fit the horizontal bow in side projection.

    Hold both endpoints. This curve follows changing X, unlike a planar
    vertical section. Do not include studs or ruffles in its front envelope.
    """
    points=[]
    for x,z in zip(sign*SEAM_X*2,SEAM_Z*2):
        span=cut(torso,2,z).reshape(-1,2,3)
        crossings=cut(span,0,x)
        if not len(crossings):
            raise ValueError(f'Missing front cloth at X={x:g}, Z={z:g} mm')
        points.append(crossings[crossings[:,1].argmin()])
    points=np.asarray(points)
    t=(SEAM_Z-SEAM_Z[0])/np.ptp(SEAM_Z)
    k=4*t*(1-t)
    y=points[:,1]
    delta=(1-t)*y[0]+t*y[-1]-y
    sag=k@delta/(k@k)
    return dict(points_mm=points.tolist(),fitted_sag_mm=float(sag),
                residual_rms_mm=float(np.sqrt(np.mean((delta-sag*k)**2))))


def chest(parts):
    # Ignore the bow, ruffles and buttons. Measure the underlying shirt alone.
    cloth = parts['Torso']
    bottom, top = parts['Skirt'][..., 2].max(), parts['Collar'][..., 2].min()
    height = (bottom + top) / 2
    half = np.ptp(cut(cloth, 2, height)[:, 0]) / 2

    def arc(axis, value, lo, hi):
        segments = cut(cloth, axis, value).reshape(-1, 2, 3)
        points = []
        for station in (lo, (lo + hi) / 2, hi):
            hits = cut(segments, 2-axis, station)
            points.append(hits[hits[:, 1].argmin()])
        a, o, b = points
        # Signed perpendicular offset of O from AB; positive bulges forward.
        chord = b - a
        front = np.zeros(3)
        front[2-axis], front[1] = chord[1], -chord[2-axis]
        front /= np.linalg.norm(front)
        sag = float((o-a) @ front)
        # A profile is polygonal. Its greatest forward bow need not be at
        # the middle station; measure the endpoints of every cut segment.
        p = segments.reshape(-1, 3)
        p = np.vstack((a, p[(p[:, 2-axis] > lo) & (p[:, 2-axis] < hi)], b))
        offsets = (p-a) @ front
        peak = int(offsets.argmax())
        # 4 * triangle area / (|AO| |OB| |AB|), from mm^-1 to m^-1.
        k = 2000 * sag / (math.dist(a, o) * math.dist(o, b))
        return dict(points_mm=np.array(points).tolist(), sag_mm=sag, curvature_per_m=k,
                    peak_sag_mm=offsets[peak], peak_mm=p[peak].tolist())

    return dict(half_panel_guide=[registered(cloth,sign) for sign in (-1,1)],
                vertical=[arc(0, x*half, bottom, top) for x in (-.5, 0., .5)],
                horizontal=arc(2, height, -.75*half, .75*half))


def cuff_rims(tri):
    """Walk both actual cuff boundaries after welding Blender's split UVs.

    With a tilted seam, slicing a few percent below the top leaves a broken
    arc; its apparent width and centre are not a usable cross-section.
    """
    vertices, ids=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(-1,3)
    pairs=np.stack((ids,np.roll(ids,1,axis=1)),-1).reshape(-1,2)
    edges,n=np.unique(np.sort(pairs,axis=1),axis=0,return_counts=True)
    neighbours={}
    for a,b in edges[n==1]:
        neighbours.setdefault(a,set()).add(b)
        neighbours.setdefault(b,set()).add(a)
    if any(len(v)!=2 for v in neighbours.values()):
        raise ValueError('Branched or broken cuff edge')
    loops=[]
    while neighbours:
        start=min(neighbours)
        path=[start]
        while True:
            a=path[-1]
            b=min(neighbours[a])
            path.append(b)
            for i,j in ((a,b),(b,a)):
                neighbours[i].remove(j)
                if not neighbours[i]:
                    del neighbours[i]
            if b==start:
                break
        loops.append(vertices[path])
    if len(loops)!=2:
        raise ValueError('Expected the binding and the turned-under rim')
    return sorted(loops,key=lambda a:-a[:-1,2].mean())


def sleeve(tri, stations):
    """Trace section-box centres, not the mean of unevenly sampled vertices."""
    z = tri[..., 2]
    centres, spans = [], []
    for t in stations:
        section = cut(tri, 2, z.max()-t*np.ptp(z))
        centres.append((section.min(0)+section.max(0)) / 2)
        spans.append(np.ptp(section[:, :2], axis=0))
    a, b = np.diff(centres, axis=0)
    angle = math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), a @ b))
    # A puff sleeve often reaches its maximum between the bend probes.
    width, height = max((np.ptp(cut(tri, 2, h)[:, 0]), h) for h in np.unique(z)[1:])
    return dict(from_top=stations, centres_mm=np.array(centres).tolist(),
                width_depth_mm=np.array(spans).tolist(), bend_deg=angle,
                peak_width_mm=width, peak_width_z_mm=height)


def fingertips(hand, cuff):
    # Local minima on the welded glove. No finger names or topology indices.
    pts, ids = np.unique(hand.reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    z = pts[:, 2]
    neighbour = np.full(len(pts), np.inf)
    for step in (-1, 1):
        np.minimum.at(neighbour, ids, z[np.roll(ids, step, axis=1)])
    tips = pts[z < neighbour]
    result = []
    for p in tips[np.argsort(tips[:, 1])]:
        edge = cut(cuff, 0, p[0])
        # Signed vertical clearance in front projection, not visibility.
        drop = float(edge[:, 2].min() - p[2]) if len(edge) else None
        result.append(dict(tip_mm=p.tolist(), below_cuff_mm=drop))
    return result


def foot(tri, side):
    """Jurca et al. (2019), Fig. 1 A/B: outline below 30 mm, no ankle."""
    # Clip triangle edges and include new edges on the cut plane. Fold both
    # sides into local coordinates increasing laterally and toward the toes.
    base = tri[tri[..., 2].min(1) <= 30]
    a, b = base.reshape(-1, 3), np.roll(base, -1, axis=1).reshape(-1, 3)
    inside = (a[:, 2] <= 30) & (b[:, 2] <= 30)
    crosses = (a[:, 2] < 30) != (b[:, 2] < 30)
    rim = cut(base, 2, 30)
    lower = np.where(a[crosses, 2:3] < 30, a[crosses], b[crosses])
    edges = np.concatenate((np.stack((a[inside], b[inside]), 1),
                            np.stack((lower, rim), 1), rim.reshape(-1, 2, 3)))
    xy = edges[..., :2] * [side, -1]
    # Align the 50% heel point at 10% length with the point measured
    # 40% from the medial side at 66% length. Positive yaw points outward.
    yaw = 0.
    for _ in range(20):
        c, s = math.cos(yaw), math.sin(yaw)
        uv = xy @ [[c, s], [-s, c]]
        origin, length = uv[..., 1].min(), np.ptp(uv[..., 1])
        uv[..., 1] = (uv[..., 1]-origin) / length
        heel = cut(uv, 1, .10)[:, 0]
        fore = cut(uv, 1, .66)[:, 0]
        error = fore.min()+.4*np.ptp(fore) - (heel.min()+heel.max())/2
        if abs(error) < 1e-5:
            break
        yaw += math.atan2(error, .56*length)
    else:
        raise ValueError('Foot axis did not converge for the standing outline')

    def band(start):
        inner = uv[..., 0][(uv[..., 1] >= start) & (uv[..., 1] <= .80)]
        return np.r_[inner, cut(uv, 1, start)[:, 0], cut(uv, 1, .80)[:, 0]]

    width = band(.50).max() - band(.65).min()
    ground = uv[..., 1][abs(edges[..., 2]) <= .001]
    return dict(length_mm=length, width_mm=width, width_over_length=width/length,
                outward_deg=math.degrees(yaw), lowest_z_mm=tri[..., 2].min(),
                contact_extent=[ground.min(), ground.max()] if ground.size else [])


def measure(path):
    glb = GLB(Path(path))
    materials = surfaces(glb)[1]
    parts, errors = {}, []
    for _, node, world, _ in instances(glb.doc):
        name = node.get('name')
        if name in ('Torso', 'Skirt', 'Collar', 'Sleeves', 'Cuffs', 'Hands', 'Legs'):
            _, tri = mesh_geometry(glb, node, world, materials, errors)
            parts[name] = tri[..., [0, 2, 1]] * [1000., -1000., 1000.]
    if errors:
        raise ValueError('; '.join(errors))
    sides = {}
    for sign, label in ((-1, 'negative_x'), (1, 'positive_x')):
        sleeves, cuffs, hands, legs = [
            t[sign*t[..., 0].mean(axis=1) > 0]
            for t in (parts[k] for k in ('Sleeves', 'Cuffs', 'Hands', 'Legs'))]
        top,inner=cuff_rims(cuffs)
        z=cuffs[...,2]
        a,b=(z.max()-np.array([top[:,2].min(),inner[:,2].max()]))/np.ptp(z)
        if a>=b:
            raise ValueError('No complete horizontal cuff section')
        stations=(a+(b-a)*np.array([.1,.5,.9])).tolist()
        joined=set(map(tuple,sleeves.reshape(-1,3))) & set(map(tuple,top))
        sides[label] = dict(sleeve=sleeve(sleeves, [.1, .5, .9]),
                            binding=dict(count=len(top)-1, shared_points=len(joined),
                                         length_mm=np.linalg.norm(np.diff(top,axis=0),axis=1).sum(),
                                         width_mm=np.ptp(top[:,0]),
                                         z_range_mm=[top[:,2].min(),top[:,2].max()]),
                            cuff=sleeve(cuffs, stations),
                            fingertips_front_to_back=fingertips(hands, cuffs), foot=foot(legs, sign))
    return dict(file=Path(path).name, world='mm: X right, Y back, Z up; 2 mm per sheet unit',
                torso=chest(parts), sides=sides)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(measure(args.glb), indent=2, allow_nan=False)
    if args.out:
        if args.out.resolve() == args.glb.resolve():
            parser.error('Output must differ from input')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data+'\n', encoding='utf-8')
    else:
        print(data)
