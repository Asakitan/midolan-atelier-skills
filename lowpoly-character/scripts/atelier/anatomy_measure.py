"""python -B anatomy_measure.py cage.json --out report.json

Read the +X standing control cage from topology_source.py. Never weld by
position or split by UV seam. Coordinates are final sheet units (2 mm).
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json

import numpy as np


def closed_fan(link):
    """A closed manifold vertex has one cycle, not two fans touching at a point."""
    if not link or any(len(adjacent) != 2 for adjacent in link.values()):
        return False
    stack, visited = [next(iter(link))], set()
    while stack:
        i = stack.pop()
        if i not in visited:
            visited.add(i)
            stack.extend(link[i] - visited)
    return len(visited) == len(link)


def topology(cage):
    links = [defaultdict(set) for _ in cage['vertices']]
    edges, counts = Counter(), Counter()
    for face in cage['faces']:
        if len(face) not in (3, 4) or len(set(face)) != len(face) or min(face) < 0 or max(face) >= len(links):
            raise ValueError(f'Invalid triangle/quad indices: {face}')
        counts[len(face)] += 1
        for a, v, b in zip(face[-1:]+face[:-1], face, face[1:]+face[:1]):
            edges[min(v, b), max(v, b)] += 1
            links[v][a].add(b)
            links[v][b].add(a)
    valence = Counter(map(len, links))
    V, E, F = len(links), len(edges), len(cage['faces'])
    return dict(V=V, E=E, F=F, euler=V-E+F, triangles=counts[3], quads=counts[4],
                boundary_edges=sum(n == 1 for n in edges.values()),
                nonmanifold_edges=sum(n != 2 for n in edges.values()),
                nonmanifold_vertices=sum(not closed_fan(link) for link in links),
                non4_vertices=V-valence[4], valence_counts=dict(sorted(valence.items())))


def cut(segments, axis, value):
    """Intersect a stack of directed edges with an axis-aligned plane."""
    a, b = segments[:, 0], segments[:, 1]
    hit = (a[:, axis] < value) != (b[:, axis] < value)
    a, b = a[hit], b[hit]
    t = (value-a[:, axis]) / (b[:, axis]-a[:, axis])
    return a + (b-a)*t[:, None]


def foot(cage):
    xyz = np.asarray(cage['vertices'], float)
    ankle = 71. + 1e-4  # Include the fitted inspection loop despite float32 storage.
    points = xyz[xyz[:, 2] <= ankle]
    heel, tip = points[:, 1].max(), points[:, 1].min()
    # The 0–2 quad diagonal is for interpolating sections only, never for valence.
    indices = [[f[0], f[i], f[i+1]] for f in cage['faces'] for i in range(1, len(f)-1)]
    tri = xyz[indices]
    tri = tri[tri[:, :, 2].max(axis=1) <= ankle]
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2, 3)
    stations = []
    for fraction in (.15, .30, .40, .50, .55, .60, .70, .90):
        y = heel - fraction * (heel-tip)
        p = cut(edges, 1, y)
        lines = p.reshape(-1, 2, 3)
        # Clip the width ruler below the ankle; retain new edge intersections.
        low = np.vstack((p[p[:, 2] <= 20], cut(lines, 2, 20)))
        x0, x1 = low[:, 0].min(), low[:, 0].max()
        a, b = x0+(x1-x0)/3, x1-(x1-x0)/3
        medial = np.vstack((low[low[:, 0] <= a], cut(lines, 0, a)))
        lateral = np.vstack((low[low[:, 0] >= b], cut(lines, 0, b)))
        stations.append(dict(fraction=fraction, y=y, span_x=[x0, x1],
                             medial_z=medial[:, 2].min(), lateral_z=lateral[:, 2].min(),
                             lowest_z=low[:, 2].min(), upper_z=p[:, 2].max(),
                             full_width_x=np.ptp(p[:, 0])))
    return dict(heel_y=heel, tip_y=tip, length_y=heel-tip, ground_min_z=points[:, 2].min(),
                method='Heel to toe along -Y below Z=71. At each station use the X span below '
                       'Z=20. Minimum Z in lower-X (medial) and higher-X (lateral) thirds '
                       'relative to floor Z=0. upper_z and full_width_x use the full section '
                       'up to Z=71. Quads split on 0-2 for interpolation only.',
                stations=stations)


def measure(source):
    cage = json.loads(source.read_text(encoding='utf-8'))
    return dict(source=cage['source'], units='+X side, world sheet units (2 mm); X right, Y back, Z up',
                Hands=topology(cage['Hands']), Legs=topology(cage['Legs']), foot=foot(cage['Legs']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cage', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.cage.resolve() == args.out.resolve():
        parser.error('Input and output must differ')
    report = measure(args.cage)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
