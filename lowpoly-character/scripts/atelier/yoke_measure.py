"""Orthographic sleeve-root gauge. Blender: -b FILE -P yoke_measure.py --
--frames 121:360 --out yoke.json --svg yoke.svg. In-process: Yoke().sample('L', 0).

World sheet units (2 mm). Points are [u outward, z up, d toward viewer].
Use only the projected garments, excluding outlines, hair, arms below the
upper sleeve and colour. This measures a silhouette, not surface contact.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np


STEP = .25
ANGLES = (0, -20, 20)


def _section(points, faces, stations):
    """Union vertical intervals of projected triangles, not a convex hull.

    Return [bottom Z, depth, top Z, depth] of the widest connected interval.
    A projected fold is never allowed to bridge an empty strip.
    """
    tri = points[faces]
    order = tri[:, :, 0].argsort(axis=1)
    a, b, c = tri[np.arange(len(tri))[:, None], order].transpose(1, 0, 2)
    start = stations.searchsorted(a[:, 0], side='right')
    stop = stations.searchsorted(c[:, 0], side='right')
    count = stop-start
    rows = np.repeat(np.arange(len(tri)), count)
    idx = np.arange(len(rows)) + np.repeat(stop-np.cumsum(count), count)
    out = np.full((len(stations), 4), np.nan)
    if not len(idx):
        return out
    x = stations[idx, None]
    a, b, c = a[rows], b[rows], c[rows]

    def at(p, q):
        t = (x-p[:, :1])/(q[:, :1]-p[:, :1])
        return p[:, 1:] + t*(q[:, 1:]-p[:, 1:])

    v = at(a, c)
    w = at(b, np.where(x <= b[:, :1], a, c))
    low = np.where(v[:, :1] < w[:, :1], v, w)
    high = np.where(v[:, :1] < w[:, :1], w, v)
    k = np.lexsort((low[:, 0], idx))
    low, high, idx = low[k], high[k], idx[k]
    # Separate scanlines numerically so cumulative maxima reset per station.
    shift = idx * (np.ptp(points[:, 1])+1.)
    roof = np.maximum.accumulate(high[:, 0]+shift)
    first = np.flatnonzero(np.r_[True, low[1:, 0]+shift[1:] > roof[:-1]+1e-7])
    last = np.r_[first[1:]-1, len(idx)-1]
    upper = np.maximum.accumulate(np.where(high[:, 0]+shift == roof, np.arange(len(idx)), -1))[last]
    width = high[upper, 0]-low[first, 0]
    # Last write per station would be ambiguous; choose the longest run explicitly.
    by_width = np.lexsort((-width, idx[first]))
    keep = by_width[np.r_[True, np.diff(idx[first][by_width]) != 0]]
    out[idx[first[keep]]] = np.column_stack((low[first[keep]], high[upper[keep]]))
    return out


def _evaluated(scene):
    graph = bpy.context.evaluated_depsgraph_get()
    parts = {}
    # Studio angles are relative to the body. Do not classify the opposite
    # shoulder as the near one during the second half of a Root revolution.
    rig=scene.objects.get('ArmGuide')
    unturn=None
    if rig and rig.get('kinetic_version')==15:
        root=rig.pose.bones['Root']
        unturn=np.asarray((root.matrix@root.bone.matrix_local.inverted()).to_3x3())
    for name in ('Torso', 'Collar', 'Sleeves'):
        ob = scene.objects[name].evaluated_get(graph)
        if any(m.name.startswith('Outline') and m.show_viewport for m in ob.modifiers):
            raise ValueError('Turn off the outline hull before measuring')
        mesh = ob.data
        co = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get('co', co.ravel())
        mat = np.array(ob.matrix_world, dtype=float)
        v = (co @ mat[:3, :3].T + mat[:3, 3]) / .002
        if unturn is not None:
            v=v@unturn
        f = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get('vertices', f.ravel())
        if name == 'Sleeves':
            # The authored cap is rings 0–4. Include the next four carriers,
            # but never count an upturned forearm as shoulder material.
            if len(v) != 2*23*40:
                raise ValueError('Expected two 23 x 40 sleeves')
            for side, base in (('L', 0), ('R', 23*40)):
                ids = f-base
                parts[side] = v[base:base+9*40], ids[((ids >= 0) & (ids < 9*40)).all(1)]
        else:
            parts[name] = v, f
    return parts


def angle(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def turn(p, i):
    return angle(p[i]-p[i-1], p[i+1]-p[i])


def slopes(x, y, centre):
    lines = []
    for side in (-1, 1):
        dx = side*(x-centre)
        ok = (dx >= 4) & (dx <= 28)
        lines.append(np.polyfit(x[ok], y[ok], 1)[0])
    return float(np.ptp(np.degrees(np.arctan(lines))))


def sleeve_turn(side, yaw, pitch=1.):
    """Sample the animated tangents on both sides of each painted ring."""
    from master import M, frame
    from lens import AXES
    from sleeve import panels, seam_u
    sign = 1 if side == 'L' else -1
    ob = bpy.data.objects['Sleeves'].evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ob.data
    if len(mesh.vertices) != 1840:
        raise ValueError('Disable the outline hull; use original 2 x 23 x 40 sleeves')
    xyz = np.array([tuple(ob.matrix_world @ v.co) for v in mesh.vertices]) / .002
    base = 0 if side == 'L' else 920
    g = xyz[base:base+920].reshape(23, 40, 3)
    tr = np.array([tuple(t.vertices) for t in mesh.loop_triangles])-base
    tr = tr[(tr.min(1) >= 0) & (tr.max(1) < 400)]
    a, b, c = g.reshape(-1, 3)[tr].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    def fold(i, j):
        hit = (tr == 40*i+j).any(1) & (tr == 40*i+(j+1)%40).any(1)
        return angle(*normals[hit])

    # Exact centre of the narrow painted thread in sleeve._satin. A seam
    # is not assumed to be the brightest pixel, which changes under shading.
    v = panels()[0][1]
    phase = 40*seam_u(v)
    j = phase.astype(int)
    ix = np.arange(len(v))
    line = g[ix,j] + (phase-j)[:,None]*(g[ix,j+1]-g[ix,j])
    centres = g.mean(1)
    rot = frame(M.band(yaw, pitch, 0)) @ AXES.T
    def screen(points):
        q = (points - [55*sign, -5, 636]) @ rot.T
        q *= 667/118
        return q + [333., 268., 0.]

    def phase_turn(i):
        # Differentiate the actual paint path through the two triangles
        # incident on its ring edge. Both tangents run toward increasing v.
        a = i*40+j[i]
        ids = tr[(tr==a).any(1) & (tr==a+1).any(1)]
        param = np.stack((ids%40, v[ids//40]), axis=2)
        p = g.reshape(-1,3)[ids]
        du = 40*(-.018*np.pi*np.cos(np.pi*v[i])+.036*v[i])
        dv = np.broadcast_to(np.array([du,1.]), (len(ids),2))[...,None]
        bary = np.linalg.solve((param[:,1:]-param[:,:1]).transpose(0,2,1), dv)
        tangent = ((p[:,1:]-p[:,:1])*bary).sum(1)
        return angle(*(tangent @ rot.T * [1.,1.,0.]))

    scr, thread = screen(g), screen(line)
    # Use the projected upper envelope of the triangles near the crown.
    col = scr[5,:,1].argmin()
    peak = scr[5,col]
    edges = scr.reshape(-1,3)[tr[:, [0,1,1,2,2,0]]].reshape(-1, 2, 3)
    l, r = edges.transpose(1,0,2)
    xs = np.arange(-28,29)+peak[0]
    roof = []
    for x in xs:
        cut = (l[:,0] < x) != (r[:,0] < x)
        p, q = l[cut], r[cut]
        roof.append((p[:,1]+(x-p[:,0])*(q[:,1]-p[:,1])/(q[:,0]-p[:,0])).min())

    rows = {}
    for i in range(3, 9):
        rows[str(i)] = dict(
            axis=turn(centres, i), glint3=turn(line, i),
            glint2=turn(thread*[1.,1.,0.], i),
            glint_tangent=phase_turn(i),
            crown2=turn(scr[:,col]*[1.,1.,0.], i),
            thread_col=round(phase[i], 4), thread_xy=thread[i,:2].round(3).tolist(),
            dihedral_thread=fold(i, j[i]),
            dihedral_crown=max(fold(i, k%40) for k in range(col-1,col+1)),
            dihedral_lower=max(fold(i, k) for k in (22,23,24)))
    return dict(side=side, yaw=yaw, pitch=pitch, crown_col=int(col),
                crown5_xy=peak[:2].round(3).tolist(), crown5_fit_deg=slopes(xs,np.array(roof),peak[0]),
                rows=rows)


def moments():
    """Match the two user views and the intervening high reach."""
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import sculpt  # shared rest-space functions
    from yoke_plate import NEAR
    yoke=Yoke()
    scene=yoke.scene
    draws=[]
    for f,side,yaw in ((160,'R',-6.107),(178,'R',-NEAR),(303,'L',NEAR)):
        scene.frame_set(f)
        report=sleeve_turn(side,yaw)
        report.update(frame=f,frontal=yoke.sample(side),oblique=yoke.sample(side,yaw))
        draws.append(report)
    return dict(units='Drawing units of 2 mm; angles in degrees. Ring indices start at zero.',
                method='glint_tangent is the turn of the designed thread in screen space on '
                       'either side of each triangle edge. crown5_fit_deg is the change in '
                       'slope of the upper sleeve over two 4 to 28 px windows at 667 x 537. '
                       'Frontal and oblique profiles use yaw only, no pitch; gap compares '
                       'the two widest separate projected intervals, not a visibility mask.',
                rows=draws)


class Yoke:
    def __init__(self):
        self.scene = bpy.context.scene

    def sample(self, side, yaw=0):
        return self.profile(_evaluated(self.scene), side, yaw)[0]

    def profile(self, parts, side, yaw):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        sign = {'L': 1, 'R': -1}[side]
        basis = np.array([[sign*c, -sign*s, 0], [0, 0, 1], [-s, -c, 0]])
        projected = [(parts[k][0] @ basis.T, parts[k][1]) for k in ('Torso', 'Collar', side)]
        body_edge, lip = [v[:, 0].max() for v, _ in projected[:2]]
        if lip <= body_edge:
            raise ValueError('Cape does not project beyond torso')
        # Both interval endpoints are sampled, plus regular interior stations.
        sleeve = projected[2][0]
        u = np.unique(np.r_[np.arange(body_edge-30, sleeve[:, 0].max(), STEP), body_edge, lip])
        body, cape, arm = [_section(v, f, u) for v, f in projected]
        zone = np.flatnonzero((u >= body_edge) & (u <= lip))
        thickness = arm[:, 2]-arm[:, 0]
        i = zone[np.argmin(np.nan_to_num(thickness[zone], nan=0.))]
        separation = cape[zone, 0]-arm[zone, 2]
        j = zone[np.nanargmax(separation)]
        gap = max(0., cape[j, 0]-arm[j, 2])
        # Only an outward rise after the dip is a V-shaped notch. A sleeve
        # simply sloping down past a projecting cape lip has no such rise.
        outside = np.flatnonzero((u >= lip) & np.isfinite(arm[:, 2]))
        top = arm[outside, 2]
        notch = np.minimum(cape[zone[-1], 0], np.maximum.accumulate(top[::-1])[::-1])-top
        # When the projected cape extends beyond the first nine sleeve
        # rings, no exposed roof is available for a rise/depression pair.
        # Preserve the zero thickness at the lip and report the overhang.
        trough = outside[notch.argmax()] if len(outside) else None
        overhang = max(0.,lip-sleeve[:,0].max())
        # Interpolate the sign change, rather than counting entire sample cells.
        a, b = separation[:-1], separation[1:]
        fraction = np.divide(np.maximum(a, b), abs(a-b), out=(a > 0).astype(float), where=a != b)
        observable = np.isfinite(a) & np.isfinite(b)
        span = float(np.diff(u[zone])[observable] @ np.clip(fraction[observable], 0, 1))
        # The change of lower outline from torso to sleeve locates the axilla.
        under = body[:, 0]-arm[:, 0]
        changes = np.flatnonzero((under[:-1] <= 0) & (under[1:] > 0))
        axilla = None
        if len(changes):
            k = changes[-1]
            t = -under[k]/(under[k+1]-under[k])
            axilla = [u[k]+t*(u[k+1]-u[k]), arm[k, 0]+t*(arm[k+1, 0]-arm[k, 0])]

        def point(row, index, col):
            z, d = row[index, col:col+2]
            return [u[index], z, d] if np.isfinite(z) else None

        row = dict(frame=self.scene.frame_current, side=side, yaw=yaw, corridor=[body_edge, lip],
                   width=float(np.nan_to_num(thickness[i])), station_u=u[i], top=point(arm, i, 2),
                   under=point(arm, i, 0), axilla_uz=axilla, gap=gap, gap_span=span,
                   lip=point(cape, j, 0), gap_base=point(arm, j, 2),
                   overhang=overhang, roof_visible=bool(len(outside)),
                   notch=max(0., notch.max(initial=0.)),
                   trough=point(arm, trough, 2) if trough is not None else None)
        return row, (u, body, cape, arm)


def _plate(path, panels):
    """Plot the measured scanlines themselves; not a render or material preview."""
    height = 93+364*len(panels)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{height}" '
           'font-family="Arial,sans-serif" fill="#312e3c">',
           f'<rect width="1320" height="{height}" fill="#faf8f3"/>',
           '<text x="30" y="36" font-size="23">MIDOLAN   /   Shoulder projection     +u outward     1 unit = 2 mm</text>',
           '<text x="30" y="65" font-size="16" fill="#007c76">Vertical sleeve span</text>',
           '<text x="246" y="65" font-size="16" fill="#cb403a">Cape gap / notch</text>',
           '<text x="453" y="65" font-size="16" fill="#3265b1">Underarm fork</text>',
           '<text x="650" y="65" font-size="16">Dark: cape    /    Plum: sleeve    /    Gray: torso    /    No hair or outline</text>']
    for line, poses in enumerate(panels):
        for col, (r, (u, body, cape, arm)) in enumerate(poses):
            x0 = r['corridor'][1]
            def xy(x, z):
                return f'{186+5*(x-x0):.2f},{56+5*(664-np.clip(z,612,664)):.2f}'

            def strip(lower, upper, color, mask):
                keep = np.flatnonzero(mask & np.isfinite(lower) & np.isfinite(upper))
                for idx in np.split(keep, np.flatnonzero(np.diff(keep) > 1)+1):
                    if not len(idx):
                        continue
                    pts = [xy(u[i], upper[i]) for i in idx] + [xy(u[i], lower[i]) for i in idx[::-1]]
                    svg.append(f'<polygon points="{" ".join(pts)}" fill="{color}"/>')

            depth = f'{r["top"][2]:+.2f}' if r['top'] else 'n/a'
            svg += [f'<g transform="translate({20+434*col} {80+364*line})">',
                    '<rect width="416" height="350" fill="#f2eef5"/>',
                    f'<text x="14" y="29" font-size="19">F{r["frame"]}  /  {r["side"]}     {r["yaw"]:+d} deg</text>',
                    f'<text x="212" y="29" font-size="14">u {r["station_u"]:.2f}   d(top) {depth}</text>']
            visible = (u >= x0-37) & (u <= x0+46)
            for band, color in ((body, '#b3a8bd'), (arm, '#786182'), (cape, '#342e42')):
                strip(band[:, 0], band[:, 2], color, visible)
            strip(arm[:, 2], cape[:, 0], '#ff7060', visible & (arm[:, 2] < cape[:, 0]))
            for a, b, color in (('top', 'under', '#39e5cb'), ('lip', 'gap_base', '#f3483f')):
                if r[a] and r[b] and (a == 'top' or r['gap'] > 0):
                    p, q = [xy(*r[k][:2]) for k in (a, b)]
                    svg.append(f'<path d="M{p} L{q} M{p} h-6 h12 M{q} h-6 h12" stroke="{color}" stroke-width="2.5"/>')
            if r['notch'] > 0:
                x, z = xy(*r['trough'][:2]).split(',')
                svg.append(f'<circle cx="{x}" cy="{z}" r="3" fill="#f3483f" stroke="#fff"/>')
            if r['axilla_uz'] and 612 <= r['axilla_uz'][1] <= 664:
                x, z = xy(*r['axilla_uz']).split(',')
                svg.append(f'<circle cx="{x}" cy="{z}" r="4" fill="#397ef1" stroke="#fff"/>')
            svg.append(f'<text x="14" y="338" font-size="16">Span {r["width"]:.2f}    Gap {r["gap"]:.2f}    Notch {r["notch"]:.2f}</text></g>')
    path.write_text('\n'.join(svg+['</svg>']), encoding='utf-8')


def scan(start, end, sides=('L', 'R'), svg=None):
    gauge = Yoke()
    scene = gauge.scene
    original = scene.frame_current, scene.frame_subframe
    rows, thin, dips, panels = [], {}, {}, {}
    try:
        for frame in range(start, end+1):
            scene.frame_set(frame)
            parts = _evaluated(scene)
            for side in sides:
                group = [gauge.profile(parts, side, angle) for angle in ANGLES]
                if frame == 303 and side == 'L':
                    panels['303'] = group
                for r, _ in group:
                    rows.append(r)
                    key = f'{side}/{r["yaw"]}'
                    if key not in thin or r['width'] < thin[key]['width']:
                        thin[key] = r
                    if key not in dips or r['notch'] > dips[key]['notch']:
                        dips[key] = r
                if svg:
                    narrow = min(r['width'] for r, _ in group)
                    depth = max(r['notch'] for r, _ in group)
                    if side not in panels or narrow < min(r['width'] for r, _ in panels[side]):
                        panels[side] = group
                    key = 'deep'+side
                    if depth > 0 and (key not in panels or depth > max(r['notch'] for r, _ in panels[key])):
                        panels[key] = group
    finally:
        scene.frame_set(original[0], subframe=original[1])
    if svg:
        svg.parent.mkdir(exist_ok=True, parents=True)
        keys = ('303', *sides, 'deepL', 'deepR')
        unique = {(panels[k][0][0]['frame'], panels[k][0][0]['side']): panels[k]
                  for k in keys if k in panels}
        _plate(svg, unique.values())
    return dict(units='2 mm; u outward, z up, d toward viewer; yaw degrees relative to root; orthographic',
                step=STEP, method='Torso outer edge to cape outer lip; min of widest connected '
                'projected sleeve run, rings 0-8. Gap = cape underside minus sleeve roof, '
                'positive only. Notch requires sleeve roof to rise again outward. '
                'Roof visible only where the measured sleeve projects beyond the cape. '
                'Overhang = cape lip past the last of those nine rings. '
                'Axilla is the lower-envelope fork, not a gap penalty.',
                thinnest=thin, deepest=dips, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moments',action='store_true',help='F160, F178 and F303 with painted meridian turns')
    parser.add_argument('--frames', default='121:360')
    parser.add_argument('--side', choices=('L', 'R', 'both'), default='both')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--svg', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    limits = [int(v) for v in args.frames.split(':')]
    if args.out.suffix.lower() != '.json' or (args.svg and args.svg.suffix.lower() != '.svg'):
        parser.error('Specify .json and optionally .svg')
    view = bpy.context.scene
    original = view.frame_current, view.frame_subframe
    hulls = [mod for k in ('Torso','Collar','Sleeves') for mod in view.objects[k].modifiers
             if mod.name.startswith('Outline') and mod.show_viewport]
    try:
        for mod in hulls:
            mod.show_viewport = False
        bpy.context.view_layer.update()
        data = moments() if args.moments else scan(
            limits[0], limits[-1], 'LR' if args.side == 'both' else args.side, args.svg)
    finally:
        for mod in hulls:
            mod.show_viewport = True
        view.frame_set(original[0],subframe=original[1])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
    print('YOKE',len(data['rows']),'samples',args.out)
