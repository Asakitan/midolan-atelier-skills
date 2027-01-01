"""Read the v016b garment envelope, not a rest-cage recipe or a barefoot scan.

    python sole_shape.py MODEL.glb --out NEW.json

Use the paired skills' numerical environment. The 'Legs' adapter and metric
scale are specific to this delivered character. No project assets are written.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PAIR = HERE.parents[1]
sys.path[:0] = [str(PAIR/'anime-character-drawing/scripts'), str(PAIR/'lowpoly-character/scripts')]
from charbuild.delivery import read_scene
from charbuild.observatory import save
from charbuild.surfaces import closest_point, first_hit
from charbuild.visibility import closed_surface, section

METRES = .002


def _legs(path):
    scene = read_scene(path)
    _, parts = scene.sample()
    nodes = [i for i in parts if scene.nodes[i][0].get('name') == 'Legs']
    if len(nodes) != 1:
        raise ValueError('Expected one v016b Legs mesh in the default scene')
    p, f = parts[nodes[0]]
    p = p / METRES
    # Shared ground and actual sagittal plane. Never recenter the two feet.
    floor = p[:,1].min()
    p[:,1] -= floor
    if np.any(p[f,0].min(1) * p[f,0].max(1) <= 0):
        raise ValueError('This adapter needs two disjoint legs on opposite sides of X=0')
    out = {}
    for side, sign in [('R',-1), ('L',1)]:
        tri = f[p[f[:,0],0]*sign > 0]
        # UV splits may repeat positions. Exact welding does not smooth shape.
        q, ids = np.unique(p[tri.ravel()], axis=0, return_inverse=True)
        faces = ids.reshape(-1,3)
        stats = closed_surface(faces, len(q))
        if stats['unpaired'] or stats['euler'] != 2:
            raise ValueError('Expected one closed stocking per side after exact seam welding')
        out[side] = (q, faces)
    return out, dict(node=nodes[0], name='Legs', triangles=len(f), exported_vertices=len(p),
                     ground_before_subtraction_U=floor, metres_per_U=METRES)


def _horizontal(mesh, y):
    lines, _ = section(*mesh, [0,1,0], y)
    ends = lines.reshape(-1,3)
    lo, hi = ends.min(0), ends.max(0)
    return dict(y_U=y, x_U=[lo[0], hi[0]], z_U=[lo[2], hi[2]],
                width_U=hi[0]-lo[0], depth_U=hi[2]-lo[2],
                centre_U=(hi+lo)*.5,
                perimeter_U=np.linalg.norm(lines[:,1]-lines[:,0], axis=1).sum())


def _ankle(mesh):
    # This mesh extends to the under-skirt join. Search a declared fraction
    # of THAT mesh, not of total character height. Between successive vertex
    # events the cut segments are affine in height: sum of norms is convex.
    p, _ = mesh
    lo, hi = p[:,1].max() * np.array([.12,.32])
    heights = p[:,1]
    events = np.unique(np.r_[lo, heights[(heights>lo)&(heights<hi)], hi])
    def perimeter(y):
        return _horizontal(mesh, y)['perimeter_U']
    candidates = [(perimeter(y), y) for y in events]
    for a,b in zip(events,events[1:]):
        if b-a < 1e-5:
            continue
        result = minimize_scalar(perimeter, bounds=(a,b), method='bounded',
                                 options={'xatol':1e-6})
        candidates.append((result.fun, result.x))
    ankle = _horizontal(mesh, min(candidates)[1])
    ankle['search_y_U'] = [lo,hi]
    return ankle


def _edges(f):
    return np.unique(np.sort(np.stack([f,np.roll(f,1,axis=1)],2).reshape(-1,2),1), axis=0)


def _below(mesh, y):
    """Edges of the clipped triangular panels, not just vertices under y."""
    p,f = mesh
    e = p[_edges(f)]
    e = e[e[:,:,1].min(1) <= y]
    i,j = np.where(e[:,:,1] > y)
    a,b = e[i,j], e[i,1-j]
    e[i,j] = b + ((y-b[:,1])/(a[:,1]-b[:,1]))[:,None]*(a-b)
    rim, _ = section(p, f, [0,1,0], y)
    e = np.concatenate([e, rim])
    reverse = e[:,0,2] > e[:,1,2]
    e[reverse] = e[reverse, ::-1]
    return e


def _at(e,z):
    # A transverse plane intersects each convex clipped panel in a segment;
    # its X/Y extrema occur at edge intersections, including coplanar edges.
    subset = e[(e[:,0,2]<=z) & (e[:,1,2]>=z)]
    zero = subset[:,0,2] == subset[:,1,2]
    a,b = subset[~zero].transpose(1,0,2)
    t = (z-a[:,2])/(b[:,2]-a[:,2])
    return np.vstack([a+t[:,None]*(b-a), subset[zero].reshape(-1,3)])


def _events(e, ends):
    a,b = ends
    z = e[:,:,2].ravel()
    return np.unique(np.r_[a,z[(z>a)&(z<b)],b])


def _widest(e, rear, length, window):
    # Between edge events width = max(linear) - min(linear), a convex
    # function. The maximum over a closed station window is at an event.
    z = _events(e, rear + length*np.array(window))
    width, station = max((np.ptp(_at(e,k)[:,0]),k) for k in z)
    p = _at(e,station)
    return dict(window=window, fraction=(station-rear)/length, width_U=width,
                width_L=width/length, span_XYZ_U=p[[p[:,0].argmin(),p[:,0].argmax()]])


def _arch(e, rear, length):
    # For the side-view clearance, use the *lowest* part of the entire
    # transverse cut, not the upper edge of a medial fold. Between events
    # the lower envelope is concave and can peak inside, not at, the knots.
    window = [.20,.60]
    z = _events(e, rear + length*np.array(window))
    height, peak = max((_at(e,k)[:,1].min(),k) for k in z)
    for a,b in zip(z,z[1:]):
        active = e[(e[:,0,2]<=a) & (e[:,1,2]>=b)]
        p,q = active.transpose(1,0,2)
        m = (q[:,1]-p[:,1])/(q[:,2]-p[:,2])
        v = p[:,1]+m*(a-p[:,2])
        # min_i max_z y_i(z) bounds max_z min_i y_i(z) from above.
        if np.maximum(v,v+m*(b-a)).min() <= height+1e-8:
            continue
        res = minimize_scalar(lambda u: -(v+m*u).min(), bounds=(0.,b-a),
                              method='bounded', options={'xatol':1e-9})
        if -res.fun > height:
            peak, height = a+res.x, -res.fun
    p = _at(e,peak)
    return dict(window=window, fraction=(peak-rear)/length,
                clearance_U=height, clearance_L=height/length,
                lowest_XYZ_U=p[p[:,1].argmin()])


def _cross(e,z,t,limit,length):
    p = _at(e,z)
    lo,hi = p.min(0), p.max(0)
    clipped = hi[1] >= limit-1e-7
    return dict(fraction=t, z_U=z, x_U=[lo[0],hi[0]], width_U=hi[0]-lo[0],
                width_L=(hi[0]-lo[0])/length, lowest_y_U=lo[1],
                upper_y_U=None if clipped else hi[1], cut_by_shank_plane=bool(clipped),
                vertical_span_U=hi[1]-lo[1], vertical_span_L=(hi[1]-lo[1])/length)


def _instep(mesh,e,z,limit):
    p = _at(e,z)
    top = p[p[:,1].argmax()]
    if top[1] >= limit-1e-7:
        raise ValueError('Mid-length dorsal mark would be on the cut, not cloth')
    # Thickness below that point and the full transverse height are not
    # interchangeable: the highest point need not be above the lowest.
    start = top.copy()
    start[1] = -1.
    hit = first_hit(start[None,:], [[0.,1.,0.]], *mesh)[0][0]
    if not np.isfinite(hit):
        raise ValueError('No plantar hit under the dorsal point')
    bottom = start[1]+hit
    return dict(fraction=.5, dorsal_XYZ_U=top, height_above_ground_U=top[1],
                plantar_y_same_x_U=bottom, same_x_thickness_U=top[1]-bottom)


def _turn(mesh, length):
    # The instep-to-shin turn is lower than the narrowest stocking ring.
    # Use finite supports, not a single facet's slope or a rig joint.
    rows = [_horizontal(mesh, i*length/100.) for i in range(15,81)]
    front = np.array([r['z_U'][1] for r in rows])
    angle = np.degrees(np.arctan2(front[10:]-front[:-10], .10*length))
    change = angle[10:]-angle[:-10]
    j = int(np.argmax(change))
    return dict(search_y_L=[.25,.70], grid_step_L=.01, half_window_L=.10,
                section=rows[j+10], y_L=(j+25)/100.,
                anterior_z_below_deg=angle[j], anterior_z_above_deg=angle[j+10],
                anterior_z_turn_deg=change[j])


def _shin(mesh, ankle, length):
    y = ankle['y_U']
    # A profile of horizontal support midpoints, not a skeletal axis.
    offsets = [-.40,-.30,-.20,-.10,0.,.10,.20,.30,.40,.60,.80,1.,1.2,1.4,1.6]
    rows = [dict(offset_L=t, **_horizontal(mesh,y+t*length)) for t in offsets]
    sample = {r['offset_L']: r for r in rows}
    def tilt(a,b):
        u,v = sample[a],sample[b]
        d = v['centre_U'] - u['centre_U']
        return np.degrees(np.arctan2([d[0], d[2], v['z_U'][1]-u['z_U'][1]], d[1]))
    below = tilt(-.20,0.)
    above = tilt(0.,.20)
    return dict(offsets_relative_to_minimum_girth=True, sections=rows,
                tilt_columns=['centre_x','centre_z','anterior_z'],
                tilt_below_minus_0p2L_to_ankle_deg=below,
                tilt_ankle_to_plus_0p2L_deg=above,
                delta_deg=above-below,
                tilt_ankle_to_plus_1L_deg=tilt(0.,1.))


def _plantar(mesh,cuts,ceiling):
    """Bottom-ray sections between medial and lateral supports, not pressure."""
    across = np.arange(1,10)/10.
    origins = []
    for row in cuts:
        x0,x1 = row['x_U']
        if x0+x1 < 0:  # wearer right: medial end is the high-X boundary
            x0,x1 = x1,x0
        origins.extend([[x,-1.,row['z_U']] for x in x0+(x1-x0)*across])
    direction = np.tile([0.,1.,0.],(len(origins),1))
    h = first_hit(origins,direction,*mesh)[0]-1.
    if not np.all(np.isfinite(h)) or np.any(h > ceiling):
        raise ValueError('Missing lower support: mark unknown instead of bridging a gap')
    scan = h.reshape(len(cuts),-1)
    if np.any(scan.min(1) < np.array([s['lowest_y_U'] for s in cuts])-1.e-6):
        raise ValueError('First hit below transverse envelope')
    return dict(medial_to_lateral=across, y_U=scan)


def _one(mesh):
    p,f = mesh
    ankle = _ankle(mesh)
    cap = ankle['y_U']
    e = _below(mesh,cap)
    v = e.reshape(-1,3)
    heel, toe = v[[v[:,2].argmin(), v[:,2].argmax()]]
    rear, length = heel[2], toe[2]-heel[2]
    stations = np.arange(1,40)/40.
    cross = [_cross(e,rear+t*length,t,cap,length) for t in stations]
    # A coarse regular grid alone makes pointed false tips if joined straight
    # to the heel and toe. Resolve the end turns with clustered real sections.
    ends = np.array([.00025,.0006,.001,.002,.004,.008,.012,.018])
    caps = [_cross(e,rear+t*length,t,cap,length) for t in np.r_[ends,1.-ends[::-1]]]
    # The full rear envelope may include a malleolar bulge. Distinguish
    # it from the low heel, and keep the height cut explicit in both cases.
    low = _below(mesh,.30*length)
    return dict(topology=closed_surface(f,len(p)), heel_XYZ_U=heel, toe_XYZ_U=toe,
                ap_length_U=length, ap_length_mm=1000*METRES*length,
                plan_endpoint_distance_U=np.linalg.norm((toe-heel)[[0,2]]),
                xyz_endpoint_distance_U=np.linalg.norm(toe-heel),
                overall_lateral_span_U=np.ptp(v[:,0]),
                ball=_widest(e,rear,length,[.50,.86]),
                low_heel=dict(ceiling_U=.30*length, **_widest(low,rear,length,[.05,.28])),
                rear_including_ankle=_widest(e,rear,length,[.05,.28]),
                ankle=ankle, instep_to_shin=_turn(mesh,length), shin=_shin(mesh,ankle,length),
                instep=_instep(mesh,e,rear+.50*length,cap),
                arch=_arch(e,rear,length), transverse=cross, end_sections=caps,
                plantar=_plantar(mesh,cross,cap),
                horizontal=[dict(height_L=t, **_horizontal(mesh,t*length))
                            for t in (.01,.025,.05,.075,.10,.15,.20,.25,.30,.35,.4,.5,.6,.7,.8)])


def _errors(distance):
    return dict(count=len(distance), rms_U=np.sqrt(np.mean(distance**2)),
                p95_U=np.percentile(distance,95), max_U=distance.max())


def _connectivity(limbs, limit):
    # Check the triangle diagonals rather than presuming reflected indexing.
    p,f = limbs['R']
    q,g = limbs['L']
    _, mapping = cKDTree(q).query(p*[-1.,1.,1.])
    if len(np.unique(mapping)) != len(p) or len(p) != len(q):
        return dict(bijective_nearest_vertex_map=False)
    source = mapping[f[p[f,1].max(1) <= limit]]
    target = {tuple(t) for t in np.sort(g,axis=1)}
    common = sum(tuple(t) in target for t in np.sort(source,axis=1))
    links = {}
    for i,j,k in source:
        for a,b,c in [(i,j,k),(j,k,i),(k,i,j)]:
            links.setdefault(tuple(sorted([a,b])),[]).append(c)
    flips = sum(len(other)==2 and
                all(tuple(sorted([end,*other])) in target for end in edge)
                for edge,other in links.items())
    return dict(bijective_nearest_vertex_map=True, source_triangles=len(source),
                identical_triangles_ignoring_winding=common,
                verified_diagonal_changes=flips)


def _mirror(limbs, limit):
    # Matching vertex positions do not imply matching triangle surfaces.
    # Sample both actual triangulations in both directions at the same cut.
    # Include the complete near-horizontal ankle ring despite export noise.
    limit += .001
    result = dict(ceiling_U=limit, reflection='x -> -x, no translation or fit',
                  mapped_R_to_L=_connectivity(limbs,limit))
    for name,other in [('R','L'),('L','R')]:
        p,f = limbs[name]
        q,g = limbs[other]
        x = p*[-1.,1.,1.]
        corners = x[x[:,1]<=limit]
        points = np.vstack([x[_edges(f)].mean(1),x[f].mean(1)])
        probes = points[points[:,1]<=limit]
        _,dist,_,_ = closest_point(probes,q,g)
        result[name+'_to_'+other] = dict(
            vertex_to_vertex=_errors(cKDTree(q).query(corners)[0]),
            edge_midpoint_and_face_centroid_to_surface=_errors(dist),
            worst_surface_probe_XYZ_U=probes[dist.argmax()])
    return result


def measure(glb):
    legs, source = _legs(glb)
    results = {key:_one(mesh) for key,mesh in legs.items()}
    cap = min(r['ankle']['y_U'] for r in results.values())
    return dict(schema='stocking-envelope/1', source=source, sides=results,
                mirror=_mirror(legs,cap), definitions=[
        'Default scene, world +X wearer left, +Y up from common ground, +Z forward. Unit U = 2 mm.',
        'The mesh is a garment envelope, not separate anatomy. Windows and stations are probe choices.',
        'Ankle = least horizontal perimeter in 12-32% of the connected Legs height. Foot cut at that Y.',
        'Heel to toe length L = +Z extent below the ankle, not distance between extreme vertices.',
        'Fraction = (z - heel_z)/L. Width = X range at one Z, not the whole X bounding box.',
        'Vertical span is an envelope, truncated at ankle height where flagged. A posterior upper return need not be instep.',
        'Plantar Y uses upward first hits at 10% through 90% from medial to lateral on each regular transverse cut.',
        'Horizontal depth = +Z extent. Perimeter sums all contour lengths, including disjoint low contact islands.',
        'Low heel uses a 0.30 L ceiling to exclude ankle flare. Rear including ankle keeps that flare.',
        'Arch = peak minimum Y across complete transverse slices in the stated midfoot interval.',
        'Instep-to-shin turn = greatest increase of the anterior Z tangent angle over the stated grid and window.',
        'Shin inclinations are signed from +Y toward +X or +Z, not joint rotations.',
        'Bilateral probe ceiling = lower ankle plane + 0.001 U. For connectivity, only full R triangles below it are counted.',
        'Mirror probes are unweighted samples, not a Hausdorff bound or a claim of equal triangulation.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='New JSON file; parent must exist')
    args = parser.parse_args()
    save(args.out, measure(args.glb))
