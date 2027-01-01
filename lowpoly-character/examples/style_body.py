"""Neutral body and clothing rulers on the delivered triangle meshes.

Run: python -B style_body.py MIDOLAN_GLB GENTIAN_GLB REEN_GLB [--glm GLM_GLB] --out NEW.json
Gentian and Reen also accept the model directories used by style_pair.py.
No model, source drawing, motion clip or design table is modified or regenerated.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
PAIR = HERE.parents[1]
sys.path[:0] = [str(PAIR/'anime-character-drawing/scripts'), str(PAIR/'lowpoly-character/scripts'), str(HERE)]
from charbuild.delivery import read_scene
from charbuild.observatory import layout, save
from charbuild.surfaces import first_hit
from charbuild.visibility import front_map, section


# Contracts are topology/role declarations, not a source of dimensions.
ROLES = {
    'M': dict(id='Midolan-v016b', unit=.002, crown='HairFront Bangs HairShell',
              neck='Neck', chest='Torso', sleeve='Sleeves', sleeve_end='Cuffs',
              skirt='Skirt', hand='Hands', leg='Legs', foot='Legs',
              costume='Torso Skirt Collar Placket Jabot Sleeves Cuffs Hands Legs',
              signature=('Skirt', 3040)),
    'G': dict(id='Gen-as-drawn', unit=.002, crown='Coif.Crown',
              neck='Neck.Stock', chest='Bodice.Yoke', sleeve='Puff.*', sleeve_end='Sleeve.*',
              skirt='Tier.Apron Tier.Bell Tier.Cascade Tier.Valance Tier.Lining',
              hand='Glove.*', leg='Calf.*', foot='Boot.Last.* Boot.Heel.*',
              costume='Bodice. Boot. Buckle. Button. Calf. Corset. Glove. Pearls. Puff. Ruff. Sleeve. Tier.',
              signature=('Bodice.Yoke', 5040)),
    'R': dict(id='Yuji-Reen', unit=.00165, crown='Cap.Crown',
              neck='Neck.Bridge', chest='Jacket.Underdress', sleeve='Sleeve.Bell.*',
              sleeve_end='Sleeve.Bell.*', skirt='Dress.Pressed', coat='Wrap.OpenBack',
              hand=None, leg='Leg.*', foot='Leg.*',
              costume='Bow. Coat. Dress. Garment. Jacket. Lacing. Leg. Pleat. Sailor. Sleeve. Wrap.',
              signature=('Dress.Pressed', 7728)),
    'Z': dict(id='GLM-v002b', unit=.002, crown='Hair.Hairline',
              neck='Bodice.Neck', chest='Bodice.Cut.Corset', sleeve='Sleeve.Bishop.*',
              sleeve_end='Sleeve.Bishop.*', hand='Hands.Skin.*', leg='Legs.Stocking.*',
              foot='Legs.Welt.* Legs.BlockHeel.* Legs.RoundVamp.* Legs.Topline.*',
              skirt='Skirt.Apron.* Skirt.Train Skirt.Flounce Skirt.Accordion '
                    'Skirt.Lace Skirt.Lining Skirt.Lining.Facing',
              tail='Tail.FoxBrush', costume='Bodice. Sleeve. Hands. Legs. Skirt.',
              signature=('Bodice.Cut.Corset', 2880)),
}
# No face measurements: head, locks and accessories remain occluders in the owner passes.
SAMPLES = 2000
VIEWS = dict(front=(2, 1), back=(2, -1), from_L=(0, 1), from_R=(0, -1))
SIDES = dict(R=-1, L=1)


def points(meshes, names):
    return np.vstack([meshes[n][0] for n in names])


def bilateral(names, side):
    return [n.replace('*', side) for n in names.split()]


def runs(mask):
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return cuts.reshape(-1, 2)


def midolan_loops(piece):
    """Recover rings by distance from the turned-in upper border, not export order."""
    p, t = piece
    _, ix, weld = np.unique(np.round(p, 4), axis=0, return_index=True, return_inverse=True)
    t = weld.reshape(-1)[t]
    p = p[ix]
    edges = np.sort(np.c_[t.ravel(), np.roll(t, 1, axis=1).ravel()], axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(edges[count == 1])
    top = boundary[np.argsort(p[boundary, 1])[-80:]]
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(p), len(p)))
    d = dijkstra(graph, directed=False, indices=top, unweighted=True, min_only=True)
    if len(boundary) != 160 or not np.array_equal(np.unique(d, return_counts=True)[1], np.full(20, 80)):
        raise ValueError('Expected the 20 by 80 v016b skirt, including its returns')
    return {i: p[d == i] for i in (1, 4, 6, 16)}


def digit_ends(piece, sign):
    """One-ring local Y minima after welding UV seams, excluding flat wrist caps."""
    p, t = piece
    q, keep, weld = np.unique(np.round(p, 4), axis=0, return_index=True, return_inverse=True)
    f = weld.reshape(-1)[t]
    y = q[:, 1]
    lo, hi = np.full(len(q), np.inf), np.full(len(q), -np.inf)
    for i in range(3):
        a, b = y[f[:, i-1]], y[f[:, (i+1) % 3]]
        np.minimum.at(lo, f[:, i], np.minimum(a, b))
        np.maximum.at(hi, f[:, i], np.maximum(a, b))
    ids = (lo >= y) & (hi > y+.0001) & (q[:, 0]*sign > 0)
    tips = p[keep[ids]]
    if len(tips) != 5:
        raise ValueError('Expected five distal minima on each visible hand or glove')
    return tips[np.argsort(-tips[:, 2])]


class Ruler:
    def __init__(self, key, glb):
        self.key = key
        self.spec = ROLES[key]
        self.unit = self.spec['unit']
        scene = read_scene(glb)
        world, posed = scene.sample()
        if key == 'Z':
            from glm_edition import verify_glm
            verify_glm(scene, posed)
        nodes = {scene.nodes[i][0]['name']: i for i in posed}
        if len(nodes) != len(posed):
            raise ValueError('Duplicate mesh names')
        name, count = self.spec['signature']
        if name not in nodes or len(posed[nodes[name]][1]) != count:
            raise ValueError('Expected ' + self.spec['id'])
        self.mesh = {n: (posed[i][0]/self.unit, posed[i][1]) for n, i in nodes.items()
                     if not n.startswith(('Stroke.', 'Pen.')) and n not in ('head.Contour','Tail.Ink')}
        self.parts = {k: sorted(set(bilateral(self.spec[k], 'L') + bilateral(self.spec[k], 'R')))
                      for k in ('crown','neck','chest','sleeve','sleeve_end','hand','leg','foot','skirt','coat','tail')
                      if self.spec.get(k)}
        if key == 'M':
            self.parts['costume'] = self.spec['costume'].split()
        else:
            self.parts['costume'] = [n for n in self.mesh if n.startswith(tuple(self.spec['costume'].split()))]
        # The two sides of each merged Midolan limb object are disjoint.
        # Cutting on the wrong side of a crossing triangle would invent an edge.
        for role in ('leg', 'foot', 'hand'):
            for n in self.parts.get(role, []):
                p, t = self.mesh[n]
                if np.any(np.ptp(np.sign(p[t, 0]), axis=1)):
                    raise ValueError('Unexpected midline crossing in '+n)
        self.ground = points(self.mesh, self.parts['foot'])[:, 1].min()
        for vertices, _ in self.mesh.values():
            vertices[:, 1] -= self.ground
        if key == 'Z':
            # The turned-in proximal hand extends into the sleeve. Locate the
            # wrist from the bind joint, not the highest vertex or cuff lip.
            joints = {scene.nodes[i][0]['name']:i for i in scene.source.doc['skins'][0]['joints']}
            self.wrist = {s:world[joints['Hand.'+s]][:3, 3]/self.unit - [0., self.ground, 0.]
                          for s in SIDES}
        self.H = points(self.mesh, self.parts['crown'])[:, 1].max()
        self.step = self.H/SAMPLES
        self.tags = {n: i+1 for i, n in enumerate(self.mesh)}
        self.whole = layout(*[(*piece, self.tags[n]) for n, piece in self.mesh.items()])
        self.maps = {}
        # A common world datum, not a recentered bounding-box photograph.
        for view, (depth, sign) in VIEWS.items():
            p, t, labels = self.whole
            screen = p[:, [2-depth, 1, depth]].copy()
            screen[:, 2] *= sign
            mid = int(np.ceil(np.max(np.abs(screen[:, 0]))/self.step))+2
            owners, z = front_map(screen, t, labels, (2*mid+1, SAMPLES+1),
                                  1/self.step, [mid, SAMPLES])
            self.maps[view] = owners, mid, z[:, mid].copy()*sign
        self.band = self.waist(scene, nodes)

    def length(self, value):
        return dict(U=value, mm=value*self.unit*1000, per_1000H=1000*value/self.H)

    def support(self, p):
        lo, hi = p.min(axis=0), p.max(axis=0)
        return dict(min_xyz_U=lo, max_xyz_U=hi, width=self.length(hi[0]-lo[0]),
                    rise=self.length(hi[1]-lo[1]), depth=self.length(hi[2]-lo[2]))

    def waist(self, scene, nodes):
        if self.key == 'M':
            r = midolan_loops(self.mesh['Skirt'])
            return dict(kind='sewn into skirt', upper=self.support(r[1]), lower=self.support(r[4]),
                        release=self.support(r[6]), rim=self.support(r[16]),
                        middle_y_U=(np.median(r[1][:, 1])+np.median(r[4][:, 1]))*.5)
        if self.key == 'G':
            name = self.parts['chest'][0]
            parts = scene.parts[nodes[name]]
            mats = scene.source.doc['materials']
            velvet = np.concatenate([np.full(len(t), mats[meta['material']]['name'] == 'velvet')
                                     for _, t, _, _, meta in parts])
            p, t = self.mesh[name]
            top = p[t[velvet], 1].max()
            seam = p[np.unique(t[velvet])]
            hem = self.mesh['Corset.Hem'][0]
            return dict(kind='velvet panel and piping', upper=self.support(seam[seam[:, 1] >= top-.001]),
                        lower=self.support(hem), middle_y_U=(top+np.median(hem[:, 1]))*.5)
        if self.key == 'Z':
            # The front busk establishes heights, not girth. Cross the actual
            # wraparound corset at both heights, without the flared peplum.
            y = self.mesh['Bodice.Braid.Busk'][0][:, 1]
            def at(level):
                cut, _ = section(*self.mesh[self.parts['chest'][0]], [0, 1, 0], level)
                return self.support(cut.reshape(-1, 3))
            return dict(kind='corset at front busk extrema', upper=at(y.max()), lower=at(y.min()),
                        middle_y_U=(y.min()+y.max())*.5)
        return None

    def exposed(self, labels):
        select = np.zeros(len(self.tags)+1, bool)
        select[[self.tags[n] for n in labels]] = True
        return select

    def visible(self, select, index):
        # Along world X for front/rear, world Z for the two side views.
        result = {}
        for name, (owners, mid, center_depth) in self.maps.items():
            v = SAMPLES-index
            cells = select[owners[v]]
            spans = runs(cells)
            if not len(spans):
                result[name] = None
                continue
            intervals = (spans-mid-.5)*self.step
            result[name] = dict(intervals_U=intervals, covered_U=cells.sum()*self.step,
                                center_depth_U=center_depth[v] if cells[mid] else None)
        return result

    def station(self, labels, y, side=None):
        index = int(round(y/self.step))
        y = self.step*index
        pts = np.vstack([section(*self.mesh[n], [0, 1, 0], y)[0].reshape(-1, 3) for n in labels])
        if side:
            pts = pts[pts[:, 0]*SIDES[side] > 0]
        if not len(pts):
            return None
        a, b = pts[:, [0, 2]].min(0), pts[:, [0, 2]].max(0)
        row = dict(height=self.length(y), x_U=[a[0], b[0]], z_U=[a[1], b[1]],
                   width=self.length(b[0]-a[0]), depth=self.length(b[1]-a[1]))
        if side is None:
            row['first_hit'] = self.visible(self.exposed(labels), index)
        return row

    def window(self, labels, view='front'):
        owners = self.maps[view][0]
        mask = self.exposed(labels)[owners]
        return np.maximum(0., (runs(mask.any(axis=1)[::-1])-.5)*self.step)

    def visible_front(self, labels, sign):
        """Front-only first-hit height windows on one side of the torso axis."""
        owners, mid, _ = self.maps['front']
        mask = self.exposed(labels)[owners[:, mid+sign::sign]]
        rows = runs(mask.any(axis=1)[::-1])
        if not len(rows):
            return None
        intervals = np.maximum(0., (rows-.5)*self.step)
        return dict(intervals_y_U=intervals,
                    covered=self.length(np.diff(intervals, axis=1).sum()))

    def extremities(self, side):
        foot = bilateral(self.spec['foot'], side)
        calf = bilateral(self.spec['leg'], side)
        sign = SIDES[side]
        p = points(self.mesh, foot)
        p = p[p[:, 0]*sign > 0]
        cut = .065*self.H
        edge = np.vstack([section(*self.mesh[n], [0, 1, 0], cut)[0].reshape(-1, 3) for n in foot])
        distal = np.vstack((p[p[:, 1] <= cut], edge[edge[:, 0]*sign > 0]))
        toe = distal[distal[:, 2].argmax()]
        heel = distal[distal[:, 2].argmin()]
        kind = {'G':'boot with heel', 'Z':'Mary Jane with heel'}.get(self.key, 'stocking')
        foot_reading = dict(kind=kind,
                            below_U=cut, envelope=self.support(distal),
                            foremost_xyz_U=toe, hindmost_xyz_U=heel,
                            heel_to_toe_Z=self.length(toe[2]-heel[2]),
                            endpoint_chord_XZ=self.length(np.linalg.norm((toe-heel)[[0, 2]])))
        hand = None
        if self.spec['hand']:
            name = bilateral(self.spec['hand'], side)[0]
            tips = digit_ends(self.mesh[name], sign)
            p = self.mesh[name][0]
            hand = dict(kind='glove' if self.key == 'G' else 'hand', mesh=name,
                        envelope=self.support(p[p[:, 0]*sign > 0]),
                        front_exposure=self.visible_front([name], sign),
                        tips_xyz_U=tips, lowest=self.length(tips[:, 1].min()),
                        unobstructed=self.tips_visible(tips))
            if self.key == 'Z':
                wrist = self.wrist[side]
                target = tips[tips[:, 1].argmin()]
                hand.update(bind_wrist_xyz_U=wrist, tip_drop=self.length(wrist[1]-target[1]),
                            tip_chord=self.length(np.linalg.norm(target-wrist)))
        # Conventional common levels, not inferred knee, arch or ankle joints.
        return dict(hand=hand, foot=foot_reading,
                    leg_front_exposure=self.visible_front(calf, sign),
                    lower_leg=[self.station(calf, y*self.H, side) for y in (.12, .16, .20, .24)])

    def tips_visible(self, tips):
        out = {}
        for name, (axis, sign) in VIEWS.items():
            delta = np.zeros_like(tips)
            delta[:, axis] = sign*self.H
            distance = first_hit(tips+delta, -delta, *self.whole[:2])[0]
            out[name] = [None if not np.isfinite(t) else bool(abs(t-self.H)<.001) for t in distance]
        return out

    def measure(self):
        spec = self.spec
        shoulder = points(self.mesh, self.parts['sleeve'])[:, 1].max()
        skirt = points(self.mesh, self.parts['skirt'])
        join = skirt[:, 1].max()
        bottom = skirt[:, 1].min()
        if self.band is None:
            # The third costume has gathers, not a belt. Keep the two edges distinct.
            lower = points(self.mesh, self.parts['chest'])[:, 1].min()
            waist = self.parts['chest'] + self.parts['skirt']
            waist_y = (join+lower)*.5
            start = join
        else:
            waist_y = self.band['middle_y_U']
            start = self.band['upper']['max_xyz_U'][1]
            waist = ['Skirt'] if self.key == 'M' else self.parts['chest']
        level = shoulder-.0125*self.H
        chest_y = (shoulder+start)*.5
        neck = self.parts['neck']
        neck_index = self.maps['front'][0]
        neck_pixels = self.exposed(neck)[neck_index].sum(axis=1)
        neck_y = (SAMPLES-np.argmax(neck_pixels))*self.step
        cuts = {
            'neck_window': self.station(neck, neck_y) if neck_pixels.max() else None,
            'shoulder_with_sleeves': self.station(self.parts['sleeve']+self.parts['chest'], level),
            'shoulder_panel': self.station(self.parts['chest'], level),
            'shoulder_all_layers': self.station(self.parts['costume'], level),
            'chest_panel': self.station(self.parts['chest'], chest_y),
            'chest_with_sleeves': self.station(self.parts['costume'], chest_y),
            'belt_or_join': self.station(waist, waist_y),
            'belt_or_join_all_layers': self.station(self.parts['costume'], waist_y),
            'hip_cloth': self.station(self.parts['skirt'], waist_y-.10*self.H),
            'hip_all_layers': self.station(self.parts['costume'], waist_y-.10*self.H),
            'near_skirt_hem': self.station(self.parts['skirt'], bottom+.02*self.H),
        }
        if 'coat' in self.parts:
            lowest = points(self.mesh, self.parts['coat'])[:, 1].min()
            cuts['near_coat_hem'] = self.station(self.parts['coat'], lowest+.02*self.H)
        window_groups = ['neck','leg','hand','sleeve_end','skirt','coat']
        if self.key == 'Z':
            # Keep the plume in all owner passes but out of skirt and costume
            # dimensions. Compare its support with the same hip cloth cut.
            cuts['tail_at_hip'] = self.station(self.parts['tail'], waist_y-.10*self.H)
            wrist_y = np.mean([p[1] for p in self.wrist.values()])
            cuts['sleeves_at_wrist'] = self.station(self.parts['sleeve'], wrist_y)
            window_groups.append('tail')
        visible = {}
        for group in window_groups:
            if group in self.parts:
                visible[group] = {}
                for view in VIEWS:
                    intervals = self.window(self.parts[group], view)
                    visible[group][view] = intervals if len(intervals) else None
            else:
                visible[group] = None
        # Report individual tier depths; the lowest lining need not be the widest tier.
        panels = {n:self.support(self.mesh[n][0]) for g in ('sleeve_end','skirt','coat','sleeve','tail')
                  for n in self.parts.get(g, [])}
        return dict(id=spec['id'], unit_m=self.unit, source_floor_Y_U=self.ground,
                    cap_to_sole_U=self.H, cap_to_sole_m=self.unit*self.H, sample_step_U=self.step,
                    source_meshes=self.parts, named_cuts=cuts, waistband=self.band,
                    piece_extents=panels, exposed_height_intervals_U=visible,
                    skirt=self.support(skirt), skirt_low=self.length(bottom),
                    coat_low=self.length(lowest) if 'coat' in self.parts else None,
                    sleeve_cap_height=self.length(shoulder),
                    sleeve_low=self.length(points(self.mesh,self.parts['sleeve_end'])[:,1].min()),
                    extremities={side:self.extremities(side) for side in SIDES},
                    common_sections=[self.station(self.parts['costume'], self.H*level/1000)
                        for level in (40, 80, 120, 160, 200, 240, 280, 320, 400, 500, 600, 680, 720, 760)],
                    hidden_anatomy={n:None for n in ('shoulder_joint','chest','natural_waist',
                                     'pelvis','hip_joint','wrist_center','knee','ankle_joint','bare_foot')})


def rounded(value):
    if isinstance(value, dict):
        return {key:rounded(item) for key,item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return rounded(value.tolist())
    return round(value, 7) if isinstance(value, float) else value


def measure(midolan, gentian, reen, glm=None):
    report = dict(schema='style-body/1', notes=[
        'Delivered GLB default scene, world axes unchanged except subtracting the lowest footwear Y. '
        '+X wearer left, +Y up, +Z forward. No fitted body, bone lengths or facial measurements.',
        'One native U is 2 mm in M and G and 1.65 mm in R. per_1000H is a common dimensionless ruler: '
        '1000 units from physical footwear to main crown. Horns, tall decorations and loop excluded.',
        'Piece ranges are geometric mesh supports, including concealed cloth and returns. Named cuts use '
        'exact horizontal triangle intersections on the nearest H/2000 lattice row. Across gaps, '
        'width and depth are outer spans, not tissue diameters or circumferences.',
        'First-hit intervals use two-sided triangle ownership with all other parts present except '
        'Stroke.*. Intervals run along world X from front and back; world Z from +X (from_L) and '
        '-X (from_R). Depth on axis is signed world Z or X, null if another part wins. These are '
        'geometry observations, not shader opacity, outline width or a pixel from the rendered atlas. '
        'Each sampled boundary has at least a half-cell quantization tolerance; small gaps may disappear.',
        'The neck slice maximizes exposed front pixels. Shoulder lies 12.5/1000 H below sleeve cap. '
        'Chest is the halfway height from sleeve cap to upper belt or skirt join. Sleeves and '
        'trims are excluded from panel readings. Hip cloth is skirt 100/1000 H below belt or join.',
        'M band uses upper fold ring 1 and piping 4; release 6 and hem 16 are distinct. '
        'G uses the velvet transition and separate corset piping. R has no belt; join is halfway '
        'between underdress bottom and inner skirt top. Near-hem slices are 20/1000 H above lows.',
        'sleeve_end names the part containing the low edge: M separate cuff, G lower sleeve, R full bell. '
        'Leg front exposure includes the foot on continuous M/R stockings, but G Calf excludes the boot. '
        'Exposure is the union of heights where the part is seen, not wrist-to-finger or hip-to-ankle length.',
        'Leg cuts at 120,160,200,240 per 1000 H are independent shell supports even under garments. '
        'Footwear is the joint span of heel and toe below 65/1000 H, including the cutting plane. '
        'Depth is projected Z length, not skin length or path length. Boots are not interchangeable with stockings.',
        'Tips are geometric local Y minima sorted forward to back, not rig targets. Visibility uses '
        'exact first hits in each named view, tolerance .001 U. Absent geometry or unresolved visibility '
        'stays null. R has no hand mesh; its bell sleeves are not fingertip measurements.',
        'The named adapters check body topology only. Supply the requested unmodified editions; '
        'a face-only revision cannot be distinguished by this body ruler.'
    ])
    sources = [('M',midolan,None),('G',gentian,'Gentian.glb'),('R',reen,'Reen.glb')]
    if glm is not None:
        sources.append(('Z',glm,None))
        report['notes'].extend([
            'Z is GLM-v002b, 2 mm/U. In addition to body topology, Z verifies the recessed temple '
            'as in the head ruler. Use Hair.Hairline '
            'to physical shoe soles, excluding Pen.*, head.Contour and Tail.Ink. The eight skirt layers '
            'and costume exclude the fox tail, but the tail remains an occluder in all four views.',
            'Z measures the corset at the front busk heights; neither a natural waist nor the belt gem. '
            'Its cuff belongs to the entire bishop sleeve. Hand envelope includes concealed proximal skin; '
            'tip_drop and tip_chord use the Hand joint and the lowest distal minimum. Sleeves are cut at '
            'mean bind wrist height. Leg exposure uses stocking only, shoe dimensions exclude ankle trim.'
        ])
    for key, source, filename in sources:
        path = Path(source)
        if filename and path.is_dir():
            path = path/filename
        report[key] = Ruler(key, path).measure()
    return rounded(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('midolan',type=Path)
    parser.add_argument('gen_directory',type=Path)
    parser.add_argument('reen_directory',type=Path)
    parser.add_argument('--glm',type=Path,metavar='GLM_GLB',help='Also measure GLM-v002b as ruler Z')
    parser.add_argument('--out',type=Path,required=True,metavar='NEW.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists. Choose a new JSON file.')
    out = measure(args.midolan, args.gen_directory, args.reen_directory, glm=args.glm)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save(args.out, out)
    for key in ROLES:
        if key not in out:
            continue
        data = out[key]
        print(data['id'], 'cap to sole (U):', data['cap_to_sole_U'],
              'footwear depth L (U):', data['extremities']['L']['foot']['envelope']['depth']['U'])


if __name__ == '__main__':
    main()
