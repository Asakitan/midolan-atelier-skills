"""Distil measured tables, not scene files, images, rigs or local paths.

Produces one numerical hand-off for the two skills. Call only for the
identified editions, after checking that the analysis may be shared.
"""
import argparse
import json
from pathlib import Path
from math import isclose


def selected(obj, keys):
    return {k: obj[k] for k in keys.split()}


def rounded(v):
    if isinstance(v, float):
        return round(v, 7)
    if isinstance(v, list):
        return [rounded(item) for item in v]
    if isinstance(v, dict):
        return {k: rounded(a) for k, a in v.items()}
    return v


def station(row, size):
    if not row:
        return None
    result = [row[k]['per_1000H'] for k in ('height', 'width', 'depth')]
    if 'first_hit' in row:
        for side in ('front', 'back', 'from_L', 'from_R'):
            hit = row['first_hit'][side]
            result.append(1000*hit['covered_U']/size if hit else None)
    return result


def figure(table):
    height = table['cap_to_sole_U']
    result = dict(per_mille='height, width, depth; then length of visible union from front, back, +X, -X if surveyed',
                  named={key: station(v, height) for key, v in table['named_cuts'].items()},
                  common=[station(v, height) for v in table['common_sections']],
                  has_band=bool(table['waistband']))
    for label in ('sleeve_cap_height', 'sleeve_low', 'skirt_low', 'coat_low'):
        row = table[label]
        result[label] = row['per_1000H'] if row else None
    if table['id'] == 'GLM-v002b':
        # A tail can dominate the silhouette without contributing to any
        # clothing cut. Keep its envelope separate from the hip section.
        brush = table['piece_extents']['Tail.FoxBrush']
        result['tail'] = {k: brush[k]['per_1000H'] for k in ('width', 'rise', 'depth')}
    for side in 'RL':
        row = table['extremities'][side]
        foot, hand = row['foot'], row['hand']
        result[side] = dict(footwear=foot['kind'], length=foot['heel_to_toe_Z']['per_1000H'],
                            width=foot['envelope']['width']['per_1000H'],
                            hand_height=hand['envelope']['rise']['per_1000H'] if hand else None,
                            hand_front=hand['front_exposure']['covered']['per_1000H'] if hand else None,
                            exposed_leg=row['leg_front_exposure']['covered']['per_1000H'],
                            lower_leg=[station(v, height) for v in row['lower_leg']])
        if hand and 'bind_wrist_xyz_U' in hand:
            result[side].update(wrist_height=1000*hand['bind_wrist_xyz_U'][1]/height,
                                wrist_drop=hand['tip_drop']['per_1000H'],
                                wrist_chord=hand['tip_chord']['per_1000H'])
    return rounded(result)


def stocking(shape, toes, motion, layer):
    result = dict(unit_m=motion['unit_m'], source='M, outer garment only, common ground at y=0',
                  transverse='fraction of AP, min X, max X, min Y, max Y, truncated by ankle plane. Coordinates in U.',
                  horizontal='Y, min X, max X, min Z, max Z, total cut perimeter; U. Includes disconnected low spans.',
                  marks='q and XYZ U alternate design crown and tuck. Recession is Z behind adjacent crown chord.',
                  interpretation='Geometry, observed pigment width and assumed layer properties are distinct.',
                  pigment=layer['tape'], clip_frame_hz=motion['frame_hz'], samples_hz=motion['sampling_hz'])
    for s in 'RL':
        cut, rim = shape['sides'][s], toes['sides'][s]
        x = selected(cut, 'ap_length_U heel_XYZ_U toe_XYZ_U overall_lateral_span_U ball low_heel arch instep ankle instep_to_shin')
        x['transverse'] = [[v['fraction'], *v['x_U'], v['lowest_y_U'], v['upper_y_U'], v['cut_by_shank_plane']]
                           for v in cut['transverse']]
        x['end_sections'] = [[v['fraction'], *v['x_U']] for v in cut['end_sections']]
        x['plantar'] = cut['plantar']
        for name, rows in [('horizontal', cut['horizontal']), ('shin', cut['shin']['sections'])]:
            x[name] = [[v['y_U'], *v['x_U'], *v['z_U'], v['perimeter_U']] for v in rows]
        x['toe'] = selected(rim, 'mark_q mark_XYZ_U recess_Z_U topology troughs strict_local_maxima')
        x['bone'] = selected(motion['weights']['Toe.'+s], 'head_U parent shared_with_foot shared_z_limits_U tip_weight')
        x['clips'] = {}
        for name, clip in motion['clips'].items():
            foot = clip['feet'][s]
            metrics = dict(toe_from_bind_deg=foot['motion']['Toe']['from_bind_deg'],
                           plane_min_U=foot['min_y_U'], intent=clip['support_basis'])
            for stage in ('stage_30', 'stage_linear_60', 'stage_linear_240', 'ramp_60', 'ramp_240'):
                if stage in foot:
                    metrics[stage] = selected(foot[stage], 'status drift_U unshared_intervals_F')
            if 'handover' in foot:
                mid = foot['handover']
                fields = 'status drift patch_drift penetration support_lift missing_s'
                metrics['handover'] = dict(brackets=mid['initial_intervals'],added=mid['additional_times'],
                                           **selected(mid['measurement'], fields))
            x['clips'][name] = metrics
        result[s] = x
    return rounded(result)


EDITIONS = {'M': ('Midolan-v016b', .002), 'G': ('Gen-as-drawn', .002),
            'R': ('Yuji-Reen', .00165), 'Z': ('GLM-v002b', .002)}


def join_ruler(role, head, body):
    expected, unit = EDITIONS[role]
    if (head['id'] != expected or body['id'] != expected
            or head['unit_m'] != unit or body['unit_m'] != unit
            or not isclose(head['cap_to_sole_U'], body['cap_to_sole_U'], rel_tol=0., abs_tol=.001)):
        raise ValueError('Mismatched editions: '+role)
    return dict(head, standing=figure(body))


def combine(head, body, shape, toes, motion, layer):
    if ('Z' in head) != ('Z' in body):
        raise ValueError('Pass --glm to both the head and body measurements, or to neither')
    roles = 'MGRZ' if 'Z' in head else 'MGR'
    data = {'schema': head['schema']}
    for role in roles:
        data[role] = join_ruler(role, head[role], body[role])
    if not motion['has_schedule'] or layer['source'] != 'OPAQUE v016b':
        raise ValueError('Use the matching travel schedule and opaque foot study')
    for side in 'RL':
        length = shape['sides'][side]['ap_length_U']
        if abs(length - toes['sides'][side]['length_U']) > .001:
            raise ValueError('Inconsistent AP support')
    data['M']['stocking'] = stocking(shape, toes, motion, layer)
    data['notes'] = head['notes'] + body['notes']
    if 'Z' in data:
        data['notes'].append(
            'Z.standing: wrist_height above physical sole, vertical wrist_drop and straight wrist_chord '
            'to the lowest skin tip, and tail envelope, all per 1000 of cap height. '
            'These are distinct from the exposed hand span and separate from the skirt.')
    return data


def format_rows(value, level=0):
    """One sample per row; preserve the floating point input to the cheek study."""
    short = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ': '))
    if len(short) < 151 or not isinstance(value, (list, dict)):
        return short
    inner = ' '*(level+1)
    if isinstance(value, dict):
        rows = [json.dumps(k)+': '+format_rows(v, level+1) for k, v in value.items()]
        left, right = '{', '}'
    else:
        rows = [format_rows(v, level+1) for v in value]
        left, right = '[', ']'
    return left+'\n'+inner+(',\n'+inner).join(rows)+'\n'+' '*level+right


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    keys = 'head body shape toes motion layer'.split()
    for key in keys:
        cli.add_argument(key, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    table = combine(*(json.loads(getattr(args, k).read_text('utf-8-sig')) for k in keys))
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        fp.write(format_rows(table)+'\n')


if __name__ == '__main__':
    main()
