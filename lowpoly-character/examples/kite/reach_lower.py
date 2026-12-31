"""An open, planted Kite stance, using only the stocking bars, view and flare.

The marks describe section centres, not joint positions. All stations below
are in unrotated paper units (x, v down, z forward); meshes stay Y-up.
"""
import numpy as np

from boots import boots
from fold_lower import _carry, _fan, _foot, _legs, _section, _sheet, _yaw
from pleats import pleats


def reach_lower(figure, marks):
    """Return the original seven cages at this static key, plus fit diagnostics."""
    sides = ('L', 'R')
    yaw = np.radians(marks['yaw_deg'])
    screen = _yaw(yaw)[0]
    targets = np.array([marks['ankles'][s] for s in sides], float)
    steering = targets.copy()
    original = {name: (_sheet(v), faces) for name, _, _, (v, faces) in boots(figure)}
    floor = figure['frame']['floor']

    # The shared IK solves for a centreline. Correct only its lateral command
    # using a real cloth cross-section after the outward shoe turn. Never move
    # an ankle up to the observed sock row or scale either segment to fit.
    meshes = {}
    for _ in range(5):
        control = dict(yaw_deg=marks['yaw_deg'], ankles=dict(zip(sides, steering)))
        rest, pose, _, _, shift = _legs(figure, control)
        station, links, contacts, fit = {}, {}, {}, {}
        for i, side in enumerate(sides):
            name = 'Leg.' + side
            neutral, faces = original[name]
            hip, _, ankle = pose[i]
            direction = ankle-hip
            angle = np.arctan2(direction[0], direction[1])
            shoe = _yaw(angle)
            points = _carry(neutral, rest[i], pose[i], shoe)
            meshes[name] = _sheet(points)
            x, row = targets[i]
            mid = _section(points, faces, row, screen)
            steering[i, 0] += x-mid
            joint = (ankle-[0., 0., 11.]) @ screen
            fit[side] = dict(target=[x, row], section=[mid, row], residual=mid-x,
                             joint_uv=[joint, ankle[1]], shoe_yaw_deg=np.degrees(angle))
            station[side] = pose[i].tolist()
            base, posed = np.linalg.norm(np.diff([rest[i], pose[i]], axis=1), axis=2)
            links[side] = dict(standing=base.tolist(), posed=posed.tolist(), delta=(posed-base).tolist())
            contacts[side] = _foot(neutral, points, floor)
        if max(abs(d['residual']) for d in fit.values()) < .01:
            break
    else:
        raise ValueError('Check the stance and the two lower stocking sections')

    for name, _, _, (p, _) in pleats(figure):
        if name == 'FlightSkirt':
            paper = _sheet(p)
            opened, hem = _fan(paper, np.asarray(figure['skirt']), yaw, marks['hem_span'])
            meshes[name] = p + (opened-paper)*[1., -1., 1.]
        else:
            meshes[name] = p.copy()
    record = dict(stations=station, links=links, contacts=contacts, ankles=fit,
                  pelvis_shift=shift.tolist(), hem=hem,
                  station_axes='Hip, knee, ankle in unrotated x, v down, z forward.',
                  assumptions=['Both soles are planted. Depth and bend planes are not measured.',
                               'Shoe yaw follows the lateral hip-to-ankle lean.',
                               'The skirt opens as one paired shell below the waist.'],
                  limits='One static key. Section centres and skirt span are inputs, not blind checks. '
                         'Contact heights refer to sole points, not display outlines.')
    return meshes, record
