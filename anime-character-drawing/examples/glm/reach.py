"""GLM pose plate: registered bind projections, collar exposure and 2-link IK.

Only the adjacent measured station table, this skill, Pillow and NumPy are
needed. This is a drawing diagnostic, not a mesh loader or a collision test.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from charfit.camera import Camera


def arm_joint(rest, goal, pole_vector):
    """Strict two-link point solve; the pole is a direction from the shoulder."""
    a, b, w = np.asarray(rest, float)
    v, p = np.asarray(goal, float) - a, np.asarray(pole_vector, float)
    u, f, d = (np.linalg.norm(q) for q in (b-a, w-b, v))
    if not abs(u-f) < d < u+f:
        raise ValueError('Unreachable or singular wrist target; recheck depth and limb lengths')
    n = v/d
    m = p - (p @ n)*n
    if not np.linalg.norm(m) > 1.e-8*np.linalg.norm(p):
        raise ValueError('No elbow plane; mark a pole direction transverse to the reach')
    along = (u*u + d*d - f*f)/(2*d)
    height = np.sqrt(max(0., (u-along)*(u+along)))
    return a + n*along + m*(height/np.linalg.norm(m))


def measurements(data):
    result = {}
    for key in ('v001', 'v002b'):
        row = data[key]
        s, e, w = chain = np.asarray(row['chain'])
        tip = np.asarray(row['lowest_skin'])
        _, y_top, y_bottom = next(x for x in row['neck'] if x[0] == 0)
        lengths = {}
        for view, pts in [('front', Camera().project(chain)),
                          ('side', Camera(yaw=90).project(chain)), ('space', chain)]:
            a, b = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            lengths[view] = dict(upper=a, forearm=b, path=a+b)
        result[key] = dict(lengths_U=lengths, wrist_to_low_U=np.linalg.norm(tip-w),
                           shoulder_drop_U=s[1]-tip[1], wrist_drop_U=w[1]-tip[1],
                           wrist_to_sleeve_bottom_U=w[1]-row['sleeve_bottom_y'],
                           neck_exposure_U=y_top-y_bottom)
    h = data['heart']
    elbow = arm_joint(data['v002b']['chain'], h['wrist_goal_L'], h['pole_vector_L'])
    def gap(part):
        return np.linalg.norm(np.subtract(h['L'][part+'_pad'], h['R'][part+'_pad']))
    result['heart'] = dict(predicted_elbow_L_U=elbow.tolist(),
                           elbow_error_U=np.linalg.norm(elbow-h['L']['Forearm']),
                           wrist_error_U=np.linalg.norm(np.subtract(h['wrist_goal_L'], h['L']['Hand'])),
                           pad_gap_U={digit: gap(digit) for digit in ('Index', 'Thumb')})
    return result


PAPER, INK, MUTE, RULE = '#faf9f6', '#192838', '#526275', '#d2dae0'
OLD, TEAL, BLUE, PALE = '#ae5335', '#096e66', '#354e90', '#deefeb'


def plate(data, metrics):
    img = Image.new('RGB', (1660, 1100), PAPER)
    draw = ImageDraw.Draw(img)
    def text(x, y, msg, size=19, color=INK, anchor='la'):
        draw.text((x, y), msg, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)
    def line(points, ink=RULE, width=2):
        draw.line(list(map(tuple, points)), ink, width=width, joint='curve')
    def dot(p, ink, r=7):
        x, y = p
        draw.ellipse((x-r, y-r, x+r, y+r), fill=ink, outline=PAPER, width=2)

    text(42, 28, 'Z    /    GLM     +     SHOULDER TO WRIST', 32)
    text(42, 83, 'ORTHOGRAPHIC     /     L arm     /     1 U = 2 mm     /     Bind pose: sleeve section spans, bone pivots and lowest hand point', 19, MUTE)
    for x, title, ink in [(1200, 'v001', OLD), (1402, 'v002b', TEAL)]:
        line([(x, 55), (x+52, 55)], ink, 4)
        dot([x+26, 55], ink)
        text(x+63, 40, title, 22, ink)
    line([(42, 130), (1618, 130)], INK)
    line([(1057, 155), (1057, 1052)])
    for j, (yaw, name) in enumerate([(0, 'FRONT     /     X'), (90, 'SIDE     /     Z')]):
        left = 47+501*j
        text(left, 161, f'0{j+1}    {name}', 24)
        scale = 2.15
        origin = left + (69 if not j else 184)
        camera = Camera(scale=scale, yaw=yaw, principal=(origin, 111))
        line([(origin, 237), (origin, 935)])
        for y in range(80, 380, 40):
            py = 111+scale*y
            line([(left+50, py), (left+450, py)])
            text(left+42, py, f'-{y}', 16, MUTE, 'rm')
        for tag, stroke in [('v002b', TEAL), ('v001', OLD)]:
            record = data[tag]
            cuts = np.asarray(record['sleeve'])
            yy = 111-cuts[:, 0]*scale
            a, b = (origin+cuts[:, k]*scale for k in (1+2*j, 2+2*j))
            polygon = list(zip(a, yy)) + list(zip(b[::-1], yy[::-1]))
            if tag == 'v002b':
                draw.polygon(polygon, PALE)
            line([*polygon, polygon[0]], stroke)
        for tag, stroke in [('v001', OLD), ('v002b', TEAL)]:
            record = data[tag]
            pts = camera.project(record['chain']+[record['lowest_skin']])
            line(pts[:3], stroke, 5)
            line(pts[2:], stroke, 2)
            for p in pts[:3]:
                dot(p, stroke)
            x, y = pts[-1]
            line([(x-6, y-6), (x+6, y+6)], stroke, 3)
            line([(x+6, y-6), (x-6, y+6)], stroke, 3)
        text(left, 959, 'Upper arm / forearm    |    projected total (U)', 18, MUTE)
        view = ('front', 'side')[j]
        for i, (tag, stroke) in enumerate([('v001', OLD), ('v002b', TEAL)]):
            row = metrics[tag]['lengths_U'][view]
            text(left, 990+i*31, '%s    %.2f  /  %.2f    |    %.2f' %
                 (tag, row['upper'], row['forearm'], row['path']), 20, stroke)

    text(1090, 161, '03    VISIBLE NECK', 24)
    text(1090, 200, 'Front, ink on   /   same scale within this pair', 18, MUTE)
    for i, (tag, stroke) in enumerate([('v001', OLD), ('v002b', TEAL)]):
        x = 1205+265*i
        rows = np.asarray(data[tag]['neck'])
        mid = np.flatnonzero(rows[:, 0] == 0).item()
        xs = x+rows[:, 0]*8
        top, bottom = (250-(rows[:, k]+31)*8 for k in (1, 2))
        polygon = list(zip(xs, top)) + list(zip(xs[::-1], bottom[::-1]))
        draw.polygon(polygon, '#f4e3db' if not i else PALE)
        line(zip(xs, top), INK, 3)
        line(zip(xs, bottom), INK, 3)
        line([(x, top[mid]), (x, bottom[mid])], stroke, 3)
        dot((x, top[mid]), stroke, 5)
        dot((x, bottom[mid]), stroke, 5)
        text(x, 456, '%s    %.2f U' % (tag, metrics[tag]['neck_exposure_U']), 20, stroke, 'ma')
    line([(1090, 514), (1618, 514)])
    text(1090, 542, '04    HEART    /    2.0 s', 24)
    text(1090, 581, 'Front   /   dots: finger joints   +   red: pad contacts', 18, MUTE)
    lens = Camera(scale=2.49, principal=(1354, 445))
    for side in 'RL':
        pose = data['heart'][side]
        arm = lens.project([pose[k] for k in ('UpperArm', 'Forearm', 'Hand')])
        line(arm, BLUE, 4)
        for p in arm:
            dot(p, BLUE)
        for digit in ('Index', 'Thumb'):
            path = lens.project([pose['Hand'], *pose[digit], pose[digit+'_pad']])
            line(path, TEAL, 3)
            for p in path[1:-1]:
                dot(p, TEAL, 5)
            dot(path[-1], OLD, 6)
    text(1090, 901, 'Upper arm / forearm    |    3D total (U)', 18, MUTE)
    for i, (tag, color) in enumerate([('v001', OLD), ('v002b', TEAL)]):
        s = metrics[tag]['lengths_U']['space']
        text(1090, 932+31*i, '%s    %.2f  /  %.2f    |    %.2f' %
             (tag, s['upper'], s['forearm'], s['path']), 20, color)
    text(1090, 1017, 'X = lowest skin point, not the cuff or wrist.', 18, MUTE)
    return img


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    data = json.loads((HERE/'reach.json').read_text(encoding='utf-8'))
    result = measurements(data)
    if max(result['heart'][name] for name in ('elbow_error_U', 'wrist_error_U')) > .001:
        raise ValueError('Check v002b calibration, depth and pole direction')
    img = plate(data, result)
    args.out.mkdir(parents=True, exist_ok=False)
    img.save(args.out/'reach.png')
    (args.out/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
