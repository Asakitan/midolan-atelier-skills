"""Compare baked cloth and hair controls with their undisturbed animation.

python -B cloth_response.py --input midolan_v014_cloth.json --out response.png --json response.json
v014: four world-space takes. v015: seven takes, additionally separating
heading and forward travel from secondary motion. No rig or solver is run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from motion_curves import CLIPS as TITLES
from plates import INK, MUTE, PAPER, RED, font, heading


CLIPS = {k: TITLES[k] for k in ('Idle', 'Wave', 'Peace', 'Step')}
KINETIC = {**CLIPS, 'Walk': '自然行走', 'Run': '轻快跑步', 'Turn': '转身'}
GROUPS = {'Skirt': '裙摆', 'Cuff.L': '左袖口', 'Cuff.R': '右袖口'}
SECTORS = ('Front', 'Front.L', 'Side.L', 'Back.L', 'Back', 'Back.R', 'Side.R', 'Front.R')
SKIRT = [f'Skirt{tier}.{s}' for tier in ('Upper', 'Mid', 'Hem') for s in SECTORS]
CUFFS = {s: [f'Cuff{tier}.{i:02d}.{s}' for tier in ('Mid', 'Edge') for i in range(8)]
         for s in 'LR'}
HAIR = ['HairNape', 'HairUpper', 'HairMiddle', 'HairTail', 'HairSweep.L',
        'HairTip.L', 'HairSweep.R', 'HairTip.R', 'HairTemple.L', 'HairTemple.R']
PARENTS = [-1]*56 + [-1, 56, 57, 58, 57, 60, 57, 62, -1, -1]
TEAL, GOLD, RULE = '#206f72', '#aa642b', '#d4ced7'
QUIET_MM = .01
SPEED_FLOOR, MIN_MATCH, MIN_MARGIN, MIN_SUPPORT = .5, .7, .002, 2/3


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _samples(sidecar):
    bones = sidecar['bones']
    names = {'Skirt': SKIRT, 'Cuff.L': CUFFS['L'], 'Cuff.R': CUFFS['R']}
    kinetic = len(bones) == 66
    if kinetic:
        if list(bones[56:]) != HAIR or sidecar.get('parents') != PARENTS:
            raise ValueError('Expected the ten ordered hair controls and their parent indices')
        names['Hair'] = HAIR
    expected = {bone for group in names.values() for bone in group}
    if len(bones) != len(expected) or set(bones) != expected:
        raise ValueError('Expected 56 garment controls, optionally followed by 10 hair controls')
    groups = {key: [bones.index(b) for b in group] for key, group in names.items()}
    fps = float(sidecar['fps'])
    if fps != 30:
        raise ValueError('Expected 30 fps cloth samples')
    clips = {}
    sequence = KINETIC if kinetic else CLIPS
    for key in ('guide', 'moves'):
        if set(sidecar[key]) != set(sequence):
            raise ValueError(f'{key}: expected {list(sequence)}')
    for name in sequence:
        guide, delta = (2. * np.asarray(sidecar[key][name], dtype=float) for key in ('guide', 'moves'))
        for field in (guide, delta):
            if field.shape != (121, len(bones), 3) or not np.isfinite(field).all():
                raise ValueError(f'{name}: expected finite XYZ data with shape (121, {len(bones)}, 3)')
        if kinetic:
            for key, shape in (('travel', (121,)), ('heading', (121,)), ('plant', (121, 2))):
                v = np.asarray(sidecar[key][name])
                if v.shape != shape or not np.isfinite(v).all() or (key == 'plant' and v.dtype != bool):
                    raise ValueError(f'{name}: invalid {key}, expected {shape}')
        # A child already includes its parents' world offsets. The viewer
        # needs their difference for a local undo; this comparison does not.
        clips[name] = guide, guide + delta, delta
    return fps, groups, clips


def _unturn(track, heading):
    """Remove the measured root yaw, not the independently animated torso."""
    a = np.radians(heading)[:, None]
    c, s = np.cos(a), np.sin(a)
    x, y, z = track.transpose(2, 0, 1)
    return np.stack((c*x+s*y, -s*x+c*y, z), axis=-1)


def _ring_heading(points):
    """Independent check: best-fit XY rotation of the upper skirt, in sewn order."""
    xy = points[:, :, :2]
    xy = xy - xy.mean(axis=1, keepdims=True)
    x, y = xy.transpose(2, 0, 1)
    dot = x@x[0] + y@y[0]
    cross = y@x[0] - x@y[0]
    if np.hypot(dot, cross).min() <= 1.e-8:
        return None
    return np.degrees(np.unwrap(np.arctan2(cross, dot)))


def _window(series, floor=0.):
    """First and last samples above 5% of the peak; not a lag estimate."""
    active = np.flatnonzero(series > max(floor, .05*series.max()))
    return [int(active[0]), int(active[-1])] if active.size else None


def _signals(sidecar, name, samples, groups, fps):
    guide, _, delta = samples
    travel = 2.*np.asarray(sidecar['travel'][name])
    speed = np.abs(np.gradient(travel)*fps)
    heading = np.asarray(sidecar['heading'][name], dtype=float)
    ring = _ring_heading(guide[:, groups['Skirt'][:8]])
    tips = [sidecar['bones'].index(b) for b in ('HairTail', 'HairTip.L', 'HairTip.R')]
    envelope = _norm(delta[:, tips]).max(axis=1)
    return travel, speed, heading-heading[0], ring, envelope


def _motion(sidecar, name, samples, groups, fps):
    travel, speed, yaw, ring, envelope = _signals(sidecar, name, samples, groups, fps)
    contact = np.asarray(sidecar['plant'][name], dtype=bool).sum(axis=1)
    return dict(travel_mm=round(float(travel[-1]-travel[0]), 4),
                peak_speed_mm_s=round(float(speed.max()), 4),
                speed_window=_window(speed, SPEED_FLOOR),
                flight_frames=int((contact[:-1] == 0).sum()),
                double_support_frames=int((contact[:-1] == 2).sum()),
                heading_net_deg=round(float(yaw[-1]), 4),
                heading_path_deg=round(float(np.abs(np.diff(yaw)).sum()), 4),
                skirt_net_deg=None if ring is None else round(float(ring[-1]-ring[0]), 4),
                skirt_path_deg=None if ring is None else round(float(np.abs(np.diff(ring)).sum()), 4),
                tip_window=_window(envelope, QUIET_MM),
                tip_peak_mm=round(float(envelope.max()), 5),
                tip_peak_frame=int(envelope.argmax()),
                tip_start_end_mm=envelope[[0, -1]].round(6).tolist())


def lag(guide, response, fps):
    """Velocity correlation over one cycle; positive k tests response[t+k].

    Do not infer a fraction of a frame from a broad, ambiguous or absent peak.
    Require agreement among the moving controls, not just a centroid swing.
    """
    result = dict(frames=None, ms=None, correlation=None)
    if max(_norm(a[-1]-a[0]).max() for a in (guide, response)) > QUIET_MM:
        return dict(result, status='open_loop')
    drive, actual = (np.diff(a, axis=0)*fps for a in (guide, response))
    e, f = ((v*v).sum(axis=(0, 2)) for v in (drive, actual))
    if min(e.mean(), f.mean()) < len(drive)*SPEED_FLOOR**2:
        return dict(result, status='weak_motion')
    delta = response-guide
    if _norm(delta-delta[0]).max() < QUIET_MM:
        return dict(result, status='no_dynamic_offset')
    shifts = np.arange(-round(.4*fps), round(.4*fps)+1)
    dots = np.array([(drive*np.roll(actual, -k, axis=0)).sum(axis=(0, 2)) for k in shifts])
    corr = dots.sum(axis=1)/np.sqrt(e.sum()*f.sum())
    i = int(corr.argmax())
    result['correlation'] = round(float(corr[i]), 5)
    if corr[i] < MIN_MATCH:
        return dict(result, status='weak_match')
    if i in (0, len(shifts)-1):
        return dict(result, status='search_limit')
    rival = corr[np.abs(shifts-shifts[i]) > 1].max()
    if corr[i]-rival < MIN_MARGIN or corr[i]-max(corr[i-1], corr[i+1]) < 1.e-6:
        return dict(result, status='ambiguous_peak')
    weights = np.sqrt(e*f)
    aligned = np.abs(dots.argmax(axis=0)-i) <= 1
    if weights[aligned].sum() < MIN_SUPPORT*weights.sum():
        return dict(result, status='inconsistent_controls')
    k = int(shifts[i])
    return dict(result, status='resolved', frames=k, ms=round(1000.*k/fps, 2))


def _seam(a, b, fps):
    """Max per-control vector gaps, not a difference of speed magnitudes."""
    dv = ((b[1]-b[0]) - (a[-1]-a[-2]))*fps
    return {'position_mm': round(float(_norm(b[0]-a[-1]).max()), 6),
            'velocity_gap_mm_s': round(float(_norm(dv).max()), 6)}


def analyse(sidecar):
    fps, groups, samples = _samples(sidecar)
    report = dict(fps=fps, frames=[0, 120], mm_per_unit=2,
                  on='guide + moves; XYZ world coordinates',
                  peak='Maximum 3D on-off difference across frames and controls',
                  lag='Circular XYZ velocity correlation, +/-12 frames; positive = response later; null = unresolved',
                  lag_gates=dict(max_loop_gap_mm=QUIET_MM, min_dynamic_offset_mm=QUIET_MM,
                                 min_speed_rms_mm_s=SPEED_FLOOR, min_correlation=MIN_MATCH,
                                 min_margin_beyond_one_frame=MIN_MARGIN,
                                 min_weighted_agreement_within_one_frame=MIN_SUPPORT),
                  seam='Max per-control position gap and one-sided velocity vector difference',
                  clips={})
    kinetic = 'Hair' in groups
    if kinetic:
        report.update(
            controls=len(sidecar['bones']),
            on='guide + moves in travelling world axes; cumulative hair offsets used once',
            chart='Guide and result relative to guide[0], after removing root heading; no travel added',
            lag='Heading-neutral '+report['lag'],
            windows='First/last frame above 5% of own peak, with floors 0.5 mm/s and 0.01 mm. '
                    'Speed = absolute travel gradient. Tip = largest offset of HairTail and both HairTip controls.',
            heading='Net signed and total absolute root yaw; independent unwrapped fit of the eight upper skirt guides',
            motion={name: _motion(sidecar, name, take, groups, fps)
                    for name, take in samples.items()})
    sequence = list(samples)
    for index, name in enumerate(sequence):
        next_name = sequence[(index+1) % len(sequence)]
        clip = report['clips'][name] = {'next': next_name}
        for part, ids in groups.items():
            guide, on, delta = (a[:, ids] for a in samples[name])
            off_axis, on_axis = guide, on
            if kinetic:
                off_axis, on_axis = (_unturn(a, sidecar['heading'][name]) for a in (guide, on))
            dist = _norm(delta)
            t, j = np.unravel_index(dist.argmax(), dist.shape)
            if not dist[t, j]:
                # When the two traces coincide, show the most active guide.
                j = int(_norm(off_axis-off_axis[0]).max(axis=0).argmax())
            peak = dict(frame=int(t), bone=sidecar['bones'][ids[j]],
                        guide_xyz_mm=guide[t, j].round(5).tolist(), on_xyz_mm=on[t, j].round(5).tolist())
            clip[part] = dict(
                max_offset_mm=round(float(dist[t, j]), 6),
                rms_offset_mm=round(float(np.sqrt(np.mean(dist[:-1]**2))), 6),
                max_guide_travel_mm=round(float(_norm(guide-guide[0]).max()), 5),
                max_on_travel_mm=round(float(_norm(on-on[0]).max()), 5),
                peak=peak, lag=lag(off_axis, on_axis, fps),
                loop_off=_seam(guide, guide, fps), loop_on=_seam(on, on, fps),
                loop_offset=_seam(delta, delta, fps),
                to_next_on=_seam(on, samples[next_name][1][:, ids], fps))
            if kinetic:
                clip[part].update(
                    heading_neutral_guide_mm=round(float(_norm(off_axis-off_axis[0]).max()), 5),
                    heading_neutral_on_mm=round(float(_norm(on_axis-on_axis[0]).max()), 5),
                    to_next_offset=_seam(delta, samples[next_name][2][:, ids], fps),
                    controls={sidecar['bones'][b]: dict(
                        frame=int(d.argmax()), max_offset_mm=round(float(d.max()), 6),
                        rms_offset_mm=round(float(np.sqrt(np.mean(d[:-1]**2))), 6))
                        for b, d in zip(ids, dist.T)})
    return report


def _delay_label(result):
    frames = result['frames']
    if frames is None:
        return '时差未判定'
    if not frames:
        return '同帧相关峰'
    return ('滞后' if frames > 0 else '超前') + f' {abs(frames)} 帧  ·  {abs(result["ms"]):g} ms'


def _value(x):
    return '<0.001' if 0 < x < .001 else f'{x:.3f}'.rstrip('0').rstrip('.')


def _chart(page, x, y, guide, on, delta, peak, w=650, h=215):
    """One fixed control per cell; separate ruler for the smaller difference."""
    g = ImageDraw.Draw(page)
    aa = 3
    tile = Image.new('RGB', ((w+1)*aa, (h+1)*aa), '#fffdfb')
    pen = ImageDraw.Draw(tile)
    off, active = (_norm(track-guide[0]) for track in (guide, on))
    gap = _norm(delta)
    xx = np.linspace(0, w, len(gap))
    top = max(.01, off.max(), active.max())
    bottom = max(.01, gap.max())
    yy = h-6 - 51*gap/bottom
    area = list(map(tuple, np.column_stack((xx, yy))*aa))
    pen.polygon([(0, (h-6)*aa), *area, (aa*w, (h-6)*aa)], fill='#f4e5d4')
    for t in range(0, len(gap), 30):
        pen.line((aa*xx[t], 0, aa*xx[t], aa*h), '#e0dbe0', aa)
        g.text((x+xx[t], y+h+18), f'{t}', font=font(17), anchor='mm', fill=MUTE)
    for line, label in ((8, _value(top)), (h-78, '0'), (h-57, _value(bottom)), (h-6, '0')):
        pen.line((0, line*aa, w*aa, line*aa), '#e6dfe4', aa)
        g.text((x-11, y+line), label, font=font(17), anchor='rm', fill=GOLD if line == h-57 else MUTE)
    if gap[peak]:
        pen.line((xx[peak]*aa, 0, xx[peak]*aa, h*aa), '#d2a57b', aa)
    for series, color in ((active, TEAL), (off, RED)):
        line = list(map(tuple, np.column_stack((xx, h-78-(h-86)*series/top))*aa))
        if color == TEAL:
            pen.line(line, color, 4*aa, joint='curve')
        else:
            pen.line(line, color, aa)
            for i in range(0, len(line)-1, 4):
                pen.line(line[i:i+2], color, 3*aa)
    pen.line(area, GOLD, 2*aa, joint='curve')
    if gap[peak]:
        u, v = area[peak]
        pen.ellipse((u-4*aa, v-4*aa, u+4*aa, v+4*aa), fill=GOLD)
    page.paste(tile.resize((w+1, h+1), Image.Resampling.LANCZOS), (x, y))


def _timeline(page, x, name, meta, sidecar, samples, groups):
    """Show the gait clock separately from the millimetre rulers below."""
    g = ImageDraw.Draw(page)
    y, w, h = 193, 560, 94
    left = x+390
    g.rounded_rectangle((x, y-17, x+978, y+139), radius=16, fill='#fffdfb')

    def label(row, value, color=INK):
        g.text((x+21, y+14+41*row), value, font=font(21 if row else 24),
               fill=color, anchor='lm')

    def window(span):
        return f'F{span[0]} – {span[1]}' if span else '未越阈值'

    for frame in range(0, 121, 30):
        u = left + frame*w/120
        g.line((u, y+3, u, y+h+6), RULE)
        g.text((u, y+h+22), str(frame), font=font(16), fill=MUTE, anchor='mm')
    if name == 'Walk':
        label(0, f'行走　{meta["travel_mm"]/1000:.2f} m')
        plant = np.asarray(sidecar['plant'][name])[:-1]
        for i, (side, color) in enumerate((('左脚', TEAL), ('右脚', RED))):
            label(i+1, f'{side}支撑　{plant[:, i].sum()} 帧', color)
            v = y+29+i*44
            g.text((left-18, v), 'LR'[i], font=font(18), fill=color, anchor='rm')
            g.line((left, v, left+w, v), RULE, 2)
            edges = np.flatnonzero(np.diff(np.r_[False, plant[:, i], False]))
            for a, b in edges.reshape(-1, 2):
                g.rectangle((left+a*w/120, v-8, left+b*w/120, v+8), color)
        return
    _, speed, yaw, ring, tip = _signals(sidecar, name, samples, groups, sidecar['fps'])
    if name == 'Run':
        label(0, f'跑步　{meta["travel_mm"]/1000:.2f} m')
        label(1, '行速　'+window(meta['speed_window']), TEAL)
        label(2, '发梢　'+window(meta['tip_window']), GOLD)
        traces = [(s/max(s.max(), 1.e-10), color) for s, color in ((speed, TEAL), (tip, GOLD))]
    else:
        label(0, f'转身　／　累计转角　{meta["heading_path_deg"]:.1f}°')
        label(1, f'根骨净转角　{meta["heading_net_deg"]:.1f}°', TEAL)
        label(2, '裙环净转角　'+('未判定' if ring is None else f'{ring[-1]:.1f}°'), RED)
        angles = [(yaw, TEAL)]
        if ring is not None:
            angles.append((ring, RED))
        low = min(a.min() for a, _ in angles)
        span = max(1., max(a.max() for a, _ in angles)-low)
        traces = [((a-low)/span, color) for a, color in angles]
    aa = 3
    layer = Image.new('RGBA', ((w+1)*aa, (h+10)*aa))
    pen = ImageDraw.Draw(layer)
    for a, color in traces:
        pts = list(zip(np.linspace(0, w*aa, len(a)), aa*(5+h*(1.-a))))
        if color == RED:
            for i in range(0, 120, 4):
                pen.line(pts[i:i+3], color, 3*aa)
        else:
            pen.line(pts, color, (4 if color == TEAL else 2)*aa, joint='curve')
    layer = layer.resize((w+1, h+10), Image.Resampling.LANCZOS)
    page.paste(layer, (left, y), layer)


def _kinetic_plate(sidecar, report, clips, groups):
    page = Image.new('RGB', (3074, 2548), PAPER)
    heading(page, '米多岚　／　发梢、裙摆与袖口', '7 段动作　·　66 个控制点　·　每段 4 秒　·　30 帧 / 秒')
    g = ImageDraw.Draw(page)

    def text(x, y, label, size=20, color=INK, face='sans', anchor='lm'):
        g.text((x, y), label, font=font(size, face), fill=color, anchor=anchor)

    text(44, 143, '驱动　／　虚线', 22, RED)
    text(305, 143, '跟动结果　／　实线', 22, TEAL)
    text(601, 143, '三维偏移　／　独立刻度', 22, GOLD)
    text(1035, 143, '每格固定追踪偏移最大的一点。上图为距驱动起点的距离，扣除根骨偏航，不计前进里程；下图为同帧开关之差。', 21, MUTE)
    text(page.width-44, 143, '纵轴  mm　／　横轴  帧', 21, MUTE, anchor='rm')
    for i, name in enumerate(('Walk', 'Run', 'Turn')):
        _timeline(page, 44+i*1004, name, report['motion'][name], sidecar, clips[name], groups)

    columns = ((365, 'Hair', '头发'), (1055, 'Skirt', '裙摆'),
               (1745, 'Cuff.L', '左袖口'), (2435, 'Cuff.R', '右袖口'))
    text(44, 386, '动作与接点', 28, INK, 'title')
    for x, part, label in columns:
        text(x, 386, label, 28, INK, 'title')
        text(x+116, 386, f'{len(groups[part])} 点', 20, MUTE)
        text(x+595, 386, '开关差峰值　／　整组时差', 18, MUTE, anchor='rm')
    for i, (name, title) in enumerate(KINETIC.items()):
        clip = report['clips'][name]
        y = 420+286*i
        g.line((44, y, page.width-44, y), RULE, 2)
        text(44, y+34, f'{i+1:02}', 26, RED, 'number')
        text(98, y+34, title, 27, INK, 'title')
        text(44, y+77, name, 23, MUTE, 'number')
        text(44, y+127, '接点最大差　／　全组', 18, MUTE)
        for k, (seam, field, label, unit) in enumerate((
                ('loop_on', 'position_mm', '首尾', 'mm'),
                ('loop_on', 'velocity_gap_mm_s', '速度差', 'mm/s'),
                ('to_next_on', 'position_mm', '接下段', 'mm'))):
            value = max(clip[part][seam][field] for part in groups)
            text(44, y+167+36*k, f'{label}　{_value(value)} {unit}', 19)
        guide, on, delta = clips[name]
        guide, on = (_unturn(track, sidecar['heading'][name]) for track in (guide, on))
        for x, part, _ in columns:
            item = clip[part]
            peak, delay = item['peak'], item['lag']['frames']
            k = sidecar['bones'].index(peak['bone'])
            text(x, y+30, peak['bone'], 19)
            caption = f'F{peak["frame"]}  ·  {_value(item["max_offset_mm"])} mm'
            text(x+323, y+30, caption if item['max_offset_mm'] else '开关相同', 19, GOLD, anchor='mm')
            timing = '未判定' if delay is None else '同帧峰'
            if delay:
                timing = ('滞后' if delay > 0 else '超前')+f' {abs(delay)} 帧'
            text(x+595, y+30, timing, 19, MUTE if delay is None else TEAL, anchor='rm')
            _chart(page, x, y+55, guide[:, k], on[:, k], delta[:, k], peak['frame'], w=595, h=182)
    g.line((44, 2422, page.width-44, 2422), RULE, 2)
    text(44, 2462, '跑步图将行速与三束发梢最大偏移分别按自身峰值折算，标出超过 5% 的首末帧。裙环角度由上层 8 点独立拟合，区分转身与往返摆动。', 20, MUTE)
    text(44, 2507, '时差取整组三维速度的循环相关峰；同帧峰不等于没有跟动。接点速度差用两侧单帧向量差分，末段接回首段。控制点曲线不代表布面净距。', 20, MUTE)
    return page


def draw(sidecar, report):
    fps, groups, clips = _samples(sidecar)
    if 'Hair' in groups:
        return _kinetic_plate(sidecar, report, clips, groups)
    page = Image.new('RGB', (2560, 1650), PAPER)
    heading(page, '米多岚　／　衣料动态响应', f'{fps:g} fps　·　每段 4 秒　·　56 个控制点　·　单位 mm')
    g = ImageDraw.Draw(page)

    def text(x, y, label, size=20, color=INK, face='sans', anchor='lm'):
        g.text((x, y), label, font=font(size, face), fill=color, anchor=anchor)

    text(44, 150, '驱动  /  关 · 虚线', 22, RED)
    text(306, 150, '响应  /  开 · 实线', 22, TEAL)
    text(565, 150, '开关差值 · 独立量尺', 22, GOLD)
    text(910, 150, '上图比较同一点相对驱动起点的距离　／　下图追踪该点的三维偏移，圆点标出全组最大值', 20, MUTE)
    columns = (365, 1115, 1865)
    text(44, 205, '动作与接点', 27, INK, 'title')
    for x, label, count in zip(columns, GROUPS.values(), ('24', '16 · L', '16 · R')):
        text(x, 205, label, 28, INK, 'title')
        text(x+119, 205, count, 22, MUTE, 'number')
    for i, (name, title) in enumerate(CLIPS.items()):
        clip = report['clips'][name]
        top = 242+331*i
        g.line((44, top, page.width-44, top), RULE, 2)
        text(44, top+38, f'{i+1:02}', 26, RED, 'number')
        text(98, top+38, title, 28, INK, 'title')
        text(44, top+83, name, 24, MUTE, 'number')
        text(44, top+159, '循环接点　／　全组最大', 18, MUTE)
        for j, (key, label, unit) in enumerate((('position_mm', '位置差', 'mm'),
                                               ('velocity_gap_mm_s', '速度差', 'mm/s'))):
            value = max(clip[part]['loop_on'][key] for part in GROUPS)
            text(44, top+202+40*j, f'{label}　{_value(value)} {unit}', 20)
        for x, part in zip(columns, GROUPS):
            result = clip[part]
            peak = result['peak']
            k = sidecar['bones'].index(peak['bone'])
            text(x, top+35, peak['bone'], 20)
            caption = f'F{peak["frame"]}  ·  {_value(result["max_offset_mm"])} mm'
            text(x+322, top+35, caption if result['max_offset_mm'] else '开关相同', 19, GOLD, anchor='mm')
            text(x+650, top+35, _delay_label(result['lag']), 20,
                 TEAL if result['lag']['frames'] is not None else MUTE, anchor='rm')
            _chart(page, x, top+64, *(a[:, k] for a in clips[name]), peak['frame'])
    g.line((44, 1567, page.width-44, 1567), RULE, 2)
    text(44, 1612, '横轴为帧号　／　时差取全组三维速度的循环互相关峰，非单点峰值时差　／　速度差取接点两侧单帧差分　／　数据来自控制点，不代表布面净距。', 20, MUTE)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('input', 'out', 'json'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.input, args.out, args.json)}) != 3:
        raise ValueError('Input, JSON report and PNG must be different paths')
    sidecar = json.loads(args.input.read_text(encoding='utf-8-sig'))
    report = analyse(sidecar)
    page = draw(sidecar, report)
    for path in (args.out, args.json):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    page.save(args.out, format='PNG')


if __name__ == '__main__':
    main()
