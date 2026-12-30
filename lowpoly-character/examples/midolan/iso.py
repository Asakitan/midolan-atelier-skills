import sys
from pathlib import Path

import cv2
import numpy as np

here = (Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent) / 'renders'
panels = []
for name in ('front', 'iso', 'left', 'isoback', 'back'):
    im = cv2.imread(str(here / f'{sys.argv[1]}_{name}.png'), cv2.IMREAD_UNCHANGED)
    k = im[..., 3:] / 255.0
    im = (im[..., :3] * k + np.array([205, 210, 205]) * (1 - k)).astype(np.uint8)
    panels.append(im[:, 120:-120] if name in ('front', 'back') else im)
sheet = np.hstack(panels)
k = 2500 / sheet.shape[1]
cv2.imwrite(str(here / f'{sys.argv[1]}_iso.jpg'), cv2.resize(sheet, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [1, 92])
if sys.argv[1] == 'paint':
    panels = []
    for name in ('front', 'iso', 'left', 'isoback'):
        im = cv2.imread(str(here / f'head_{name}.png'), cv2.IMREAD_UNCHANGED)
        a = im[..., 3:] / 255.0
        panels.append((im[..., :3] * a + np.array([205, 210, 205]) * (1 - a)).astype(np.uint8))
    cv2.imwrite(str(here / 'head.jpg'), np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]), [1, 92])
    if len(sys.argv) == 5:
        def portrait(path, center, pupil_span, label):
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            scale = 175.0 / pupil_span
            transform = np.float32([[scale, 0, 240 - center[0] * scale], [0, scale, 285 - center[1] * scale]])
            aligned = cv2.warpAffine(frame, transform, (480, 510), flags=cv2.INTER_CUBIC)
            cv2.putText(aligned, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(aligned, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (40, 33, 36), 2, cv2.LINE_AA)
            return aligned

        reference = portrait(sys.argv[3], (387, 500), 175, 'REFERENCE')
        previous = portrait(sys.argv[4], (420, 516), 171, 'v002')
        current = portrait(here / 'head_front.png', (615, 516), 171, 'v003')
        cv2.imwrite(str(here / 'face.png'), np.hstack([reference, previous, current]))
    study = here.parent / 'study'
    if study.is_dir():
        stages = []
        for index, stage in enumerate(('clay', 'zones', 'behind', 'finish', 'target'), 1):
            frame = cv2.imread(str(study / f'study_{stage}.png'), cv2.IMREAD_UNCHANGED)
            alpha = frame[..., 3:] / 255.
            panel = (frame[..., :3] * alpha + np.array([224, 218, 211]) * (1 - alpha)).astype(np.uint8)
            panel = cv2.resize(panel, (528, 510), interpolation=cv2.INTER_AREA)
            cv2.putText(panel, f'0{index}   {stage.upper()}', (22, 40), cv2.FONT_HERSHEY_SIMPLEX, .75, (67, 43, 45), 2, cv2.LINE_AA)
            stages.append(panel)
        if not cv2.imwrite(str(here / 'study.png'), np.hstack(stages)):
            raise OSError('Unable to write study sheet')
