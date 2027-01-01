"""Transverse contact and local depth relief: synthetic control and optional GLB pair."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]/'scripts')]
from charbuild.surfaces import transverse_pairs

LOCK, STRAP = 'Hair.Mantle.L', 'Crown.Bow.Stream.A.L'
GATES = [(None, 0), ('Run', 24), ('Arrival', 727)]


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u*u*(3. - 2.*u)


def relief(x, y):
    """Native unscaled portrait chart, not GLB metres. Only this edition."""
    return 4.8 * smooth((y-25)/16) * smooth((82-y)/17) * smooth((x-49)/14)


def control():
    # One common vertex, yet the opposite edge really pierces the other face.
    p = np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.], [1., 1., 1.], [1., 1., -1.]])
    tri = np.array([[0, 1, 2], [0, 3, 4]])
    crossing = transverse_pairs(p, tri)
    p[4] = [1., 2., 1.]
    only_tip = transverse_pairs(p, tri)

    # Tiny synthetic depth cut in concert with the same fixed orthographic gate.
    # Moving the patch back leaves its frontal projection exactly unchanged.
    hair = np.array([[65., 44., 41.], [74., 44., 41.], [65., 60., 41.]])
    ribbon = np.array([[66., 47., 40.], [69., 50., 42.], [70., 48., 42.]])
    face = np.array([[0, 1, 2]])
    before = transverse_pairs(hair, face, ribbon, face)
    moved = hair.copy()
    moved[:, 2] -= relief(*hair[:, :2].T)
    after = transverse_pairs(moved, face, ribbon, face)
    if crossing.tolist() != [[0, 1]] or len(only_tip) or len(before) != 1 or len(after):
        raise ValueError('Unexpected seam or depth regression')
    return dict(shared_corner_only=len(only_tip), shared_corner_with_crossing=len(crossing),
                patch_before=len(before), patch_after=len(after),
                frontal_shift_U=float(np.abs(moved[:, :2]-hair[:, :2]).max()))


def sample(path, *, current):
    from charbuild.delivery import read_scene
    from glm_edition import GLM_UNIT, GLM_ORIGIN, verify_glm
    scene = read_scene(path)
    _, bind = scene.sample()
    if current:
        verify_glm(scene, bind)
    lookup = {scene.nodes[i][0]['name']: i for i in bind}
    clips = {a['name']: i for i, a in enumerate(scene.source.doc['animations'])}
    lock, strap = lookup[LOCK], lookup[STRAP]
    p = bind[lock][0]/GLM_UNIT - GLM_ORIGIN
    result = {}
    for name, tick in GATES:
        parts = bind if name is None else scene.sample(clips[name], tick / 120.)[1]
        result[name or 'Bind'] = dict(tick=tick, face_pairs=len(
            transverse_pairs(*parts[lock], *parts[strap])))
    return p, bind[lock][1], result


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--glm', type=Path, help='Local GLM v002b production GLB')
    cli.add_argument('--before', type=Path, help='Matching GLM v002 GLB before lock relief')
    args = cli.parse_args()
    if args.before and not args.glm:
        cli.error('--before requires --glm')
    if args.out.exists():
        cli.error('Supply a new output directory')
    report = dict(synthetic=control())
    if args.glm:
        new, faces, report['v002b'] = sample(args.glm, current=True)
        if any(row['face_pairs'] for row in report['v002b'].values()):
            raise ValueError('Check the left lock against the front ribbon')
        if args.before:
            old, topology, report['v002'] = sample(args.before, current=False)
            if not np.array_equal(topology, faces) or old.shape != new.shape:
                raise ValueError('Need the matching pre-relief topology and vertex order')
            x, y = old[:, :2].T / .77
            shift = old - new
            dz = .77 * relief(x, y)
            error = np.abs(shift[:, 2]-dz).max()
            lateral = np.abs(shift[:, :2]).max()
            if (max(lateral, error) > .001 or report['v002']['Run']['face_pairs'] == 0):
                raise ValueError('Not the expected v002/v002b local control pair')
            report['comparison'] = dict(max_xy_change_U=float(lateral),
                                        max_retreat_U=float(shift[:, 2].max()),
                                        formula_max_error_U=float(error))
    args.out.mkdir(parents=True)
    result = json.dumps(report, allow_nan=False, indent=2)
    (args.out/'clearance.json').write_text(result+'\n', encoding='utf8')
    print(result)


if __name__ == '__main__':
    run()
