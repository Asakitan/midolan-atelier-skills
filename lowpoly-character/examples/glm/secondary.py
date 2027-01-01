"""Small synthetic hem and tail. No GLM assets or animation curves required."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from charbuild.cloth import guide_edges, local_deltas, simulate
from charbuild.motion import world_points

HZ, START, STOP = 96, 60, 156  # synthetic take: sample rate, first drive tick, stop tick
MU = .01  # m per U (centimetre)


def ease(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u*u)


def replay(file):
    """Read back additive translation channels in parent-before-child order."""
    with np.load(file, allow_pickle=False) as keys:
        delta = keys["local_delta_m"]
        for j, parent in enumerate(keys["parents"]):
            if parent >= 0:
                delta[:, j] += delta[:, parent]
        return world_points(keys["rest_U"] + delta / keys["meters_per_unit"],
                            keys["root_U"], keys["yaw_deg"])


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    ticks = np.arange(3*HZ + 1)
    seconds = ticks / HZ
    travel = np.zeros((len(ticks), 3))
    travel[:, 0] = 18.*ease((ticks-START)/60.)
    yaw = 48.*ease((ticks-108)/(STOP-108))

    # A closed 3 x 8 guide skirt, a bent 5-link chain and a moving knee.
    cols = 8
    angle = np.arange(cols) * (2.*np.pi/cols)
    cage = np.vstack([np.c_[r*np.sin(angle), np.full(cols, y), r*np.cos(angle)]
                      for y, r in [(0, 8), (-8, 11), (-16, 15)]])
    tail = np.array([[0, 1, -10], [0, 0, -16], [1, -2, -22],
                     [4, -3, -28], [8, -2, -31], [12, 2, -33]])
    rest = np.vstack([cage, tail])
    start = len(cage)  # tail root index, after all skirt rows
    edges = np.vstack([guide_edges(3, cols, closed=True),
                       start + guide_edges(len(tail))])
    pinned = np.r_[np.arange(cols), start]
    guide = world_points(np.broadcast_to(rest, (len(ticks), *rest.shape)), travel, yaw)
    knee = np.zeros((len(ticks), 2, 3))
    knee[:, :, 1] = [-13., -19.]
    knee[:, :, 2] = (7. + 5.6*np.sin(np.pi*np.clip((ticks-64)/48., 0., 1.))**4)[:, None]
    knee_world = world_points(knee, travel, yaw)
    radius = 3.
    capsules = np.c_[knee_world.reshape(len(ticks), 6), np.full(len(ticks), radius)][:, None]

    def solve(contact):
        return simulate(guide, edges, pinned, dt=1./HZ, meters_per_unit=MU,
                        frequency_hz=np.r_[np.repeat([4.3, 3.4, 2.4], cols),
                                           np.linspace(3.4, 1.65, len(tail))],
                        damping_ratio=.56, gravity_m_s2=(0., -.65, 0.),
                        capsules=contact, substeps=1, iterations=6)

    # A/B: the identical world drive without collision should hit the knee.
    free = solve(None)
    rel = (guide + free.offset)[:, :start] - knee_world[:, :1]
    axis = knee_world[:, 1:] - knee_world[:, :1]
    u = (rel*axis).sum(2, keepdims=True) / (axis*axis).sum(2, keepdims=True)
    dist = np.linalg.norm(rel - np.clip(u, 0., 1.)*axis, axis=2)
    free_hit = max(0., radius - float(dist.min()))
    result = solve(capsules)
    posed = guide + result.offset

    # The closed lattice is not a parent graph. Carriers translate; only the
    # root rotates. A production rotating chain also needs relative rotations.
    parents = np.r_[np.full(start, -1), -1, np.arange(start, len(rest)-1)]
    axes = world_points(np.broadcast_to(np.eye(3), (len(ticks), 3, 3)), np.zeros(3), yaw)
    bases = np.broadcast_to(axes.transpose(0, 2, 1)[:, None], (*guide.shape, 3))
    keys = local_deltas(result.offset, parents, bases, meters_per_unit=MU)
    np.savez(out/"keys.npz", time_s=seconds, root_U=travel, yaw_deg=yaw, meters_per_unit=MU,
             rest_U=rest, parents=parents, local_delta_m=keys)
    restored = replay(out/"keys.npz")
    local = world_points(restored - travel[:, None], np.zeros(3), -yaw)
    displacement = np.linalg.norm(local - local[START], axis=2)
    hem = displacement[:, start-cols:start].max(axis=1)
    tip = displacement[:, -1]
    drift = np.linalg.norm(guide[:, pinned] - restored[:, pinned], axis=2).max()

    def response(series):
        return dict(peak_U=float(series.max()), peak_s=float(seconds[series.argmax()]),
                    after_stop_U=float(series[STOP+1:].max()), last_quarter_s_U=float(series[-(HZ//4+1):].max()))

    report = dict(source="synthetic guides only", hz=HZ, meters_per_unit=MU,
                  start_s=START/HZ, stop_s=STOP/HZ, hem=response(hem), tail_tip=response(tip),
                  free_knee_intrusion_U=free_hit, constrained_intrusion_U=float(result.penetration.max()),
                  max_link_error_U=float(result.length_error.max()), pin_drift_U=float(drift),
                  replay_error_U=float(np.linalg.norm(restored-posed, axis=2).max()))
    np.savetxt(out/"response.csv", np.c_[seconds, hem, tip, result.length_error, result.penetration],
               delimiter=",", header="seconds,hem_U,tip_U,link_error_U,intrusion_U", comments="")
    text = json.dumps(report, indent=2, allow_nan=False)
    (out/"report.json").write_text(text+"\n", encoding="utf8")
    print(text)

    # Regression limits for this synthetic path only.
    shortest = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1).min()
    if free_hit <= .1 or max(result.penetration.max(), drift, report["replay_error_U"]) > 1e-9:
        raise ValueError("Check the knee path, anchor and parent-space conversion")
    if result.length_error.max() > .005 * shortest:
        raise ValueError("Link drift exceeds this fixture's budget")
    for name in ("hem", "tail_tip"):
        r = report[name]
        if r["last_quarter_s_U"] >= .01 * r["after_stop_U"]:
            raise ValueError(f"{name} has no after-swing, or has not settled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
