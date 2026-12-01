#!/usr/bin/env python3
"""
Record AMBF reference data for the surrogate (vagen_src/surrogate.py).

For every seed: the reset state, the needle pose, SurgicAI's goal set, and the states
reached by a seeded random sequence of mid-level primitives. `scripts/surrogate_fidelity.py`
replays the same seeds and primitives in the surrogate and compares.

    $SIM_PYTHON scripts/record_ambf.py --out results/generalization/ambf_reference.json
(the env server must be stopped: one process drives the simulator at a time)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_sim_paths  # noqa: E402


def frame_to_matrix(frame) -> list:
    m = np.eye(4)
    for i in range(3):
        for j in range(3):
            m[i, j] = frame.M[i, j]
        m[i, 3] = frame.p[i]
    return m.tolist()


def random_primitives(rng, turns: int):
    """Moves / rotations up to 1.5x the per-turn limits, so clipping is exercised."""
    from vagen_src.parse import Primitive

    out = []
    for _ in range(turns):
        move = Primitive("move", tuple(round(float(v), 1) for v in rng.uniform(-30, 30, 3)))
        rot = Primitive("rotate", tuple(round(float(v), 1) for v in rng.uniform(-45, 45, 3)))
        out.append([move, rot])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="approach")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    p.add_argument("--first_seed", type=int, default=30000)
    p.add_argument("--episodes", type=int, default=40, help="per noise scale")
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--out", default="results/generalization/ambf_reference.json")
    args = p.parse_args()

    setup_sim_paths()
    from vagen_src.sim import SRCSim

    sim = SRCSim(task=args.task, camera_topic=None)
    env = sim.env
    record = {
        "task": args.task,
        "T_w_b": frame_to_matrix(env.psm_list[sim.psm_idx - 1].get_T_w_b()),
        "init_psm": [float(v) for v in np.asarray(env.psm_goal_list[sim.psm_idx - 1])],
        "random_range": [float(v) for v in env.random_range],
        "episodes": [],
    }
    for scale in args.scales:
        for k in range(args.episodes):
            seed = args.first_seed + k
            t0 = time.time()
            st = sim.reset(seed, needle_noise_scale=scale)
            ep = {
                "seed": seed, "scale": scale,
                "needle_T_w": frame_to_matrix(env.needle_kin.get_pose()),
                "grasp_angle": float(env.grasp_angle),
                "goal_reset": [float(v) for v in env.goal_obs],
                "multigoal": [[float(v) for v in g] for g in env.multigoal_obs],
                "state_reset": st, "turns": [],
            }
            rng = np.random.default_rng(seed)
            for prims in random_primitives(rng, args.turns):
                for prim in prims:
                    sim.execute(prim, 20.0, 30.0)
                ep["turns"].append({
                    "primitives": [str(q) for q in prims],
                    "goal": [float(v) for v in env.goal_obs],
                    "needle_T_w": frame_to_matrix(env.needle_kin.get_pose()),
                    "state": sim.state(),
                })
            ep["seconds"] = time.time() - t0
            record["episodes"].append(ep)
            print(f"scale {scale} seed {seed}: {ep['seconds']:.1f}s steps {sim.steps}", flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(record, f)
    print("saved", args.out)


if __name__ == "__main__":
    main()
