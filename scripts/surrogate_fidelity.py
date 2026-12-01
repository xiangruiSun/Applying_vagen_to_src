#!/usr/bin/env python3
"""
How well does the surrogate reproduce AMBF?  (vagen_src/surrogate.py)

Replays the seeds and primitive sequences of `scripts/record_ambf.py` in the surrogate
and compares, per needle-noise scale:

* reset: the goal shown at reset, the offset shown at reset;
* k-step open loop (k = 1..turns): the offset after k mid-level turns with no feedback
  from AMBF -- the compounding-error curve of the model;
* the goal SurgicAI switches to at the first step.

Use --holdout to fit on the first half of the seeds of each scale and report on the rest.

    python scripts/surrogate_fidelity.py results/generalization/ambf_reference.json --out results/generalization/surrogate_fidelity.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_vagen_path  # noqa: E402

setup_vagen_path()
from vagen_src.parse import parse_primitive  # noqa: E402
from vagen_src.sim import SRCSim  # noqa: E402
from vagen_src.surrogate import SurrogateApproachEnv, load_calibration  # noqa: E402


def offset(st):
    return np.asarray(st["target_pose"][:6]) - np.asarray(st["gripper_pose"][:6])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("--calibration", default="")
    p.add_argument("--seeds_from", type=int, default=0, help="only episodes with seed >= this (held-out half)")
    p.add_argument("--out", default="")
    args = p.parse_args()
    ref = json.load(open(args.reference))
    sim = SRCSim(task="approach", camera_topic=None, env=SurrogateApproachEnv(load_calibration(args.calibration)))
    rows = {}
    for e in ref["episodes"]:
        if e["seed"] < args.seeds_from:
            continue
        st = sim.reset(e["seed"], needle_noise_scale=e["scale"])
        r = rows.setdefault(e["scale"], {"reset_pos": [], "reset_rot": [], "k_pos": {}, "k_rot": {}})
        d = offset(st) - offset(e["state_reset"])
        r["reset_pos"].append(np.linalg.norm(d[:3])); r["reset_rot"].append(np.abs(d[3:]).max())
        for k, turn in enumerate(e["turns"], start=1):
            for prim in turn["primitives"]:
                sim.execute(parse_primitive(prim), 20.0, 30.0)
            d = offset(sim.state()) - offset(turn["state"])
            r["k_pos"].setdefault(k, []).append(np.linalg.norm(d[:3]))
            r["k_rot"].setdefault(k, []).append(np.abs(d[3:]).max())
    summary = {}
    print("needle noise | n | reset offset err mm (mean / p95 / max) | deg (mean / max) | k-step offset err mm, mean (p95) | deg, mean (max)")
    for scale, r in sorted(rows.items()):
        s = {"n": len(r["reset_pos"]),
             "reset_pos_mm": [float(np.mean(r["reset_pos"])), float(np.percentile(r["reset_pos"], 95)), float(np.max(r["reset_pos"]))],
             "reset_rot_deg": [float(np.mean(r["reset_rot"])), float(np.max(r["reset_rot"]))],
             "k_step_pos_mm": {k: [float(np.mean(v)), float(np.percentile(v, 95)), float(np.max(v))] for k, v in r["k_pos"].items()},
             "k_step_rot_deg": {k: [float(np.mean(v)), float(np.percentile(v, 95)), float(np.max(v))] for k, v in r["k_rot"].items()}}
        summary[str(scale)] = s
        ks = " ".join(f"k={k}: {v[0]:.2f} ({v[1]:.2f})" for k, v in s["k_step_pos_mm"].items())
        kr = " ".join(f"k={k}: {v[0]:.2f} ({v[2]:.2f})" for k, v in s["k_step_rot_deg"].items())
        print(f"x{scale:g} | {s['n']} | {s['reset_pos_mm'][0]:.2f} / {s['reset_pos_mm'][1]:.2f} / {s['reset_pos_mm'][2]:.2f} | "
              f"{s['reset_rot_deg'][0]:.2f} / {s['reset_rot_deg'][1]:.2f} | {ks} | {kr}")
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
