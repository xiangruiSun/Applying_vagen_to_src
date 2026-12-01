#!/usr/bin/env python3
"""
Fit the surrogate's needle model to AMBF reference episodes (scripts/record_ambf.py).

SurgicAI sets the needle at origin + (x, y) with yaw rz and lets it settle. The fit is
    position = p0 + G [x, y]         (least squares)
    rotation = Rz(g rz) R0           (g: yaw gain; R0: mean resting rotation, projected to SO(3))
The gains come out near 0.945 rather than 1: the needle pose AMBF reports half a second
after `set_pose` is not quite the commanded one.
with (x, y, rz) re-drawn from the episode's seed in SurgicAI's order.

    python scripts/fit_surrogate.py results/generalization/ambf_reference.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.surrogate import DEFAULT_CALIBRATION, rot_z  # noqa: E402

ref = json.load(open(sys.argv[1]))
base = np.asarray(ref["random_range"])            # SurgicAI's own range (recorded before any reset)
eps = ref["episodes"]
X, P, R, RZ, YAW = [], [], [], [], []
for e in eps:
    np.random.seed(e["seed"])
    r = base * e["scale"]
    x, y, rz = (np.random.uniform(-r[i], r[i]) for i in range(3))
    T = np.asarray(e["needle_T_w"])
    X.append([1.0, x, y]); P.append(T[:3, 3]); RZ.append(rz); YAW.append(np.arctan2(T[1, 0], T[0, 0]))
coef, *_ = np.linalg.lstsq(np.asarray(X), np.asarray(P), rcond=None)
yaw_gain = float(np.polyfit(RZ, YAW, 1)[0])
R = [rot_z(-yaw_gain * rz) @ np.asarray(e["needle_T_w"])[:3, :3] for rz, e in zip(RZ, eps)]
u, _, vt = np.linalg.svd(np.mean(R, axis=0))
cal = {"task": ref["task"], "T_w_b": ref["T_w_b"], "init_psm": ref["init_psm"],
       "random_range": [float(v) for v in base],
       "needle_p0": coef[0].tolist(), "needle_p_gain": coef[1:].T.tolist(), "needle_R0": (u @ vt).tolist(),
       "needle_yaw_gain": yaw_gain,
       "fitted_on": {"file": os.path.basename(sys.argv[1]), "episodes": len(eps)}}
res = np.asarray(P) - np.asarray(X) @ coef
print("episodes", len(eps), "| needle position residual mm: mean %.3f max %.3f" % (
    1000 * np.linalg.norm(res, axis=1).mean(), 1000 * np.linalg.norm(res, axis=1).max()))
for sc in sorted({e["scale"] for e in eps}):
    m = np.array([e["scale"] == sc for e in eps])
    print("  scale %g: residual mm mean %.3f max %.3f (n=%d)" % (
        sc, 1000 * np.linalg.norm(res[m], axis=1).mean(), 1000 * np.linalg.norm(res[m], axis=1).max(), m.sum()))
print("yaw gain", yaw_gain)
print("p0", coef[0], "\ngain\n", coef[1:].T)
out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_CALIBRATION
json.dump(cal, open(out, "w"), indent=1)
print("wrote", out)
