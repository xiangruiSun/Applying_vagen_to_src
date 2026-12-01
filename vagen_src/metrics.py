"""
Metrics over episode records (vagen_src/runner.py).

Task
  success            success rate, with a Wilson 95% interval
  turns / steps      model turns and SurgicAI low-level steps, successful episodes
  spl                success weighted by turn efficiency: mean of
                     success * oracle_turns / max(turns, oracle_turns), where
                     oracle_turns is what cancelling the start offset under the per-turn
                     limits takes (Anderson et al. 2018's SPL with turns as path length)
  premature_close    share of episodes in which the jaw was closed at the end of a turn
                     that did not succeed (closing away from the target)
  format             share of turns with a strictly well-formed reply
World model (replies with <perception> / <prediction>)
  se_mae_mm/deg      |stated offset - true offset before the turn|, mean over the 3 numbers
  se_acc             share of turns with all six numbers within 0.5 mm / 1 deg
  tp_mae_mm/deg      |predicted offset - true offset after the turn|
  tp_acc             all six within 0.5 mm / 1 deg and the jaw state right
  tp_acc_t2          the same on turns >= 2 (in `approach` SurgicAI switches the goal at
                     the first step, which no agent can foresee on turn 1)
  consistency        the prediction equals the stated/visible offset minus the executed
                     (clipped) action -- the agent's dynamics are right whatever it perceived
  faithful           the action cancels the offset the agent itself stated (clipped)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

POS_TOL, ROT_TOL = 0.5, 1.0
_PRIM = re.compile(r"(move|rotate)\(([^)]*)\)")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def oracle_turns(start_offset: Sequence[float], max_move_mm: float, max_rotate_deg: float) -> int:
    off = np.abs(np.asarray(start_offset, dtype=float))
    return max(1, int(math.ceil(max(off[:3].max() / max_move_mm, off[3:].max() / max_rotate_deg) - 1e-9)))


def _executed(actions: List[str], max_move: float, max_rot: float) -> np.ndarray:
    total = np.zeros(6)
    for a in actions or []:
        m = _PRIM.match(a)
        if not m:
            continue
        v = np.array([float(x) for x in m.group(2).split(",")])
        if m.group(1) == "move":
            total[:3] += np.clip(v, -max_move, max_move)
        else:
            total[3:] += np.clip(v, -max_rot, max_rot)
    return total


def _six(desc: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if not desc or desc.get("position") is None or desc.get("orientation") is None:
        return None
    return np.array(list(desc["position"]) + list(desc["orientation"]), dtype=float)


def _within(err: np.ndarray) -> bool:
    return bool(np.all(err[:3] <= POS_TOL) and np.all(err[3:] <= ROT_TOL))


def summarize(episodes: List[Dict[str, Any]], env_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = env_cfg or {}
    max_move, max_rot = float(cfg.get("max_move_mm", 20.0)), float(cfg.get("max_rotate_deg", 30.0))
    n = len(episodes)
    ok = [e for e in episodes if e["success"]]
    lo, hi = wilson(len(ok), n)
    spl, premature = [], 0
    turns_all = [t for e in episodes for t in e["turns"]]
    for e in episodes:
        if e.get("start_offset") is not None:
            best = oracle_turns(e["start_offset"], max_move, max_rot)
            spl.append(float(bool(e["success"])) * best / max(e["num_turns"], best))
        premature += any(t.get("jaw_closed") and not t.get("success") for t in e["turns"])
    out: Dict[str, Any] = {
        "episodes": n, "successes": len(ok), "success": len(ok) / n if n else 0.0, "ci_lo": lo, "ci_hi": hi,
        "turns": float(np.mean([e["num_turns"] for e in ok])) if ok else float("nan"),
        "steps": float(np.mean([e["low_level_steps"] for e in ok])) if ok else float("nan"),
        "traj_mm": float(np.mean([e["traj_length_mm"] for e in ok])) if ok else float("nan"),
        "spl": float(np.mean(spl)) if spl else float("nan"),
        "premature_close": premature / n if n else 0.0,
        "format": float(np.mean([t["format_correct"] for t in turns_all])) if turns_all else float("nan"),
        "final_trans_mm_fail": float(np.mean([e["trans_error_mm"] for e in episodes if not e["success"]])) if len(ok) < n else float("nan"),
    }
    # world model
    se, tp, tp2, cons, faith = [], [], [], [], []
    se_pos, se_rot, tp_pos, tp_rot = [], [], [], []
    for e in episodes:
        for k, t in enumerate(e["turns"]):
            wm = t.get("wm")
            if not wm:
                continue
            before, after = np.array(wm["offset_before"]), np.array(wm["offset_after"])
            done = _executed(wm.get("executed"), max_move, max_rot)
            perc, pred = _six(wm.get("perception")), _six(wm.get("prediction"))
            if wm.get("perception") is not None:
                if perc is None:
                    se.append(False)
                else:
                    err = np.abs(perc - before)
                    se.append(_within(err)); se_pos.append(err[:3].mean()); se_rot.append(err[3:].mean())
                    want = np.r_[np.clip(perc[:3], -max_move, max_move), np.clip(perc[3:], -max_rot, max_rot)]
                    faith.append(bool(np.all(np.abs(done - want) <= 0.11)))
            if wm.get("prediction") is not None:
                if pred is None:
                    tp.append(False)
                    hit = False
                else:
                    err = np.abs(pred - after)
                    hit = _within(err) and wm["prediction"].get("jaw") == wm["jaw_after"]
                    tp.append(hit); tp_pos.append(err[:3].mean()); tp_rot.append(err[3:].mean())
                    ref = perc if perc is not None else np.round(before, 1)
                    cons.append(bool(np.all(np.abs(pred - (ref - done)) <= 0.16)))
                if k >= 1:
                    tp2.append(hit)
    def mean(v):
        return float(np.mean(v)) if len(v) else None
    out.update({"se_acc": mean(se), "se_mae_mm": mean(se_pos), "se_mae_deg": mean(se_rot),
                "tp_acc": mean(tp), "tp_acc_t2": mean(tp2), "tp_mae_mm": mean(tp_pos), "tp_mae_deg": mean(tp_rot),
                "consistency": mean(cons), "faithful": mean(faith)})
    return out
