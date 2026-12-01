"""
The generalisation suite: one in-distribution condition and a set of shifts, each a
change of the environment config (and the turn cap it needs).

`trained` says whether the domain-randomised training distribution (scripts/train_sft.py
--dr wide) covers the shift; the rest are held out from every training run:

* interp   inside the randomised range, value not sampled
* extrap   outside the randomised range
* unseen   a factor that training never varies
"""

from __future__ import annotations

from typing import Any, Dict

BASE: Dict[str, Any] = {"task": "approach", "render_mode": "text", "prompt_format": "compact"}

#: name -> (config overrides, max_turns, backend kinds it runs on, relation to DR training)
CONDITIONS: Dict[str, Dict[str, Any]] = {
    "id":            {"cfg": {}, "turns": 8, "split": "id"},
    "needle_x2":     {"cfg": {"needle_noise_scale": 2.0}, "turns": 8, "split": "covered"},
    "needle_x3":     {"cfg": {"needle_noise_scale": 3.0}, "turns": 8, "split": "extrap"},
    "start_jitter":  {"cfg": {"start_jitter_mm": 20.0, "start_jitter_deg": 30.0}, "turns": 8, "split": "covered"},
    "limit_12_18":   {"cfg": {"max_move_mm": 12.0, "max_rotate_deg": 18.0}, "turns": 12, "split": "interp"},
    "limit_6_9":     {"cfg": {"max_move_mm": 6.0, "max_rotate_deg": 9.0}, "turns": 20, "split": "interp"},
    "limit_40_60":   {"cfg": {"max_move_mm": 40.0, "max_rotate_deg": 60.0}, "turns": 8, "split": "extrap"},
    "tol_tight":     {"cfg": {"trans_tol_mm": 1.5, "angle_tol_deg": 8.0}, "turns": 8, "split": "extrap"},
    "obs_noise":     {"cfg": {"obs_noise_mm": 1.0, "obs_noise_deg": 2.0}, "turns": 8, "split": "unseen"},
    "decimals_2":    {"cfg": {"obs_decimals": 2}, "turns": 8, "split": "unseen"},
    "paraphrase":    {"cfg": {"prompt_variant": "heldout"}, "turns": 8, "split": "unseen"},
    "combined":      {"cfg": {"needle_noise_scale": 2.0, "start_jitter_mm": 20.0, "start_jitter_deg": 30.0,
                              "max_move_mm": 12.0, "max_rotate_deg": 18.0, "prompt_variant": "heldout"},
                      "turns": 12, "split": "unseen"},
    # surrogate only: goals far outside the approach scene and the DR boxes
    "far":           {"cfg": {}, "turns": 12, "split": "extrap", "kind": "far"},
}
OOD = [c for c in CONDITIONS if c != "id"]
