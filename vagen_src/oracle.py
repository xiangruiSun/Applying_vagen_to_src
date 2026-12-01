"""
The reference policy for the compact prompts, and the reply it would write.

It reads only the observation text (any prompt variant, offset or pose mode), so it is a
policy the language model could implement, and it is the labeller for supervised
training (scripts/train_sft.py):

* offset     = what the observation shows (pose mode: target minus gripper, per number);
* action     = the offset clipped to the per-turn limits; `gripper(close)` only in the
               turn whose motion is not clipped (the system prompt's rule);
* perception = the offset;
* prediction = offset minus the clipped action, jaw closed if the turn closes it.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .prompt import REASON_SECTIONS

_MM = re.compile(r"\(([^()]*)\) mm")
_DEG = re.compile(r"\(([^()]*)\) deg")
_JAW = re.compile(r"\b(open|closed)\s*$")
EPS = 0.05


def read_observation(obs_str: str) -> Optional[Dict]:
    """(offset, jaw_open) as displayed, or None if the text has no pose line."""
    rows = []
    jaw_open = True
    for line in obs_str.splitlines():
        if "move(" in line or "rotate(" in line or "gripper(" in line:
            continue                      # "Last action" / "Expert hint" lines
        mm, deg = _MM.search(line), _DEG.search(line)
        if not (mm and deg):
            continue
        try:
            rows.append([float(v) for v in mm.group(1).split(",")] + [float(v) for v in deg.group(1).split(",")])
        except ValueError:
            return None
        j = _JAW.search(line)
        if j:
            jaw_open = j.group(1) == "open"
    if len(rows) == 1:
        offset = rows[0]
    elif len(rows) == 2:                  # gripper line, then target line
        offset = [round(t - g, 4) for g, t in zip(rows[0], rows[1])]
    else:
        return None
    return {"offset": offset, "jaw_open": jaw_open}


def _clip(values: Sequence[float], limit: float) -> List[float]:
    return [max(-limit, min(limit, float(v))) for v in values]


def plan(offset: Sequence[float], jaw_open: bool, max_move_mm: float, max_rotate_deg: float,
         needs_jaw_close: bool = True) -> Tuple[List[str], List[float], bool]:
    """(actions, offset left after them, jaw open afterwards)."""
    off = [round(float(v), 1) for v in offset[:6]]
    move, rot = _clip(off[:3], max_move_mm), _clip(off[3:], max_rotate_deg)
    actions = []
    if max(abs(v) for v in move) >= EPS:
        actions.append("move(" + ", ".join(f"{v:.1f}" for v in move) + ")")
    if max(abs(v) for v in rot) >= EPS:
        actions.append("rotate(" + ", ".join(f"{v:.1f}" for v in rot) + ")")
    reaches = move == off[:3] and rot == off[3:]
    close = needs_jaw_close and jaw_open and reaches
    if close or not actions:
        actions.append("gripper(close)")
        close = True
    left = [round(o - a, 1) + 0.0 for o, a in zip(off, move + rot)]
    return actions, left, (jaw_open and not close)


def sentence(offset: Sequence[float], jaw_open: bool) -> str:
    p, o = offset[:3], offset[3:6]
    return (f"offset position ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm, "
            f"orientation ({o[0]:.1f}, {o[1]:.1f}, {o[2]:.1f}) deg, jaw {'open' if jaw_open else 'closed'}")


def reply(obs_str: str, max_move_mm: float = 20.0, max_rotate_deg: float = 30.0, reason: str = "none",
          action_sep: str = "|", needs_jaw_close: bool = True) -> str:
    seen = read_observation(obs_str)
    if seen is None:
        return "<answer>gripper(close)</answer>"
    off = [round(float(v), 1) + 0.0 for v in seen["offset"]]
    actions, left, jaw_after = plan(off, seen["jaw_open"], max_move_mm, max_rotate_deg, needs_jaw_close)
    out = ""
    if "perception" in REASON_SECTIONS[reason]:
        out += f"<perception>{sentence(off, seen['jaw_open'])}</perception>"
    if "prediction" in REASON_SECTIONS[reason]:
        out += f"<prediction>{sentence(left, jaw_after)}</prediction>"
    return out + f"<answer>{action_sep.join(actions)}</answer>"
