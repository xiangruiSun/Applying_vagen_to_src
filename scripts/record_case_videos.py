#!/usr/bin/env python3
"""
Camera recordings of stored episodes, for case-study figures and demo videos.

Replays the replies of an episode from an `*.episodes.jsonl` file (scripts/eval_suite.py)
in AMBF with the same seed and condition, grabbing the left camera every few low-level
steps. Per case it writes `<name>.mp4` and `<name>_turns.png` (the frame at the end of
each turn); `overview.png` puts the cases side by side. The replies are replayed, not
regenerated: an episode recorded on the surrogate (see `source`) runs in AMBF with
whatever small difference the surrogate has.

    $SIM_PYTHON scripts/record_case_videos.py          (env server stopped)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_sim_paths, setup_vagen_path  # noqa: E402

R = "results/generalization"
CASES = [  # name, title, episodes file, condition, seed
    ("untrained_compact", "Untrained Qwen3-0.6B, compact prompt", f"{R}/surrogate/untrained.episodes.jsonl", "id", 20010),
    ("grpo_compact", "GRPO compact (2026-11-25)", f"{R}/remote/grpo_ambf_compact.episodes.jsonl", "id", 20010),
    ("grpo_rag", "GRPO rag (2026-11-25)", f"{R}/remote/grpo_ambf_rag.episodes.jsonl", "id", 20010),
    ("sft_pose_wm_dr", "Supervised, pose obs + world model, randomised", f"{R}/remote/sft_pose_wm_dr.episodes.jsonl", "id", 20010),
    ("grpo_rag_needle_x3", "GRPO rag, needle noise x3", f"{R}/remote/grpo_ambf_rag.episodes.jsonl", "needle_x3", 20010),
    ("sft_pose_wm_dr_needle_x3", "Supervised + world model, needle noise x3", f"{R}/remote/sft_pose_wm_dr.episodes.jsonl", "needle_x3", 20010),
]


def find(path, condition, seed):
    for line in open(path):
        e = json.loads(line)
        if e["condition"] == condition and e["seed"] == seed:
            return e
    raise KeyError((path, condition, seed))


def caption(img: Image.Image, lines) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + 16 * len(lines) + 8), (20, 20, 20))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    for i, text in enumerate(lines):
        d.text((6, img.height + 4 + 16 * i), text, fill=(235, 235, 235))
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else f"{R}/media"
    os.makedirs(out_dir, exist_ok=True)
    setup_sim_paths(); setup_vagen_path()
    from vagen_src.parse import parse_primitives, parse_response
    from vagen_src.prompt import REASON_SECTIONS
    from vagen_src.sim import SRCSim
    from vagen_src.suite import CONDITIONS

    sim = SRCSim(task="approach", image_size=(640, 480))
    keys = ("needle_noise_scale", "start_jitter_mm", "start_jitter_deg", "trans_tol_mm", "angle_tol_deg")
    overview = []
    for name, title, path, condition, seed in CASES:
        ep = find(path, condition, seed)
        cfg = CONDITIONS[condition]["cfg"]
        sim.reset(seed, **{k: v for k, v in cfg.items() if k in keys})
        frames, ends = [], []
        state = {"turn": 0, "answer": ""}

        def shot():
            st = sim.state()
            lines = [f"{title} | seed {seed}, {condition}",
                     f"turn {state['turn']}/{ep['num_turns']}: {state['answer']}"[:100],
                     f"low-level step {st['low_level_steps']}  error {st['trans_error_mm']:.1f} mm / "
                     f"{st['angle_error_deg']:.0f} deg  jaw {'open' if st['jaw'] > 0.4 else 'closed'}"
                     + ("  SUCCESS" if st["success"] else "")]
            frames.append(caption(sim.image(), lines))

        step = sim.low_level_step

        def traced(action):
            ok = step(action)
            if sim.steps % 2 == 0 or ok:
                shot()
            return ok

        sim.low_level_step = traced
        shot()
        for k, turn in enumerate(ep["turns"], start=1):
            sections = ("perception", "prediction") if "<perception>" in turn["response"] else ()
            parsed = parse_response(turn["response"], prompt_format="compact", sections=sections)
            prims, _ = parse_primitives(parsed["actions"])
            state.update(turn=k, answer="|".join(str(p) for p in prims) or "(invalid)")
            for prim in prims:
                if sim.done:
                    break
                sim.execute(prim, cfg.get("max_move_mm", 20.0), cfg.get("max_rotate_deg", 30.0))
            shot()
            ends.append(frames[-1])
            if sim.done:
                break
        sim.low_level_step = step
        frames += [frames[-1]] * 15                       # hold the last frame
        tmp = os.path.join(out_dir, f"_{name}")
        os.makedirs(tmp, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(os.path.join(tmp, f"{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", os.path.join(tmp, "%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", os.path.join(out_dir, f"{name}.mp4")], check=True)
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
        ends = ends[:6]
        sheet = Image.new("RGB", (sum(f.width for f in ends), ends[0].height), (0, 0, 0))
        x = 0
        for f in ends:
            sheet.paste(f, (x, 0)); x += f.width
        sheet.save(os.path.join(out_dir, f"{name}_turns.png"))
        overview.append(frames[-1])
        print(f"{name}: replay success={sim.success} (recorded {ep['success']}), turns {len(ep['turns'])}, "
              f"steps {sim.steps}, {len(frames)} frames", flush=True)
    cols = 2
    w, h = overview[0].size
    grid = Image.new("RGB", (cols * w, -(-len(overview) // cols) * h), (0, 0, 0))
    for i, f in enumerate(overview):
        grid.paste(f, ((i % cols) * w, (i // cols) * h))
    grid.save(os.path.join(out_dir, "overview.png"))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
