#!/usr/bin/env python3
"""
Paper figures from the committed results. Needs matplotlib, numpy and Pillow.

    python scripts/make_figures.py [--out results/figures]

Reads results/approach_20261125/ and results/generalization/ and writes one PNG per
figure, numbered in the order of the paper sections (see results/figures/README.md).
"""
import argparse
import csv
import glob
import json
import math
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "results", "generalization")
APP = os.path.join(ROOT, "results", "approach_20261125")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b0b0b0"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

POLICIES = [
    ("oracle", "Oracle"),
    ("untrained", "Untrained"),
    ("untrained_rag", "Untrained + hint"),
    ("grpo_ambf_compact", "GRPO compact"),
    ("grpo_ambf_rag", "GRPO rag"),
    ("sft_offset_none_narrow", "SFT offset, narrow"),
    ("sft_offset_none_dr", "SFT offset, DR"),
    ("sft_pose_none_narrow", "SFT pose, narrow"),
    ("sft_pose_none_dr", "SFT pose, DR"),
    ("sft_pose_wm_dr", "SFT pose + WM, DR"),
]
CONDS = ["id", "needle_x3", "start_jitter", "limit_6_9", "limit_40_60", "tol_tight", "obs_noise", "decimals_2",
         "paraphrase", "combined", "far"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


# ---------------------------------------------------------------- helpers
def load(sub):
    out = {}
    for p in glob.glob(os.path.join(GEN, sub, "*.json")):
        r = json.load(open(p))
        out[r["name"]] = r["conditions"]
    return out


def first_turn(name, seed=20000, cond="id", backend="surrogate"):
    with open(os.path.join(GEN, backend, f"{name}.episodes.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if e["seed"] == seed and e["condition"] == cond:
                return e["turns"][0]["obs"], e["turns"][0]["response"]
    raise KeyError((name, seed, cond))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, fontweight="bold")


def hbars(ax, labels, values, title, fmt, err=None):
    y = np.arange(len(labels))[::-1]
    top = max([v + (e or 0) for v, e in zip(values, err or [0] * len(values))] + [1e-9])
    ax.barh(y, values, height=0.62, color=BLUE, xerr=err,
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
    for yi, vi, ei in zip(y, values, err or [0] * len(values)):
        ax.text(vi + (ei or 0) + 0.02 * top, yi, fmt.format(vi), va="center", fontsize=8, color=INK)
    ax.set_title(title)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, top * 1.16)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def box(ax, x, y, w, h, title, body="", fill="#f3f7fd", edge=BLUE, mono=False, body_size=8, title_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=1.2))
    ax.text(x + 0.14, y + h - 0.12, title, ha="left", va="top", fontsize=title_size, fontweight="bold")
    if body:
        ax.text(x + 0.14, y + h - 0.48, body, ha="left", va="top", fontsize=body_size, color=INK2 if not mono else INK,
                family="monospace" if mono else None, linespacing=1.45)


def arrow(ax, p0, p1, label="", dy=0.14, style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12, color=INK2, lw=1.2,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, label, ha="center", va="center", fontsize=7.5,
                color=INK2)


def bullets(items, width):
    return "\n".join(textwrap.fill(t, width, initial_indent="- ", subsequent_indent="  ") for t in items)


# ================================================================ INTRODUCTION / METHODS
def fig01_overview(out):
    """Pipeline overview: the interaction loop on top, the three things varied below."""
    W, H = 12.0, 6.4
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axis("off")

    frame = Image.open(os.path.join(GEN, "media", "sft_pose_wm_dr_turns.png")).crop((0, 30, 640, 480))
    ih = 2.7 * frame.size[1] / frame.size[0]
    T = 5.65  # top of the loop row
    ax.imshow(frame, extent=(0.2, 2.9, T - ih, T), zorder=2)
    ax.text(0.2, T + 0.32, "Simulator: AMBF, SurgicAI approach task", fontsize=9.5, fontweight="bold", va="bottom")
    ax.text(0.2, T + 0.08, "the gripper must reach the grasp pose on the needle", fontsize=7.5, color=INK2,
            va="bottom")

    obs, resp = first_turn("sft_offset_none_dr", seed=20010, backend="remote")
    obs_txt = obs.replace("Offset: ", "Offset:\n ").replace(" mm, ", " mm,\n ").replace(" deg, ", " deg,\n ")
    ans_txt = resp.replace("<answer>", "").replace("</answer>", "").replace("|", " |\n")
    top, bot = T, T - ih
    box(ax, 3.35, bot, 3.25, top - bot, "Observation (text)", obs_txt, mono=True, body_size=7.2)
    box(ax, 7.0, bot, 1.65, top - bot, "Qwen3-0.6B", "language-model\npolicy, one reply\nper turn")
    box(ax, 9.05, bot, 2.75, top - bot, "Answer", "up to 3 primitives\n\n" + ans_txt, mono=True, body_size=7.5)
    mid = (top + bot) / 2
    arrow(ax, (2.95, mid), (3.3, mid))
    arrow(ax, (6.65, mid), (6.95, mid))
    arrow(ax, (8.7, mid), (9.0, mid))
    # return path: answer -> executor -> simulator
    yb = bot - 0.45
    ax.plot([10.4, 10.4, 1.55], [bot - 0.05, yb, yb], color=INK2, lw=1.2, solid_capstyle="round")
    arrow(ax, (1.55, yb), (1.55, bot - 0.05))
    ax.text(6.0, yb - 0.17, "executor: each primitive becomes SurgicAI low-level steps (1 mm, 3 deg, 0.05 jaw);"
            "  episode ends on success or after 300 steps", ha="center", fontsize=7.5, color=INK2)

    y0, h, w = 0.15, 2.6, 3.75
    box(ax, 0.2, y0, w, h, "A  Prompt designs", bullets([
        "compact: the gripper-to-target offset only",
        "pose: gripper pose and target pose, the model subtracts",
        "+ expert hint (rag): a retrieved expert action is appended to the observation",
        "+ world model (wm): the reply states <perception> and <prediction> before <answer>",
    ], 46), fill="#f3f7fd", edge=BLUE)
    box(ax, 0.2 + w + 0.2, y0, w, h, "B  Training", bullets([
        "GRPO in AMBF: 16 episodes per step, fixed start scene; compact (30 steps) and rag (60 steps)",
        "Supervised (SFT) in the surrogate: 3000 oracle-labelled turns, one epoch",
        "SFT data: narrow (approach scene only) or domain-randomised (starts, goals, action limits)",
        "Surrogate: fitted transition model, about 600 episodes/s, same seeds as AMBF",
    ], 46), fill="#fef4ee", edge=ORANGE)
    box(ax, 0.2 + 2 * (w + 0.2), y0, w, h, "C  Evaluation", bullets([
        "Shift suite: in-distribution plus 12 shifts (needle noise, start jitter, action limits, tolerance, "
        "observation noise, number format, held-out wording, far targets)",
        "Surrogate: 150-300 episodes per cell; AMBF confirmation: 30-50",
        "Compared with an oracle and SurgicAI BC, TD3+HER+BC",
        "Metrics: success, turns, SPL, early jaw closing, world-model accuracy",
    ], 46), fill="#eefaf7", edge=AQUA)

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    save(fig, out, "fig01_overview.png")


def fig02_prompt_designs(out):
    """What the model reads and writes under each prompt design (same episode, first turn)."""
    arms = [("sft_offset_none_dr", "compact: offset observation"),
            ("sft_pose_none_dr", "pose: gripper and target poses"),
            ("untrained_rag", "rag: offset + expert hint"),
            ("sft_pose_wm_dr", "wm: perception and prediction before the answer")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4))
    for ax, (name, title) in zip(axes.ravel(), arms):
        obs, resp = first_turn(name)
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.96, boxstyle="round,pad=0.0,rounding_size=0.02",
                                    fc="#fafafa", ec=NEUTRAL, lw=1))
        ax.text(0.03, 0.9, title, fontsize=10, fontweight="bold", va="center")
        o = "\n".join(textwrap.fill(line, 64, subsequent_indent="  ") for line in obs.split("\n"))
        r = resp.replace("><", ">\n<")
        r = "\n".join(textwrap.fill(line, 64, subsequent_indent="  ") for line in r.split("\n"))
        ax.text(0.03, 0.78, "observation", fontsize=8, color=BLUE, fontweight="bold", va="top")
        ax.text(0.03, 0.70, o, fontsize=7.6, family="monospace", va="top", linespacing=1.3)
        yr = 0.70 - 0.062 * (o.count("\n") + 1) - 0.04
        ax.text(0.03, yr, "reply", fontsize=8, color=ORANGE, fontweight="bold", va="top")
        ax.text(0.03, yr - 0.08, r, fontsize=7.6, family="monospace", va="top", linespacing=1.3)
    suptitle(fig, "The four prompt designs on the same first turn (seed 20000, in distribution)")
    fig.tight_layout()
    save(fig, out, "fig02_prompt_designs.png")


# ================================================================ EXPERIMENTAL SETUP
def fig03_surrogate_fidelity(out):
    d = json.load(open(os.path.join(GEN, "surrogate_fidelity.json")))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for s, color in zip(sorted(d, key=float), [BLUE, ORANGE, AQUA]):
        pts = [d[s]["reset_pos_mm"]] + [d[s]["k_step_pos_mm"][k] for k in sorted(d[s]["k_step_pos_mm"], key=int)]
        x = range(len(pts))
        ax.plot(x, [p[0] for p in pts], color=color, lw=2, marker="o", ms=6, markeredgecolor="white",
                markeredgewidth=1)
        ax.plot(x, [p[1] for p in pts], color=color, lw=1.2, ls="--")
        ax.text(3.1, pts[-1][0], f"needle noise x{float(s):.0f}", color=INK, va="center", fontsize=8)
    ax.plot([], [], color=INK2, lw=2, marker="o", ms=6, label="mean")
    ax.plot([], [], color=INK2, lw=1.2, ls="--", label="95th percentile")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_xticks(range(4), ["reset", "1 turn", "2 turns", "3 turns"])
    ax.set_xlim(-0.2, 4.1)
    ax.set_ylim(0, 3.6)
    ax.set_ylabel("offset error (mm)")
    ax.set_title("Surrogate against AMBF, open loop (50 held-out seeds per scale)")
    save(fig, out, "fig03_surrogate_fidelity.png")


# ================================================================ RESULTS
def fig04_training(out):
    runs = {}
    with open(os.path.join(APP, "training", "training_metrics.csv")) as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run"], []).append(row)
    series = [("compact_lr5e-6", "compact, lr 5e-6", BLUE, "-"),
              ("rag_lr5e-6", "rag (expert hint), lr 5e-6", ORANGE, "-"),
              ("compact_lr2e-5_collapsed", "compact, lr 2e-5 (collapsed)", NEUTRAL, "--")]
    panels = [("val_success", "Validation success (%)", 100.0, "o"),
              ("train_episode_score", "Training episode return", 1.0, None),
              ("train_episode_turns", "Training turns per episode", 1.0, None)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for ax, (col, title, scale, marker) in zip(axes, panels):
        for run, label, color, ls in series:
            pts = [(int(r["step"]), float(r[col]) * scale) for r in runs.get(run, []) if r[col] != ""]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=color, lw=2, ls=ls, marker=marker, ms=5, label=label,
                        markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title)
        ax.set_xlabel("GRPO step")
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="lower right", fontsize=8)
    suptitle(fig, "GRPO training in AMBF, Qwen3-0.6B (16 episodes per step)")
    fig.tight_layout()
    save(fig, out, "fig04_training_curves.png")


def fig05_baselines(out):
    with open(os.path.join(APP, "compare_approach.csv")) as f:
        rows = list(csv.DictReader(f))
    names = {"SurgicAI BC": "SurgicAI BC", "SurgicAI TD3_HER_BC": "SurgicAI TD3+HER+BC",
             "Qwen3-0.6B untrained, compact": "Untrained, compact", "Qwen3-0.6B trained compact (step 30)": "GRPO compact",
             "Qwen3-0.6B untrained, rag": "Untrained + hint", "Qwen3-0.6B trained rag (step 60)": "GRPO rag"}
    labels = [names.get(r["method"], r["method"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.9), sharey=True)
    hbars(axes[0], labels, [100 * float(r["success_rate"]) for r in rows], "Success (%)", "{:.0f}")
    hbars(axes[1], labels, [float(r["traj_length_mm"]) for r in rows], "Trajectory length (mm), mean and s.d.",
          "{:.0f}", err=[float(r["traj_length_std"]) for r in rows])
    hbars(axes[2], labels, [float(r["time_cost_steps"]) for r in rows], "Low-level steps, mean and s.d.",
          "{:.0f}", err=[float(r["time_cost_std"]) for r in rows])
    suptitle(fig, "In-distribution comparison with SurgicAI's policies in AMBF (100 episodes each; "
                  "length and steps over successes)")
    fig.tight_layout()
    save(fig, out, "fig05_baseline_comparison.png")


def fig06_heatmap(out):
    res = load("surrogate")
    rows = [(k, lab) for k, lab in POLICIES if k in res]
    m = np.full((len(rows), len(CONDS)), np.nan)
    for i, (k, _) in enumerate(rows):
        for j, c in enumerate(CONDS):
            if c in res[k]:
                m[i, j] = 100 * res[k][c]["success"]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.grid(False)
    im = ax.imshow(np.ma.masked_invalid(m), cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > 55 else INK)
    ax.set_xticks(range(len(CONDS)), CONDS, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows])
    ax.set_xticks(np.arange(-0.5, len(CONDS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("success (%)")
    cb.outline.set_visible(False)
    ax.set_title("Success rate (%) by shift condition, surrogate (150-300 episodes per cell)")
    save(fig, out, "fig06_success_by_shift.png")


def fig07_ambf(out):
    res = load("remote")
    rows = [("Oracle", {c: (v["successes"], v["episodes"]) for c, v in res["oracle"].items()})]
    for tag, lab in (("BC", "SurgicAI BC"), ("TD3_HER_BC", "SurgicAI TD3+HER+BC")):
        cells = {}
        for p in glob.glob(os.path.join(GEN, "baseline", "approach_*.json")):
            r = json.load(open(p))
            suffix = "" if r["condition"] == "id" else "_" + r["condition"]
            if os.path.basename(p) == f"approach_{tag}{suffix}.json":
                cells[r["condition"]] = (sum(bool(e["success"]) for e in r["episodes"]), len(r["episodes"]))
        rows.append((lab, cells))
    rows += [(lab, {c: (v["successes"], v["episodes"]) for c, v in res[k].items()})
             for k, lab in POLICIES if k in res and k != "oracle"]
    conds = ["id", "needle_x3", "combined"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, c in zip(axes, conds):
        for yi, (_, cells) in zip(y, rows):
            if c not in cells:
                ax.text(50, yi, "no prompt to change", ha="center", va="center", fontsize=8, color=INK2)
                continue
            k, n = cells[c]
            lo, hi = wilson(k, n)
            ax.plot([100 * lo, 100 * hi], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(100 * k / n, yi, "o", color=BLUE, ms=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(100 * lo - 2, yi, f"{100 * k / n:.0f}  (n={n})", ha="right", va="center", fontsize=8, color=INK)
        ax.set_title(c)
        ax.set_xlim(0, 103)
        ax.set_xlabel("success (%), Wilson 95% interval")
        ax.set_yticks(y, [lab for lab, _ in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    suptitle(fig, "Confirmation in the AMBF simulator")
    fig.tight_layout()
    save(fig, out, "fig07_ambf_confirmation.png")


def fig08_efficiency(out):
    res = load("surrogate")
    rows = [(k, lab) for k, lab in POLICIES if k in res and "id" in res[k]]
    labels = [lab for _, lab in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    hbars(axes[0], labels, [res[k]["id"]["turns"] for k, _ in rows], "Turns per successful episode", "{:.2f}")
    hbars(axes[1], labels, [100 * res[k]["id"]["spl"] for k, _ in rows], "SPL (%)", "{:.0f}")
    hbars(axes[2], labels, [100 * res[k]["id"]["premature_close"] for k, _ in rows],
          "Early jaw close (% of episodes)", "{:.0f}")
    axes[0].axvline(res["oracle"]["id"]["turns"], color=INK2, lw=1, ls=":")
    suptitle(fig, "Efficiency and jaw behaviour in distribution, surrogate")
    fig.tight_layout()
    save(fig, out, "fig08_efficiency.png")


def fig09_qualitative(out):
    """Final AMBF frames of seed 20010, cut from media/overview.png (640 x 536 tiles)."""
    img = Image.open(os.path.join(GEN, "media", "overview.png"))
    tiles = [((0, 0), "Untrained, compact", "fails: repeats its first action, ends 162 mm away"),
             ((1, 0), "GRPO compact", "grasps in 5 turns, 95 low-level steps"),
             ((0, 1), "GRPO rag", "grasps in 6 turns, 98 low-level steps"),
             ((1, 1), "SFT pose + WM, DR", "grasps in 2 turns, 63 low-level steps")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    for ax, ((cx, cy), title, sub) in zip(axes, tiles):
        ax.imshow(img.crop((cx * 640, cy * 536 + 30, cx * 640 + 640, cy * 536 + 480)))
        ax.set_title(title)
        ax.set_xlabel(sub, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    suptitle(fig, "Final frame of the same AMBF episode (seed 20010, in distribution)")
    fig.tight_layout()
    save(fig, out, "fig09_qualitative.png")


# ================================================================ ABLATION STUDY
def fig10_design_ablation(out):
    res = load("surrogate")
    rows = [(k, lab) for k, lab in POLICIES if k.startswith("sft_") and k in res]
    labels = [lab for _, lab in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.7), sharey=True)
    hbars(axes[0], labels, [100 * res[k]["far"]["success"] for k, _ in rows], "Success (%), far targets", "{:.0f}")
    hbars(axes[1], labels, [100 * res[k]["limit_6_9"]["premature_close"] for k, _ in rows],
          "Early jaw close (%), limits 6/9", "{:.0f}")
    hbars(axes[2], labels, [100 * res[k]["limit_40_60"]["spl"] for k, _ in rows], "SPL (%), limits 40/60", "{:.0f}")
    suptitle(fig, "Observation, training data and world-model sections: where each choice shows (surrogate, "
                  "150 episodes per cell)")
    fig.tight_layout()
    save(fig, out, "fig10_design_ablation.png")


def fig11_rag_ablation(out):
    res = load(os.path.join("rag_ablation", "surrogate"))
    rows = [("rag00_hint_la15", "Untrained, hint (lookahead 15)"),
            ("rag60_hint_la15", "GRPO rag, hint 15 (as trained)"),
            ("rag60_no_hint", "GRPO rag, no hint"),
            ("rag60_hint_la5", "GRPO rag, hint 5"),
            ("rag60_hint_la30", "GRPO rag, hint 30"),
            ("compact30_no_hint", "GRPO compact, no hint (as trained)"),
            ("compact30_with_hint", "GRPO compact, hint 15")]
    rows = [(k, lab) for k, lab in rows if k in res]
    labels = [lab for _, lab in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.0), sharey=True)
    hbars(axes[0], labels, [res[k]["id"]["turns"] for k, _ in rows], "Turns, in distribution", "{:.2f}")
    hbars(axes[1], labels, [100 * res[k]["id"]["spl"] for k, _ in rows], "SPL (%), in distribution", "{:.0f}")
    hbars(axes[2], labels, [100 * res[k]["far"]["success"] for k, _ in rows], "Success (%), far targets", "{:.0f}")
    suptitle(fig, "Expert hint changed at test time, no retraining (surrogate, 150 episodes per cell)")
    fig.tight_layout()
    save(fig, out, "fig11_rag_ablation.png")


# ================================================================ DISCUSSION / LIMITATIONS
def fig12_world_model(out):
    r = load("surrogate")["sft_pose_wm_dr"]
    conds = [c for c in CONDS if c in r and r[c].get("se_acc") is not None]
    series = [("se_acc", "state estimation", BLUE), ("tp_acc_t2", "transition prediction, turns >= 2", ORANGE),
              ("consistency", "prediction consistent with own perception and action", AQUA)]
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    w = 0.26
    x = np.arange(len(conds))
    for i, (field, label, color) in enumerate(series):
        v = [100 * (r[c].get(field) or 0) for c in conds]
        ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=color, label=label)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * w, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, conds, rotation=20, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("turns correct (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    ax.set_title("World-model accuracy of the SFT pose + WM policy by shift condition (surrogate)")
    save(fig, out, "fig12_world_model_metrics.png")


def fig13_return_vs_turns(out):
    files = [("qwen3-0.6b-untrained__compact", "Untrained, compact"),
             ("qwen3-0.6b-compact-step30__compact", "GRPO compact"),
             ("qwen3-0.6b-untrained__rag", "Untrained + hint"),
             ("qwen3-0.6b-rag-step60__rag", "GRPO rag")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9), sharey=True)
    for ax, (name, label) in zip(axes, files):
        eps = [e for e in json.load(open(os.path.join(APP, "vagen_eval", name + ".json")))["episodes"] if e["success"]]
        t = np.array([e["num_turns"] for e in eps], float)
        ret = np.array([e["cumulative_reward"] for e in eps], float)
        ax.scatter(t + rng.uniform(-0.18, 0.18, len(t)), ret, s=16, color=BLUE, alpha=0.55, linewidths=0)
        r = np.corrcoef(t, ret)[0, 1] if len(set(t)) > 1 else float("nan")
        ax.set_title(label)
        ax.text(0.96, 0.06, f"r = {r:.2f}, n = {len(t)}", transform=ax.transAxes, fontsize=8, ha="right")
        ax.set_xlabel("turns")
        ax.set_xlim(0.5, 7.5)
    axes[0].set_ylabel("episode return")
    suptitle(fig, "Return against turns among successful AMBF episodes: longer episodes earn more")
    fig.tight_layout()
    save(fig, out, "fig13_return_vs_turns.png")


FIGURES = [fig01_overview, fig02_prompt_designs, fig03_surrogate_fidelity, fig04_training, fig05_baselines,
           fig06_heatmap, fig07_ambf, fig08_efficiency, fig09_qualitative, fig10_design_ablation,
           fig11_rag_ablation, fig12_world_model, fig13_return_vs_turns]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in FIGURES:
        f(args.out)


if __name__ == "__main__":
    main()
