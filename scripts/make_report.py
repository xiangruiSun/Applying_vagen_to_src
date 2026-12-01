#!/usr/bin/env python3
"""
Markdown tables from the generalisation results (scripts/eval_suite.py output).

    python scripts/make_report.py [--dir results/generalization] > results/generalization/tables.md
"""
import argparse
import glob
import json
import os

import numpy as np

ORDER = ["oracle", "untrained", "untrained_rag", "grpo_ambf_compact", "grpo_ambf_rag", "sft_offset_none_narrow", "sft_offset_none_dr",
         "sft_pose_none_narrow", "sft_pose_none_dr", "sft_pose_wm_dr", "sft_pose_wm_dr_pa"]
CONDS = ["id", "needle_x2", "needle_x3", "start_jitter", "limit_12_18", "limit_6_9", "limit_40_60", "tol_tight",
         "obs_noise", "decimals_2", "paraphrase", "combined", "far"]


def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(p))
        out[r["name"]] = r["conditions"]
    return dict(sorted(out.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def pct(x):
    return "-" if x is None or x != x else f"{100 * x:.0f}"


def table(title, res, field, fmt, conds, summary=False):
    conds = [c for c in conds if any(c in r for r in res.values())]
    print(f"\n### {title}\n")
    head = ["policy"] + conds + (["OOD mean", "worst", "gap (ID - OOD)"] if summary else [])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, r in res.items():
        row = [name] + [fmt(r[c][field]) if c in r else "" for c in conds]
        if summary:
            ood = [r[c][field] for c in conds if c != "id" and c in r]
            if ood and "id" in r:
                row += [fmt(float(np.mean(ood))), fmt(min(ood)), f"{100 * (r['id'][field] - np.mean(ood)):.0f}"]
            else:
                row += ["", "", ""]
        print("| " + " | ".join(row) + " |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/generalization")
    args = p.parse_args()
    for backend, label in (("surrogate", "Surrogate"), ("remote", "AMBF")):
        res = load(os.path.join(args.dir, backend))
        if not res:
            continue
        n = max(c["episodes"] for r in res.values() for c in r.values())
        print(f"\n## {label} (up to {n} episodes per cell)")
        table(f"{label}: success rate (%)", res, "success", pct, CONDS, summary=True)
        table(f"{label}: model turns per successful episode", res, "turns", lambda v: "-" if v != v else f"{v:.2f}", CONDS)
        table(f"{label}: SPL (success weighted by turn efficiency, %)", res, "spl", pct, CONDS)
        table(f"{label}: episodes with the jaw closed away from the target (%)", res, "premature_close", pct, CONDS)
        wm = {k: v for k, v in res.items() if any(c.get("se_acc") is not None or c.get("tp_acc") is not None for c in v.values())}
        if wm:
            f2 = lambda v: "-" if v is None else f"{v:.2f}"
            table(f"{label}: state estimation accuracy (%), all six numbers within 0.5 mm / 1 deg", wm, "se_acc", pct, CONDS)
            table(f"{label}: state estimation error, position (mm)", wm, "se_mae_mm", f2, CONDS)
            table(f"{label}: transition prediction accuracy (%), turns >= 2", wm, "tp_acc_t2", pct, CONDS)
            table(f"{label}: transition prediction accuracy (%), all turns", wm, "tp_acc", pct, CONDS)
            table(f"{label}: prediction consistent with own perception and action (%)", wm, "consistency", pct, CONDS)
            table(f"{label}: action cancels the stated offset (%)", wm, "faithful", pct, CONDS)


if __name__ == "__main__":
    main()
