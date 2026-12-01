#!/usr/bin/env python3
"""
Evaluate one policy on the generalisation suite (vagen_src/suite.py).

    # surrogate, 300 episodes per condition
    python scripts/eval_suite.py --model exps/sft/pose_wm_dr --obs_mode pose --reason wm --name pose_wm_dr
    # AMBF (scripts/serve_sim.sh running), 50 episodes per condition
    python scripts/eval_suite.py --model ... --backend remote --n 50 --conditions id needle_x3 combined
    # the oracle, no model
    python scripts/eval_suite.py --model oracle --name oracle

Writes <out>/<backend>/<name>.json (summaries) and <name>.episodes.jsonl (every turn).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_vagen_path  # noqa: E402

setup_vagen_path()
from vagen_src.metrics import summarize  # noqa: E402
from vagen_src.runner import HFPolicy, OraclePolicy, run_local, run_remote  # noqa: E402
from vagen_src.suite import BASE, CONDITIONS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model path / hub id, or: oracle | oracle_close")
    p.add_argument("--name", default="")
    p.add_argument("--obs_mode", default="offset")
    p.add_argument("--reason", default="none")
    p.add_argument("--rag_hint", action="store_true")
    p.add_argument("--backend", default="surrogate", choices=["surrogate", "remote"])
    p.add_argument("--base_url", default="http://localhost:8000")
    p.add_argument("--task", default="approach")
    p.add_argument("--conditions", nargs="+", default=[])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--first_seed", type=int, default=20000)
    p.add_argument("--set", nargs="*", default=[], help="extra env config, key=value (JSON values)")
    p.add_argument("--batch", type=int, default=96, help="generation batch (lower it for long world-model replies)")
    p.add_argument("--out", default="results/generalization")
    args = p.parse_args()

    name = args.name or os.path.basename(args.model.rstrip("/"))
    if args.model == "oracle":
        policy = OraclePolicy(args.reason)
    elif args.model == "oracle_close":
        policy = OraclePolicy(args.reason, always_close=True)
    else:
        policy = HFPolicy(args.model, max_new_tokens={"none": 64, "se": 110, "tp": 110, "wm": 160}[args.reason],
                          batch_size=args.batch)
    extra = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    names = args.conditions or [c for c in CONDITIONS if (args.backend == "surrogate" or "kind" not in CONDITIONS[c])]
    out_dir = os.path.join(args.out, args.backend if args.task == "approach" else f"{args.backend}_{args.task}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".json")
    result = json.load(open(path)) if os.path.exists(path) else {}
    result.update({"name": name, "model": args.model, "obs_mode": args.obs_mode, "reason": args.reason})
    result.setdefault("conditions", {})
    seeds = list(range(args.first_seed, args.first_seed + args.n))
    with open(os.path.join(out_dir, name + ".episodes.jsonl"), "a") as dump:
        for cname in names:
            cond = CONDITIONS[cname]
            cfg = {**BASE, "task": args.task, "obs_mode": args.obs_mode, "reason": args.reason, **cond["cfg"], **extra}
            if args.rag_hint:
                cfg["rag_hint"] = True
            t0 = time.time()
            if args.backend == "surrogate":
                episodes = run_local(policy, cfg, seeds, max_turns=cond["turns"], kind=cond.get("kind", "approach"))
            else:
                episodes = run_remote(policy, cfg, seeds, max_turns=cond["turns"], base_url=args.base_url)
            s = summarize(episodes, cfg)
            s["seconds"] = time.time() - t0
            result["conditions"][cname] = s
            for e in episodes:
                e.pop("system", None)
                dump.write(json.dumps({"condition": cname, **e}) + "\n")
            wm = "" if s["se_acc"] is None and s["tp_acc"] is None else f" | SE {s['se_acc']} TP {s['tp_acc']} TP(t>=2) {s['tp_acc_t2']}"
            print(f"{name:28s} {cname:13s} success {s['successes']:3d}/{s['episodes']} "
                  f"[{s['ci_lo']:.2f},{s['ci_hi']:.2f}] turns {s['turns']:.2f} spl {s['spl']:.2f} "
                  f"premature {s['premature_close']:.2f} format {s['format']:.2f}{wm} ({s['seconds']:.0f}s)", flush=True)
            json.dump(result, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
