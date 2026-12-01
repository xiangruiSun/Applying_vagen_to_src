#!/usr/bin/env python3
"""
Trajectory-level GRPO on the surrogate: a small, self-contained stand-in for
scripts/train_grpo.sh (verl + SGLang + AMBF) for questions that need many runs.

Per step: `--groups` start states x `--rollouts` sampled episodes each; the return of an
episode is the sum of its turn rewards (same reward code as AMBF training: SRCEnv);
advantage = (return - group mean) / (group std + eps); loss = -advantage * log-prob of
every reply token of the episode (one on-policy gradient step, no PPO epochs, no KL).
That is the advantage of VAGEN's `trajectory_grpo` with a plain policy-gradient update,
so absolute learning speed is not comparable to the verl runs; the reward ablation is.

Rewards on top of SRCEnv's: `--turn_cost c` subtracts c per turn.

    python scripts/train_grpo_surrogate.py --format_reward 0.1 --out exps/grpo_sur/fmt0.1_s0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_vagen_path  # noqa: E402

setup_vagen_path()
from vagen_src.metrics import summarize  # noqa: E402
from vagen_src.runner import HFPolicy, run_local  # noqa: E402
from vagen_src.suite import BASE  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--max_turns", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--format_reward", type=float, default=0.1)
    p.add_argument("--turn_cost", type=float, default=0.0)
    p.add_argument("--needle_noise_scale", type=float, default=0.0, help="0 = the fixed 'expert start' scene")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--eval_n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()

    import torch

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    policy = HFPolicy(args.model, max_new_tokens=64, batch_size=64)
    policy.model = policy.model.float()
    tok, model = policy.tok, policy.model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    train_cfg = {**BASE, "format_reward": args.format_reward, "needle_noise_scale": args.needle_noise_scale}
    eval_cfg = dict(BASE)
    os.makedirs(args.out, exist_ok=True)
    log, t0 = [], time.time()

    def evaluate(step):
        model.eval()
        s = summarize(run_local(policy, eval_cfg, range(20000, 20000 + args.eval_n), max_turns=8), eval_cfg)
        row = {"step": step, "eval_success": s["success"], "eval_turns": s["turns"], "eval_spl": s["spl"],
               "eval_premature_close": s["premature_close"]}
        print(json.dumps(row), flush=True)
        return row

    row = evaluate(0)
    for step in range(1, args.steps + 1):
        model.eval()
        seeds = [args.seed * 100000 + step * 100 + g for g in range(args.groups) for _ in range(args.rollouts)]
        episodes = run_local(policy, train_cfg, seeds, max_turns=args.max_turns,
                             act_kwargs={"sample": True, "temperature": 1.0})
        returns = np.array([e["reward"] - args.turn_cost * e["num_turns"] for e in episodes]).reshape(args.groups, args.rollouts)
        adv = ((returns - returns.mean(1, keepdims=True)) / (returns.std(1, keepdims=True) + 1e-6)).reshape(-1)
        # one (prompt, reply, advantage) item per turn
        items = []
        for e, a in zip(episodes, adv):
            if abs(a) < 1e-8:
                continue
            for t in e["turns"]:
                items.append((policy.prompt(e["system"], t["obs"]), t["response"], float(a)))
        model.train()
        opt.zero_grad(set_to_none=True)
        tok.padding_side = "right"
        total = 0.0
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            enc = [(tok(pr, add_special_tokens=False)["input_ids"],
                    tok(rp + "<|im_end|>", add_special_tokens=False)["input_ids"]) for pr, rp, _ in chunk]
            width = max(len(a) + len(b) for a, b in enc)
            ids = torch.tensor([a + b + [tok.pad_token_id] * (width - len(a) - len(b)) for a, b in enc]).cuda()
            mask = torch.zeros_like(ids, dtype=torch.float32)
            for r, (a, b) in enumerate(enc):
                mask[r, len(a):len(a) + len(b)] = 1.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=(ids != tok.pad_token_id).long()).logits
            logp = torch.log_softmax(logits[:, :-1].float(), dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            turn_logp = (logp * mask[:, 1:]).sum(1)
            weights = torch.tensor([a for _, _, a in chunk], device=ids.device)
            loss = -(weights * turn_logp).sum() / max(len(episodes), 1)
            loss.backward()
            total += float(loss)
        tok.padding_side = "left"
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        row = {"step": step, "train_return": float(returns.mean()), "train_turns": float(np.mean([e["num_turns"] for e in episodes])),
               "train_success": float(np.mean([bool(e["success"]) for e in episodes])), "loss": total, "grad_norm": grad,
               "seconds": time.time() - t0}
        if step % args.eval_every == 0:
            row.update(evaluate(step))
        else:
            print(json.dumps(row), flush=True)
        log.append(row)
        json.dump({"args": vars(args), "log": log}, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    if args.save:
        model.save_pretrained(args.out); tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
