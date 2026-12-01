#!/usr/bin/env python3
"""
Supervised training of the compact policy on the surrogate (no AMBF needed).

Data: episodes on `vagen_src/surrogate.py`, rendered by the real `SRCEnv`, each turn
labelled with `vagen_src.oracle.reply`. The behaviour policy is the oracle with noise
(scaled, random, premature-close and invalid actions) so that off-path states are in
the data -- states are visited by a perturbed policy and labelled by the expert, as in
DAgger (Ross et al., 2011).

  --dr narrow   the approach scene only: SurgicAI's needle noise, fixed arm start,
                limits 20 mm / 30 deg, default tolerances
  --dr wide     domain randomisation: half approach scene (needle noise x0-2, arm start
                jitter), half synthetic reach problems (start and goal from wide boxes);
                per-episode limits, tolerances
  --variants    prompt wordings to train on (default: the one wording)

    python scripts/train_sft.py --obs_mode pose --reason wm --dr wide --out exps/sft/pose_wm_dr
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vagen_src.paths import setup_vagen_path  # noqa: E402

setup_vagen_path()
from vagen_src import oracle  # noqa: E402
from vagen_src.runner import run_local  # noqa: E402
from vagen_src.suite import BASE  # noqa: E402

MOVE_LIMITS = [5.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0]
ROT_LIMITS = [10.0, 15.0, 20.0, 30.0, 45.0]


class NoisyOracle:
    """Behaviour policy for data collection: the oracle, perturbed."""

    def __init__(self, rng: random.Random, p_noise: float = 0.35):
        self.rng, self.p = rng, p_noise

    def act(self, systems, observations, cfgs):
        out = []
        for obs, cfg in zip(observations, cfgs):
            mm, deg = cfg.get("max_move_mm", 20.0), cfg.get("max_rotate_deg", 30.0)
            seen = oracle.read_observation(obs)
            r = self.rng.random()
            if seen is None or r > self.p:
                out.append(oracle.reply(obs, mm, deg))
                continue
            off = seen["offset"]
            kind = self.rng.choice(["scale", "scale", "random", "close", "invalid", "partial"])
            if kind == "scale":       # under- or overshoot
                k = self.rng.uniform(0.3, 1.3)
                out.append(f"<answer>move({k*off[0]:.1f}, {k*off[1]:.1f}, {k*off[2]:.1f})|"
                           f"rotate({k*off[3]:.1f}, {k*off[4]:.1f}, {k*off[5]:.1f})</answer>")
            elif kind == "random":
                v = [self.rng.uniform(-mm, mm) for _ in range(3)] + [self.rng.uniform(-deg, deg) for _ in range(3)]
                out.append(f"<answer>move({v[0]:.1f}, {v[1]:.1f}, {v[2]:.1f})|rotate({v[3]:.1f}, {v[4]:.1f}, {v[5]:.1f})</answer>")
            elif kind == "close":     # jaw closed away from the target
                out.append(f"<answer>move({0.5*off[0]:.1f}, {0.5*off[1]:.1f}, {0.5*off[2]:.1f})|gripper(close)</answer>")
            elif kind == "partial":   # only one of the two motions
                out.append(f"<answer>move({off[0]:.1f}, {off[1]:.1f}, {off[2]:.1f})</answer>")
            else:
                out.append("move there")
        return out


def sample_cfg(args, rng: random.Random):
    cfg = {**BASE, "obs_mode": args.obs_mode, "reason": "none", "prompt_variant": rng.choice(args.variants)}
    kind = "approach"
    if args.dr == "wide":
        kind = rng.choice(["approach", "synthetic"])
        cfg.update(max_move_mm=rng.choice(MOVE_LIMITS), max_rotate_deg=rng.choice(ROT_LIMITS),
                   trans_tol_mm=rng.choice([3.0, 5.0, 8.0]), angle_tol_deg=rng.choice([15.0, 30.0, 45.0]))
        if kind == "approach":
            cfg.update(needle_noise_scale=rng.uniform(0.0, 2.0),
                       start_jitter_mm=rng.choice([0.0, 10.0, 20.0]), start_jitter_deg=rng.choice([0.0, 15.0, 30.0]))
    return cfg, kind


def build_examples(args):
    rng = random.Random(args.seed)
    behaviour = NoisyOracle(rng)
    examples, seed = [], 0          # training seeds 0.. (evaluation uses 20000+)
    while len(examples) < args.n_examples:
        cfg, kind = sample_cfg(args, rng)
        seeds = range(seed, seed + 8)
        seed += 8
        for ep in run_local(behaviour, cfg, seeds, max_turns=8, kind=kind):
            # Collected with the answer-only prompt; trained with the prompt of args.reason.
            system = _system(cfg, args.reason)
            for t in ep["turns"]:
                label = oracle.reply(t["obs"], cfg.get("max_move_mm", 20.0), cfg.get("max_rotate_deg", 30.0), args.reason)
                examples.append({"system": system, "obs": t["obs"], "reply": label})
    rng.shuffle(examples)
    return examples[: args.n_examples]


_SYSTEM_CACHE = {}


def _system(cfg, reason):
    """System prompt of `cfg` with another reasoning mode (cached per config)."""
    from vagen_src.src_env import SRCEnv
    from vagen_src.surrogate import make_surrogate_sim

    key = (json.dumps(cfg, sort_keys=True), reason)
    if key not in _SYSTEM_CACHE:
        env = SRCEnv({**cfg, "reason": reason}, sim=make_surrogate_sim("approach"))
        _SYSTEM_CACHE[key] = env.sync_system_prompt()["obs_str"]
        env.sim.executor.shutdown(wait=False)
    return _SYSTEM_CACHE[key]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--obs_mode", default="offset", choices=["offset", "pose"])
    p.add_argument("--reason", default="none", choices=["none", "se", "tp", "wm"])
    p.add_argument("--dr", default="narrow", choices=["narrow", "wide"])
    p.add_argument("--variants", nargs="+", default=["default"])
    p.add_argument("--n_examples", type=int, default=6000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    t0 = time.time()
    examples = build_examples(args)
    print(f"{len(examples)} examples in {time.time() - t0:.0f}s; sample:\n{examples[0]['obs']}\n{examples[0]['reply']}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda()
    # fp32 weights + gradients + AdamW state are ~9.6 GB of the 16 GB card; checkpointing
    # keeps the activations of 800-token prompts within the rest.
    model.gradient_checkpointing_enable()
    model.train()

    def encode(ex):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["obs"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        a = tok(prompt, add_special_tokens=False)["input_ids"]
        b = tok(ex["reply"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        return a + b, [-100] * len(a) + b

    data = [encode(ex) for ex in examples]
    steps = int(len(data) * args.epochs / args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    log = []
    for step in range(steps):
        batch = [data[(step * args.batch + i) % len(data)] for i in range(args.batch)]
        width = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in batch]).cuda()
        labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Project only the reply positions to the vocabulary: the full logits tensor
            # (batch x ~600 tokens x 151k) does not fit a 16 GB card.
            hidden = model.model(input_ids=ids, attention_mask=(ids != tok.pad_token_id).long()).last_hidden_state
            keep = labels[:, 1:] != -100
            logits = model.lm_head(hidden[:, :-1][keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][keep])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            log.append({"step": step, "loss": float(loss)})
            print(f"step {step}/{steps} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    json.dump({"args": vars(args), "loss": log, "seconds": time.time() - t0, "examples": len(examples)},
              open(os.path.join(args.out, "sft_meta.json"), "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
