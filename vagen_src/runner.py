"""
Run a policy on SRC episodes and keep everything the metrics need.

Two backends behind one function:

* "surrogate" / "synthetic": `SRCEnv` on the kinematic surrogate, in process, all
  episodes of a batch stepped together so the language model generates in batches;
* "remote": the AMBF env server (scripts/serve_sim.sh) through VAGEN's RemoteEnv
  client, one episode at a time.

A policy is anything with ``act(system_prompts, observations) -> replies``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Sequence

from . import oracle

KEEP = ("success", "low_level_steps", "traj_length_mm", "trans_error_mm", "angle_error_deg", "jaw_closed")


class OraclePolicy:
    """vagen_src.oracle: cancel the displayed offset."""

    def __init__(self, reason: str = "none", always_close: bool = False):
        self.reason, self.always_close = reason, always_close

    def act(self, systems, observations, cfgs):
        out = []
        for obs, cfg in zip(observations, cfgs):
            r = oracle.reply(obs, cfg.get("max_move_mm", 20.0), cfg.get("max_rotate_deg", 30.0), self.reason)
            if self.always_close and "gripper(close)" not in r:
                r = r.replace("</answer>", "|gripper(close)</answer>")
            out.append(r)
        return out


class HFPolicy:
    """A causal LM answering each turn as its own conversation (VAGEN's no_concat harness)."""

    def __init__(self, model_path: str, max_new_tokens: int = 160, batch_size: int = 96, device: str = "cuda",
                 model=None, tokenizer=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = model or AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)
        self.model.eval()
        self.max_new_tokens, self.batch_size, self.device = max_new_tokens, batch_size, device

    def prompt(self, system: str, obs: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": obs}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    def act(self, systems, observations, cfgs=None, sample: bool = False, temperature: float = 1.0):
        torch = self.torch
        prompts = [self.prompt(s, o) for s, o in zip(systems, observations)]
        out: List[str] = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self.tok(prompts[i:i + self.batch_size], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=sample,
                    temperature=temperature if sample else None, top_p=None, top_k=None,
                    pad_token_id=self.tok.pad_token_id,
                )
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


def _turn_record(obs: str, response: str, reward: float, info: Dict[str, Any]) -> Dict[str, Any]:
    tm = info.get("metrics", {}).get("turn_metrics", {})
    return {"obs": obs, "response": response, "reward": reward, "wm": info.get("wm"),
            "format_correct": bool(info.get("format_correct")), "action_is_valid": bool(tm.get("action_is_valid")),
            "state_reward": {k: v for k, v in info.items() if k.startswith("state_reward/")},
            **{k: info.get(k) for k in KEEP}}


def _episode(seed: int, reset_info: Dict[str, Any], turns: List[Dict[str, Any]], first_obs: str,
             system: str = "") -> Dict[str, Any]:
    last = turns[-1] if turns else reset_info
    return {"seed": seed, "system": system, "start_offset": reset_info.get("offset"), "first_obs": first_obs,
            "start_trans_error_mm": reset_info.get("trans_error_mm"),
            "start_angle_error_deg": reset_info.get("angle_error_deg"),
            "num_turns": len(turns), "reward": sum(t["reward"] for t in turns),
            **{k: last.get(k) for k in KEEP}, "turns": turns}


def run_local(policy, env_cfg: Dict[str, Any], seeds: Sequence[int], max_turns: int = 6,
              kind: str = "approach", act_kwargs: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """All `seeds` in parallel on the surrogate (`kind`: approach | synthetic)."""
    from .src_env import SRCEnv
    from .surrogate import make_surrogate_sim

    envs = [SRCEnv(dict(env_cfg), sim=make_surrogate_sim(kind)) for _ in seeds]
    system = envs[0].sync_system_prompt()["obs_str"]
    obs, resets, turns = [], [], [[] for _ in seeds]
    for env, seed in zip(envs, seeds):
        o, info = env._sync_reset(int(seed))
        obs.append(o["obs_str"])
        resets.append(info)
    first = list(obs)
    alive = list(range(len(envs)))
    for _ in range(max_turns):
        if not alive:
            break
        replies = policy.act([system] * len(alive), [obs[i] for i in alive], [env_cfg] * len(alive),
                             **(act_kwargs or {}))
        still = []
        for i, response in zip(alive, replies):
            o, reward, done, info = envs[i]._sync_step(response)
            turns[i].append(_turn_record(obs[i], response, reward, info))
            obs[i] = o["obs_str"]
            if not done:
                still.append(i)
        alive = still
    for env in envs:
        env.sim.executor.shutdown(wait=False)
    return [_episode(int(s), r, t, f, system) for s, r, t, f in zip(seeds, resets, turns, first)]


async def _run_remote(policy, env_cfg, seeds, max_turns, base_url, progress):
    from vagen.envs.remote import GymImageEnvClient

    cfg = {"base_urls": base_url, "timeout": 600, "retries": 3, **env_cfg}
    episodes = []
    for n, seed in enumerate(seeds):
        env = GymImageEnvClient(cfg)
        o, reset_info = await env.reset(int(seed))
        system = (await env.system_prompt())["obs_str"]
        obs, first, turns, done = o["obs_str"], o["obs_str"], [], False
        while not done and len(turns) < max_turns:
            response = policy.act([system], [obs], [env_cfg])[0]
            o, reward, done, info = await env.step(response)
            turns.append(_turn_record(obs, response, reward, info))
            obs = o["obs_str"]
        await env.close()
        episodes.append(_episode(int(seed), reset_info, turns, first, system))
        if progress and (n + 1) % 25 == 0:
            ok = sum(bool(e["success"]) for e in episodes)
            print(f"    {n + 1}/{len(seeds)} episodes, {ok} successes", flush=True)
    return episodes


def run_remote(policy, env_cfg: Dict[str, Any], seeds: Sequence[int], max_turns: int = 6,
               base_url: str = "http://localhost:8000", progress: bool = True) -> List[Dict[str, Any]]:
    return asyncio.run(_run_remote(policy, env_cfg, seeds, max_turns, base_url, progress))
