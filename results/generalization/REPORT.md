# Generalisation and world-model study on SRC `approach` (2026-12-01)

One RTX 4080, one AMBF simulator, Qwen3-0.6B, text observations. Full per-condition
tables are in [`tables.md`](tables.md); every turn of every episode is in
`surrogate/*.episodes.jsonl` and `remote/*.episodes.jsonl` (`remote` = AMBF).

## What was found

1. **The offset observation is what makes the policy generalise.** With the compact
   offset observation, a policy trained only on the approach scene scores 97-100% on
   every shift, including targets far outside the scene (100%) and a prompt wording it
   never saw (100%). With the gripper and target poses as observation, the same training
   gives 43% on far targets.
2. **Domain randomisation closes that gap.** Randomising start poses, goals and action
   limits takes the pose-observation policy from 43% to 99% on far targets and removes
   closing the jaw away from the target (41-70% of episodes -> 0-5%).
3. **RAG is the more robust of the two existing GRPO checkpoints.** `rag` holds 95-100%
   on every shift (out-of-distribution mean 99%); `compact` falls to 79% at 3x needle
   noise and 78% with small action limits (mean 93%). The hint alone does most of it: the
   untrained model with the hint scores 97-100%. In AMBF (30 episodes per cell) `rag`
   scored 97% / 93% / 100% on `id` / `needle_x3` / `combined`, `compact` 100% / 93% / 90%;
   at that sample size the two are not separated.
4. **Both GRPO checkpoints are slow.** They need 4.5-4.8 turns where 2.7 suffice, and
   close the jaw away from the target in 100% of episodes. Among successful episodes the
   return correlates 0.9 with the number of turns, so the reward pays for extra turns.
   Whether the per-turn format reward is the cause was not tested (see "Not done").
5. **The world-model sections are accurate but did not raise success.** The arm that
   writes `<perception>` and `<prediction>` matches the arm without them on success
   (both 97-100%). State estimation is right on 96% of turns in distribution; transition
   prediction is right on 98% of turns from the second on.
6. **The world-model metrics exposed two simulator effects.** Prediction accuracy on the
   first turn is 0%: SurgicAI switches the goal at the first step (1.6 mm / 11.5 deg on
   average), which nothing in the observation announces. And AMBF's first observation
   after a successful episode is 3.5 mm off, settling by the second turn.
7. **The new supervised policies beat SurgicAI's baselines under shift** in AMBF:
   100% at 3x needle noise against 90% (BC) and 68% (TD3+HER+BC).

## Setup

**Shift suite** (`vagen_src/suite.py`). `id` is SurgicAI's own reset distribution. Each
shift changes one thing; `combined` changes four.

| condition | change | relation to randomised training |
|---|---|---|
| `needle_x2`, `needle_x3` | needle noise range x2, x3 | x2 covered, x3 outside |
| `start_jitter` | arm start +-20 mm / +-30 deg (SurgicAI always starts it at one pose) | covered |
| `limit_12_18`, `limit_6_9` | per-turn limits 12 mm/18 deg, 6 mm/9 deg (default 20/30) | inside the range, values not sampled |
| `limit_40_60` | limits 40 mm / 60 deg | outside |
| `tol_tight` | success within 1.5 mm / 8 deg (default 5 / 30) | outside |
| `obs_noise` | Gaussian noise 1 mm / 2 deg on the displayed target | never varied |
| `decimals_2` | numbers shown with two decimals | never varied |
| `paraphrase` | held-out wording of system prompt and observation labels | never varied |
| `combined` | needle x2 + start jitter + limits 12/18 + held-out wording | never varied |
| `far` | goals up to 110 mm / 170 deg away (surrogate only) | outside |

**Policies.**

| name | what it is |
|---|---|
| `oracle` | cancels the displayed offset, clipped to the limits; closes the jaw in the turn that reaches the target |
| `untrained`, `untrained_rag` | Qwen3-0.6B, compact prompt, without / with the expert hint |
| `grpo_ambf_compact`, `grpo_ambf_rag` | the two checkpoints of 2026-11-25 (GRPO in AMBF, fixed start scene) |
| `sft_<obs>_<reason>_<data>` | new: supervised on oracle labels in the surrogate, 3000 turns, one epoch, one seed. `obs`: offset or pose observation. `reason`: `none` = answer only, `wm` = `<perception>` and `<prediction>` before the answer. `data`: `narrow` = approach scene only, `dr` = domain randomised |
| SurgicAI `BC`, `TD3_HER_BC` | SurgicAI's shipped state-based policies |

**Metrics** (`vagen_src/metrics.py`): success with Wilson 95% interval; turns; SPL
(success weighted by oracle turns / turns taken); share of episodes with the jaw closed
away from the target; state-estimation and transition-prediction accuracy (all six
numbers within 0.5 mm / 1 deg); whether the prediction is consistent with the agent's
own perception and action; whether the action cancels the offset the agent stated.

**Surrogate** (`vagen_src/surrogate.py`). SurgicAI's step integrates the commanded
pose, so the mid-level transition is `offset' = goal - (pose + clip(action))` unless
the gripper moves the needle. The surrogate implements that plus the needle-to-goal
geometry and SurgicAI's random draws, so a seed is the same episode as in AMBF. It runs
about 600 episodes per second against under one in AMBF.

## Surrogate fidelity

Needle model fitted on seeds 30000-30049 per noise scale, tested on 30050-30099 with
random action sequences that exceed the limits. Offset error against AMBF, mm, mean
(95th percentile):

| needle noise | n | at reset | after 1 turn | after 2 turns | after 3 turns (open loop) |
|---|---|---|---|---|---|
| x1 | 50 | 0.29 (0.44) | 0.46 (0.82) | 0.55 (1.04) | 0.68 (1.15) |
| x2 | 50 | 0.36 (0.63) | 0.89 (1.68) | 1.06 (1.95) | 1.10 (2.00) |
| x3 | 50 | 0.86 (3.00) | 1.49 (2.55) | 1.71 (2.92) | 1.76 (3.01) |

Oracle, same 50 seeds in both: success agrees on 100% of episodes in 11 of 12
conditions and 98% at `needle_x3`; the turn count agrees on 86-100%.

Two things the surrogate does not reproduce:

- **Carry-over after a grasp.** In AMBF the offset shown at reset is 3.5 mm off (mean,
  mostly in z) when the previous episode ended in a grasp; it is 0.1 mm off after a
  restart and 0.5 mm off by the second turn. The needle is still settling when
  SurgicAI reads the goal.
- **One roll wrap-around** in 50 episodes at x3 (a 357 deg difference in one angle).

## Results: success rate (%), surrogate

150 episodes per cell for the trained arms and the RAG rows, 300 for `oracle`,
`untrained` and `grpo_ambf_compact`. Blank = not run.

| policy | id | needle_x3 | start_jitter | limit_6_9 | limit_40_60 | tol_tight | obs_noise | decimals_2 | paraphrase | combined | far |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 100 | 96 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| untrained | 62 | 33 | 38 | 7 | 100 | 48 | 51 | 39 | 100 | 90 | 6 |
| untrained_rag | 100 | 97 | 100 | 99 | 100 | 100 | 100 | 99 | 100 | 99 | 99 |
| grpo_ambf_compact | 100 | 79 | 96 | 78 | 100 | 97 | 100 | 100 | 100 | 97 | 83 |
| grpo_ambf_rag | 100 | 95 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 96 |
| sft_offset_none_narrow | 100 | 97 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| sft_offset_none_dr | 100 | 97 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| sft_pose_none_narrow | 100 | 95 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 43 |
| sft_pose_none_dr | 100 | 97 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 |
| sft_pose_wm_dr | 100 | 97 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

The 3-5% lost at `needle_x3` is shared by the oracle: see case study 3.

### Ablation: what each design choice buys

| comparison | arms | where it shows | effect |
|---|---|---|---|
| offset vs pose observation | `offset_none_narrow` vs `pose_none_narrow` | `far` success | 100% vs 43% |
| narrow vs randomised training (pose) | `pose_none_narrow` vs `pose_none_dr` | `far` success | 43% -> 99% |
| narrow vs randomised training (offset) | `offset_none_narrow` vs `offset_none_dr` | jaw closed away from target, `limit_6_9` | 41% -> 0% |
| | | SPL at `limit_40_60` | 75% -> 97% |
| world-model sections | `pose_none_dr` vs `pose_wm_dr` | success, any condition | no difference |
| | | jaw closed away from target, `limit_6_9` | 5% -> 0% |
| expert hint, no training | `untrained` vs `untrained_rag` | `id` success | 62% -> 100% |
| expert hint, GRPO | `grpo_ambf_compact` vs `grpo_ambf_rag` | out-of-distribution mean | 93% -> 99% |

Narrow training fixes the limits at 20 mm / 30 deg, and the narrow policies behave as
if they had memorised them: with limits of 40/60 they still move 20/30 per turn (SPL
75%), and with limits of 6/9 they close the jaw in turns whose motion was clipped.

### Efficiency and jaw behaviour, `id`

| policy | turns | SPL (%) | jaw closed away from target (% of episodes) |
|---|---|---|---|
| oracle | 2.75 | 99 | 0 |
| untrained | 1.96 | 61 | 95 |
| untrained_rag | 2.01 | 100 | 95 |
| grpo_ambf_compact | 4.49 | 68 | 100 |
| grpo_ambf_rag | 4.77 | 65 | 100 |
| sft_offset_none_dr | 2.73 | 99 | 0 |
| sft_pose_wm_dr | 2.73 | 100 | 0 |

## World-model metrics (`sft_pose_wm_dr`, surrogate)

| condition | state estimation acc. (%) | position error (mm) | prediction acc., turn 1 (%) | prediction acc., turns >= 2 (%) | prediction consistent with own perception and action (%) | action cancels stated offset (%) |
|---|---|---|---|---|---|---|
| id | 96 | 0.04 | 0 | 98 | 100 | 100 |
| needle_x3 | 94 | 0.07 | 0 | 95 | 100 | 100 |
| start_jitter | 98 | 0.03 | 0 | 100 | 100 | 100 |
| limit_6_9 | 98 | 0.04 | 0 | 99 | 99 | 97 |
| limit_40_60 | 95 | 0.04 | not split | 98 | 100 | 98 |
| decimals_2 | 92 | 0.03 | not split | 94 | 100 | 100 |
| paraphrase | 89 | 0.04 | not split | 0 (numbers right, see below) | 100 | 100 |
| combined | 77 | 0.08 | not split | 0 (numbers right, see below) | 99 | 99 |
| far | 94 | 0.08 | not split | 95 | 99 | 100 |
| obs_noise | 0 | 0.82 | not split | 1 | 100 | 100 |

Reading the table:

- **State-estimation errors are subtraction slips.** Example: target z -120.5, gripper z
  -80.4, stated offset -38.1 (true -40.1). Wrong numbers are off by exactly 1.0 or 2.0.
- **Turn-1 prediction is 0% everywhere** because of SurgicAI's goal switch (case study 2).
- **Under the held-out wording the numbers stay right but the sentence changes.** The
  observation says "gripper open", and the model writes "gripper open" where the scored
  sentence needs "jaw open", so the parser reads no jaw state and the prediction counts
  as wrong. Success is unaffected (100%).
- **`obs_noise` rows measure the sensor, not the model.** Descriptions are scored against
  the true state while the model sees the noisy one; the consistency column (100%) is the
  one to read there.

In AMBF (30 episodes per condition) the same arm gives state estimation 99% / 96% / 78%
and prediction on turns >= 2 of 100% / 99% / 0% on `id` / `needle_x3` / `combined`.

## Ablation of the trained RAG model

Surrogate, 150 episodes per cell, no retraining: the checkpoints of 2026-11-25 with one
thing changed at test time. Each cell is success % / turns / SPL %.

| model | hint at test time | id | needle_x3 | limit_6_9 | far |
|---|---|---|---|---|---|
| untrained | lookahead 15 | 100 / 2.01 / 100 | 97 / 2.54 / 96 | 99 / 5.45 / 99 | 99 / 5.00 / 96 |
| GRPO rag, step 60 | lookahead 15 (as trained) | 100 / 4.77 / 65 | 95 / 5.81 / 54 | 100 / 11.17 / 75 | 97 / 9.28 / 57 |
| GRPO rag, step 60 | none | 100 / 3.61 / 79 | 96 / 4.79 / 64 | 100 / 10.23 / 81 | 81 / 8.40 / 51 |
| GRPO rag, step 60 | lookahead 5 | 100 / 5.15 / 60 | 92 / 5.98 / 51 | 100 / 11.80 / 72 | 96 / 9.35 / 56 |
| GRPO rag, step 60 | lookahead 30 | 100 / 3.93 / 75 | 96 / 5.23 / 60 | 100 / 10.85 / 77 | 97 / 9.12 / 58 |
| GRPO compact, step 30 | none (as trained) | 100 / 4.51 / 68 | 85 / 5.31 / 51 | 78 / 11.87 / 56 | 87 / 9.37 / 49 |
| GRPO compact, step 30 | lookahead 15 | 100 / 2.84 / 97 | 97 / 3.84 / 79 | 100 / 9.47 / 84 | 99 / 7.99 / 68 |

- **RAG training did not improve on the untrained model with the hint.** Success is the
  same within a few points, and the trained model needs 4.8 turns where the untrained one
  needs 2.0 (SPL 65% against 100%).
- **The trained RAG model works without its hint in distribution** (100%, and in fewer
  turns: 3.6), so it learned the task and not only to copy the hint. It needs the hint on
  far targets (81% without, 97% with).
- **A longer lookahead helps the trained model**: 3.9 turns at lookahead 30 against 5.2 at
  lookahead 5, with equal or better success.
- **The hint helps the `compact` checkpoint more than the checkpoint trained with it.**
  Given a hint it never saw in training, `compact` reaches 97-100% on every shift in 2.8
  turns in distribution, the best trained-model row in the table.
- Training-step ablation (steps 20 and 40): not possible, those checkpoints were saved
  without the loadable model export; only step 60 has one.

## Case-study images and videos

`media/` holds AMBF camera recordings of seed 20010, replayed from the stored replies:
one `.mp4` per case, `<case>_turns.png` with the frame at the end of every turn, and
`overview.png` with the final frames side by side. Script: `scripts/record_case_videos.py`.

| case | result |
|---|---|
| `untrained_compact` | fails: repeats its first action for 8 turns and ends 162 mm from the needle (replies from the surrogate episode, replayed in AMBF) |
| `grpo_compact` | grasps in 5 turns, 95 low-level steps |
| `grpo_rag` | grasps in 6 turns, 98 steps |
| `sft_pose_wm_dr` | grasps in 2 turns, 63 steps |
| `grpo_rag_needle_x3` | grasps in 4 turns, 98 steps |
| `sft_pose_wm_dr_needle_x3` | grasps in 3 turns, 65 steps |

## AMBF confirmation

Language-model policies: 30 episodes per cell. Oracle and SurgicAI baselines: 50.

| policy | id | needle_x2 | needle_x3 | start_jitter | combined | turns (id) |
|---|---|---|---|---|---|---|
| oracle | 100 | 100 | 94 | 100 | 100 | 2.74 |
| SurgicAI BC | 100 | 100 | 90 | 94 | n/a | n/a |
| SurgicAI TD3_HER_BC | 100 | 92 | 68 | 56 | n/a | n/a |
| grpo_ambf_compact | 100 | | 93 | | 90 | 4.70 |
| grpo_ambf_rag | 97 | | 93 | | 100 | 5.24 |
| sft_offset_none_dr | 100 | | 100 | | 100 | 2.70 |
| sft_pose_wm_dr | 100 | | 100 | | 100 | 2.70 |

`combined` changes the prompt, which SurgicAI's state-based policies do not have. With
30 episodes a 100% cell has a 95% interval of 89-100%, so the differences between the
language-model rows in AMBF are not resolved; the surrogate table is the one with
enough episodes.

Other subtasks, oracle only, 30 episodes in AMBF: `regrasp` 30/30 (3.0 turns),
`pullout` 30/30 (2.0 turns). `place` fails at reset inside SurgicAI ("Requested Joint
Idx of 0 outside valid range"). `insert` was not tried.

## Case studies

1. **Why the untrained model fails without the hint.** Its first turn is right: it
   copies the offset. On the second turn it repeats its first answer instead of reading
   the new offset: in 139 of 285 two-turn episodes (`id`), and in 216 of 283 with two
   decimals. The "Last action:" line is the lure. With the held-out wording, where that
   line reads "Action just executed:", it repeats in 20 of 300 and success goes from
   62% to 100%. The prompt wording alone moves the untrained model by 38 points
   (cf. Sclar et al., ICLR 2024).
2. **SurgicAI changes the goal at the first step.** `reset` reports the grasp point at
   30 deg on the needle arc; every `step` reports the one at a random 5-20 deg. The
   offset after turn 1 therefore differs from any prediction by 1.6 mm / 11.5 deg on
   average. It costs the oracle a fraction of a turn and it is why turn-1 prediction
   accuracy is 0%.
3. **Roll/pitch/yaw wrap-around at 3x needle noise.** In 13 of 300 episodes the goal's
   yaw jumps by about 325 deg between reset and first step. SurgicAI's success test
   compares raw angles, so the same physical orientation counts as 325 deg away and
   needs eleven 30 deg turns. The oracle fails these (96%); so does every policy.
4. **How the GRPO checkpoints spend their turns** (stored AMBF episodes of 2026-11-25):

   | model | turns | primitives per turn | move and rotate in the same turn | episodes that reopen the jaw | corr(return, turns) among successes |
   |---|---|---|---|---|---|
   | untrained, compact | 4.00 | 3.00 | 100% | 7% | 0.70 |
   | GRPO compact | 4.48 | 1.60 | 0% | 93% | 0.91 |
   | untrained, rag | 2.06 | 2.99 | 100% | 2% | 0.32 |
   | GRPO rag | 4.76 | 2.16 | 50% | 77% | 0.89 |

   Training taught the policy to rotate in one turn and move in the next, and to close
   and reopen the jaw. Longer successful episodes earn more return.

## Not done

- **GRPO reward ablation** (format reward 0.1 vs 0 on the surrogate, to test whether it
  causes the long episodes). `scripts/train_grpo_surrogate.py` is written but has not
  completed a training step; it was cut for time.
- **A model with RAG and the world-model sections together.** None was trained.
- **World-model sections on the offset observation**, and **paraphrase augmentation**:
  both arms are defined in `scripts/run_ablation.sh` and were cut for time.
- **Seeds.** Every trained arm is one run. Differences of a few points between arms are
  within what a second seed could change.
- **Other subtasks with trained models**, and `place` / `insert` at all.
- The supervised arms learn from an oracle, which exists for `approach` because the
  observation contains the answer. They show what the prompt designs can reach, not
  that RL is unnecessary on tasks without such an oracle.
- Our runs use GRPO; the VAGEN paper itself trains with PPO and Bi-Level GAE and
  reports GRPO as a baseline.

## Ideas from the literature, and where they landed

| idea | source | status here |
|---|---|---|
| Train in a model of the simulator, check its k-step error | Sutton 1991 (Dyna); Janner et al. 2019 (MBPO); Lambert et al. 2022 | built: surrogate + fidelity table |
| Domain randomisation, with the limits stated in the prompt | Tobin et al. 2017; OpenAI 2019 (ADR) | built: `--dr wide`; fixed ranges, not automatic |
| Interpolation / extrapolation splits per shift axis | Packer et al. 2018; Cobbe et al. 2019 (Procgen) | built: the suite |
| State estimation and transition prediction as reasoning | Wang et al. 2025 (VAGEN) | built for the compact prompt; no success gain on this task |
| Per-field next-state accuracy for a language world model | Wang et al. 2024 (ACL) | built: the world-model metrics |
| Expert-labelled states visited by a perturbed policy | Ross et al. 2011 (DAgger) | built: noisy-oracle data collection |
| Prompt-format sensitivity and held-out wordings | Sclar et al. 2024; Aissi et al. 2025 | measured (case study 1); augmentation arm not run |
| Shaping that cannot out-earn success | Ng et al. 1999; Yu et al. 2025 (DAPO) | motivated by case study 4; ablation not run |
| Distance-aware retrieval, hint dropout | Sridhar et al. 2025 (REGENT); Pari et al. 2021 (VINN) | not built |
| Number formats for small language models | Singh & Strouse 2024; Yang et al. 2025 (NUPA) | not built; the subtraction slips above are the motivation |

## Reproduce

```bash
# AMBF reference data, surrogate fit, fidelity
$SIM_PYTHON scripts/record_ambf.py --episodes 100 --out results/generalization/ambf_reference.json
python scripts/fit_surrogate.py results/generalization/ambf_reference.json
python scripts/surrogate_fidelity.py results/generalization/ambf_reference.json --seeds_from 30050
# train and evaluate the arms on the surrogate (venv_vagen, GPU)
SFT_ARGS="--n_examples 3000" N=150 bash scripts/run_ablation.sh pose_wm_dr
# any policy on the suite; --backend remote for AMBF (scripts/serve_sim.sh running)
python scripts/eval_suite.py --model checkpoints/qwen3-0.6b-rag-step60 --name grpo_ambf_rag --rag_hint
python scripts/eval_suite.py --model oracle --name oracle --backend remote --n 50
# SurgicAI baselines under the reset shifts (env server stopped)
bash scripts/baseline_shifts.sh
python scripts/make_report.py > results/generalization/tables.md
```
