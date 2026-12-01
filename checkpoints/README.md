# Trained checkpoints (Git LFS)

Hugging Face format, bf16, full fine-tunes of `Qwen/Qwen3-0.6B` on the SRC `approach` subtask
(GRPO, LR 5e-6, 2026-11-25). Results: `results/approach_20261125/`.

| Directory | Run | Step | Success on 100 random-needle seeds |
|---|---|---|---|
| `qwen3-0.6b-compact-step30` | `VARIANT=compact` (best validation reward) | 30 | 100/100 |
| `qwen3-0.6b-rag-step60` | `VARIANT=rag` | 60 | 100/100 |

Supervised checkpoints of the generalisation study (2026-12-01): `Qwen/Qwen3-0.6B` trained on
oracle labels in the kinematic surrogate (`scripts/train_sft.py`, 3000 turns, one epoch, LR 1e-5,
one seed), saved in bf16. `sft_meta.json` in each directory has the arguments and the loss curve.
Results: `results/generalization/REPORT.md`.

| Directory | Observation | Reply | Training data | `eval_suite.py` flags |
|---|---|---|---|---|
| `qwen3-0.6b-sft-offset-none-narrow` | offset | answer only | approach scene | (none) |
| `qwen3-0.6b-sft-offset-none-dr` | offset | answer only | domain randomised | (none) |
| `qwen3-0.6b-sft-pose-none-narrow` | poses | answer only | approach scene | `--obs_mode pose` |
| `qwen3-0.6b-sft-pose-none-dr` | poses | answer only | domain randomised | `--obs_mode pose` |
| `qwen3-0.6b-sft-pose-wm-dr` | poses | perception + prediction + answer | domain randomised | `--obs_mode pose --reason wm` |

```bash
python scripts/eval_suite.py --model checkpoints/qwen3-0.6b-sft-pose-wm-dr --name sft_pose_wm_dr --obs_mode pose --reason wm
```

Fetch the weights with `git lfs install && git lfs pull` (a plain clone only gets pointer files).

```bash
MODEL_PATH=$PWD/checkpoints/qwen3-0.6b-compact-step30 MEM_FRACTION=0.3 MAX_MODEL_LEN=4096 bash scripts/serve_model.sh
MODEL=$PWD/checkpoints/qwen3-0.6b-compact-step30 bash scripts/eval_vagen.sh \
  configs/eval_src_approach_text_compact.yaml envs.0.harness=no_concat
```

Not included: the optimizer states (2.4 GB each, above GitHub's LFS file-size limit) and the
verl `model_*.pt` copies of the same weights, so training cannot be resumed from these.
