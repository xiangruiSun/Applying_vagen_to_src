#!/usr/bin/env bash
# Train and evaluate the supervised ablation arms on the surrogate (GPU, no AMBF).
#   bash scripts/run_ablation.sh            # all arms
#   bash scripts/run_ablation.sh pose_wm_dr # one arm
# Arm = name obs_mode reason dr [variants...]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="${PY:-$HOME/vagen_src/venv_vagen/bin/python}"
N="${N:-300}"
ARMS=(
  "offset_none_narrow offset none narrow default"
  "offset_none_dr     offset none wide   default"
  "offset_tp_dr       offset tp   wide   default"
  "pose_none_narrow   pose   none narrow default"
  "pose_none_dr       pose   none wide   default"
  "pose_se_dr         pose   se   wide   default"
  "pose_tp_dr         pose   tp   wide   default"
  "pose_wm_dr         pose   wm   wide   default"
  "pose_wm_narrow     pose   wm   narrow default"
  "offset_none_dr_pa  offset none wide   default p1 p2 p3"
  "pose_wm_dr_pa      pose   wm   wide   default p1 p2 p3"
)
mkdir -p exps/sft results/logs
for arm in "${ARMS[@]}"; do
  read -r name obs reason dr variants <<<"$arm"
  if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi
  if [ ! -f "exps/sft/$name/sft_meta.json" ]; then
    $PY scripts/train_sft.py --obs_mode "$obs" --reason "$reason" --dr "$dr" --variants $variants \
        --out "exps/sft/$name" ${SFT_ARGS:-} 2>&1 | grep -vE "^reset|^max episode|^step size|^reward type|^Translation" > "results/logs/sft_$name.log"
  fi
  $PY scripts/eval_suite.py --model "exps/sft/$name" --name "sft_$name" --obs_mode "$obs" --reason "$reason" --n "$N" ${CONDS:+--conditions $CONDS} \
      2>&1 | grep -E "success|Error" | tee -a "results/logs/eval_sft_$name.log"
done
