#!/usr/bin/env bash
# SurgicAI's pretrained policies under the reset shifts of the suite (AMBF, env server stopped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/sim_env.sh
pkill -f "[v]agen_src\.serve" || true; sleep 4
for alg in BC TD3_HER_BC; do for c in id needle_x2 needle_x3 start_jitter; do
  "$SIM_PYTHON" scripts/eval_surgicai_baseline.py --task approach --algorithm $alg --condition $c --num_episodes "${N:-50}" \
     --out_dir results/generalization/baseline 2>&1 | grep -E "^\[${N:-50}/|Saved|Error|Traceback" | cut -c1-140
done; done
(bash scripts/serve_sim.sh --task approach --port 8000 --camera_topic "" > results/logs/serve_approach.log 2>&1 &)
