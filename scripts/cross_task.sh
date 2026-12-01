#!/usr/bin/env bash
# Run one policy on other SurgicAI subtasks in AMBF (one env server per task, in turn).
#   bash scripts/cross_task.sh "place regrasp pullout" --model oracle --name oracle --n 30
# Leaves an `approach` server running on port 8000 when done.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="${PY:-$HOME/vagen_src/venv_vagen/bin/python}"
TASKS="$1"; shift
start() {
  pkill -f "[v]agen_src\.serve" || true; sleep 4
  (bash scripts/serve_sim.sh --task "$1" --port 8000 --camera_topic "" > "results/logs/serve_$1.log" 2>&1 &)
  for _ in $(seq 90); do sleep 2; grep -q "Uvicorn running\|Traceback" "results/logs/serve_$1.log" && break; done
  grep -E "Traceback|Error" "results/logs/serve_$1.log" | head -3
}
for t in $TASKS; do
  start "$t"
  timeout 600 "$PY" scripts/eval_suite.py --backend remote --task "$t" --conditions id "$@" 2>&1 | grep -E "success |rror" | cut -c1-170
done
start approach
