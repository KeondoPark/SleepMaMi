#!/usr/bin/env bash
# B-100% after the H200 PatchEmbed fix: Micro pretraining + Micro-only SHHS1 probe first. If the probe's test accuracy
# is >= 0.79, finish B-100% (Macro + full-night probe) and then run the full queue (scripts/scaling_queue.sh).
#   nohup bash scripts/scaling_B100_gate.sh > experiments/scaling/logs/queue_B100_gate.out 2>&1 &
set -u
export WANDB_MODE=offline
export MASTER_PORT=29588
cd "$(dirname "$0")/.."
mkdir -p experiments/scaling/logs
PY=/opt/conda/envs/sleepmami/bin/python
$PY scripts/scaling.py --size B --fraction 100 --seed 0 --gpus 0 1 --stages micro mprobe
R=experiments/scaling/sc_B_f100_s0_mprobe-results.json
ACC=$($PY -c "import json; print(json.load(open('$R'))['test']['test_acc'])" 2>/dev/null || echo 0)
echo "[$(date '+%F %T')] B-100% Micro-only probe test accuracy: $ACC"
if $PY -c "import sys; sys.exit(0 if float('$ACC') >= 0.79 else 1)"; then
  echo "[$(date '+%F %T')] GATE PASSED (>= 0.79): Macro + full-night probe, then the full queue"
  $PY scripts/scaling.py --size B --fraction 100 --seed 0 --gpus 0 1
  bash scripts/scaling_queue.sh
else
  echo "[$(date '+%F %T')] GATE FAILED (< 0.79): stopping"
fi
echo "[$(date '+%F %T')] ALLDONE"
