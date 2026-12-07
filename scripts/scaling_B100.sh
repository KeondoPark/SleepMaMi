#!/usr/bin/env bash
# Scaling study, one combination: size B at 100% data (reproduction check of main's SleepMaMi pipeline).
# Micro pretraining -> Macro pretraining -> SHHS1 full-night probe, plus the SHHS1 Micro-only 30-s probe.
# Stages whose output exists are skipped, so this can be re-run after an interruption.
#   nohup bash scripts/scaling_B100.sh > experiments/scaling/logs/queue_B100.out 2>&1 &
set -u
export WANDB_MODE=offline
export MASTER_PORT=29588
cd "$(dirname "$0")/.."
mkdir -p experiments/scaling/logs
PY=/opt/conda/envs/sleepmami/bin/python
$PY scripts/scaling.py --size B --fraction 100 --seed 0 --gpus 0 1
