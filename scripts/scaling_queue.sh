#!/usr/bin/env bash
# Scaling study queue: 4 sizes x 4 data fractions (seed 0), run one after the other on GPUs 0,1.
# Order (fraction first): 100% (B, XS, S, L), then 10%, then 1%, then 30% (B, XS, S, L in each block).
# B-100% is normally launched first on its own (scripts/scaling_B100.sh); every stage whose output
# exists is skipped, so its finished stages are not re-run here. A failed combination is logged and
# the queue continues with the next one.
#   nohup bash scripts/scaling_queue.sh > experiments/scaling/logs/queue.out 2>&1 &
set -u
export WANDB_MODE=offline
export MASTER_PORT=29588
cd "$(dirname "$0")/.."
mkdir -p experiments/scaling/logs
PY=/opt/conda/envs/sleepmami/bin/python
for FRAC in 100 10 1 30; do
  for SIZE in B XS S L; do
    echo "[$(date '+%F %T')] start ${SIZE} ${FRAC}%"
    if $PY scripts/scaling.py --size "$SIZE" --fraction "$FRAC" --seed 0 --gpus 0 1; then
      echo "[$(date '+%F %T')] done ${SIZE} ${FRAC}%"
    else
      echo "[$(date '+%F %T')] FAILED ${SIZE} ${FRAC}% (see experiments/scaling/logs/sc_${SIZE}_f$(printf %03d $FRAC)_s0_*.log)"
    fi
  done
done
$PY scripts/scaling.py --collect
