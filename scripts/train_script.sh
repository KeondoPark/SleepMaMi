#!/usr/bin/env bash
# SleepMaMi training pipeline with the configs in configs/:
#   1. Micro-Encoder pretraining   (PT_6mod_9ds_CL)           -> experiments/micro.ckpt        (final_ckpt_name)
#   2. Macro-Encoder pretraining   (PTseq_6mod_CL_full_night) -> experiments/macro_micro.ckpt  (final_ckpt_name)
#   3. Downstream tasks on SHHS1 from the pretrained encoders (see `pretrain_checkpoint` in each config)
# Each stage reads the previous stage's checkpoint from experiments/; the script stops at the first failure.
#   bash scripts/train_script.sh               (add --no_wandb to the commands to disable W&B logging)
set -euo pipefail
cd "$(dirname "$0")/.."     # the training scripts resolve configs/ and experiments/ relative to the repo root
PY=${PY:-python}

# 1-2. Pretraining
$PY pretrain.py     --config PT_6mod_9ds_CL
$PY pretrain_seq.py --config PTseq_6mod_CL_full_night

# 3. Downstream
$PY finetune.py --config FT_6mod_CL_full_night     # sleep staging, full night (Micro + Macro)
$PY finetune.py --config FT_6mod_CL                # sleep staging, 30-s epochs (Micro only)
$PY finetune.py --config FT_6mod_CL_ah             # apnea / hypopnea segmentation (Micro only)
