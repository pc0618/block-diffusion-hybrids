#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Paper-facing 350M BDLM scale-up rows:
# BDLM attention and BDLM Mamba2-H, 8192-token sequences, global batch 64.

MODE="${1:-dry-run}"
if [[ "$MODE" != "dry-run" && "$MODE" != "submit" ]]; then
  echo "usage: $0 [dry-run|submit]" >&2
  exit 2
fi

export BDLM_TIME_VOLUME="${BDLM_TIME_VOLUME:-bdlm-350m-dclm-release}"
export BDLM_TIME_WANDB_PROJECT="${BDLM_TIME_WANDB_PROJECT:-bdlm-350m-dclm-release}"
export BDLM_TIME_DATASET=dclm
export BDLM_TIME_TRAINING_OBJECTIVE=bd3lm
export BDLM_TIME_USE_TIMESTEP_CONDITIONING=0
export BDLM_TIME_GPU="${BDLM_TIME_GPU:-A100-80GB}"
export BDLM_TIME_NPROC_PER_NODE=8
export BDLM_TIME_ZERO_STAGE=2
export BDLM_TIME_EFFECTIVE_BATCH=64
export BDLM_TIME_BS_CANDIDATES=8
export BDLM_TIME_TRAIN_SEQ_LEN=8192
export BDLM_TIME_BLOCK_SIZE=256
export BDLM_TIME_DIFFUSION_STEPS=16
export BDLM_TIME_TRAIN_LR_WARMUP_STEPS=2000
export BDLM_TIME_SAVE_EVERY=500
export BDLM_TIME_EVAL_EVERY=0
export BDLM_TIME_RUN_NAME_SUFFIX="${BDLM_TIME_RUN_NAME_SUFFIX:-notimestep-350m-release}"

cmd=(
  modal run
  scripts/modal_train_87m_baseline_time_estimates.py
  --scales 4x
  --rows bdlm_attention,bdlm_mamba2_h
  --lrs 1.2291265392e-3,2.6473494691e-3
  --steps 33668
  --no-activation-checkpointing
)

if [[ "$MODE" == "submit" ]]; then
  cmd=(modal run --detach scripts/modal_train_87m_baseline_time_estimates.py --submit "${cmd[@]:3}")
fi

printf '%q ' "${cmd[@]}"
printf '\n'
if [[ "$MODE" == "dry-run" ]]; then
  exit 0
fi
exec "${cmd[@]}"
