#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Paper-facing A100 inference throughput sweeps.
# Chart 1: four architectures from 256 through 65K tokens.
# Chart 2: native BDLM cached architectures from 131K through 262K tokens.

MODE="${1:-dry-run}"
if [[ "$MODE" != "dry-run" && "$MODE" != "submit" && "$MODE" != "submit-block" && "$MODE" != "submit-four" ]]; then
  echo "usage: $0 [dry-run|submit|submit-four|submit-block]" >&2
  exit 2
fi

export BDLM_REPRO_GPU="${BDLM_REPRO_GPU:-A100-80GB}"
export BDLM_REPRO_RESULTS_VOLUME="${BDLM_REPRO_RESULTS_VOLUME:-bdlm-release-inference-a100}"
export BDLM_REPRO_TORCH_CUDA_ARCH_LIST=8.0
export BDLM_REPRO_ALLOW_NOWAIT=1

submit_four_arch() {
  BDLM_REPRO_APP_NAME="${BDLM_REPRO_APP_NAME:-bdlm-release-infer-four-arch-a100}" \
  modal run --detach scripts/modal_reproduce_diffumamba_paper_h100.py \
    --submit \
    --no-wait \
    --size 350m \
    --families full_recompute,simple_block_cache,optimized_cached_probe \
    --model-keys attention_diffusion_lm,diffumamba_h,attention_bdlm,bdlm_mamba2_h \
    --lengths 256,512,1024,2048,4096,8192,16384,32768,65536 \
    --prompt-output-pairs 0:256,0:512,0:1024,0:2048,0:4096,0:8192,0:16384,0:32768,0:65536 \
    --p-values 16 \
    --sample-block-size 256 \
    --warmup-runs 5 \
    --measure-runs 15 \
    --cuda-graphs \
    --sample-cached-denoise-cudagraphs
}

submit_block_extended() {
  BDLM_REPRO_APP_NAME="${BDLM_REPRO_APP_NAME:-bdlm-release-infer-block-extended-a100}" \
  modal run --detach scripts/modal_reproduce_diffumamba_paper_h100.py \
    --submit \
    --no-wait \
    --size 350m \
    --families simple_block_cache,optimized_cached_probe \
    --model-keys attention_bdlm,bdlm_mamba2_h \
    --lengths 131072,204800,262144 \
    --prompt-output-pairs 0:131072,0:204800,0:262144 \
    --p-values 16 \
    --sample-block-size 256 \
    --warmup-runs 5 \
    --measure-runs 15 \
    --cuda-graphs \
    --sample-cached-denoise-cudagraphs
}

case "$MODE" in
  dry-run)
    echo "$0 submit-four"
    echo "$0 submit-block"
    ;;
  submit)
    submit_four_arch
    submit_block_extended
    ;;
  submit-four)
    submit_four_arch
    ;;
  submit-block)
    submit_block_extended
    ;;
esac
