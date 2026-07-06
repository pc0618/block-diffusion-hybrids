# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest

from block_diffusion_cuda.bd3lm_validation import bd3lm_lightning_style_val_fields, resolve_bd3lm_validation_config
from block_diffusion_cuda.config import ModelConfig


def test_auto_uses_mdlm_for_non_all_block_checkpoint() -> None:
    cfg = ModelConfig(block_size=128, window_blocks=8, all_block_objective=False)

    eval_cfg, objective = resolve_bd3lm_validation_config(cfg, seq_len=8192, objective="auto")

    assert objective == "mdlm"
    assert eval_cfg.block_size == 8192
    assert eval_cfg.window_blocks == 1
    assert eval_cfg.max_seq_len == 8192
    assert eval_cfg.all_block_objective is False
    assert eval_cfg.hybrid_all_block_prefix_cache_training_v0 is False
    assert eval_cfg.training_objective == "bd3lm"


def test_auto_uses_bdlm_for_all_block_checkpoint() -> None:
    cfg = ModelConfig(block_size=32, window_blocks=256, all_block_objective=True)

    eval_cfg, objective = resolve_bd3lm_validation_config(cfg, seq_len=8192, objective="auto")

    assert objective == "bdlm"
    assert eval_cfg.block_size == 32
    assert eval_cfg.window_blocks == 256
    assert eval_cfg.max_seq_len == 8192
    assert eval_cfg.all_block_objective is True
    assert eval_cfg.training_objective == "bd3lm"


def test_forced_mdlm_overrides_all_block_checkpoint() -> None:
    cfg = ModelConfig(
        block_size=32,
        window_blocks=256,
        all_block_objective=True,
        hybrid_all_block_prefix_cache_training_v0=True,
        hybrid_all_block_chunk_size=16,
    )

    eval_cfg, objective = resolve_bd3lm_validation_config(cfg, seq_len=8192, objective="mdlm")

    assert objective == "mdlm"
    assert eval_cfg.block_size == 8192
    assert eval_cfg.window_blocks == 1
    assert eval_cfg.max_seq_len == 8192
    assert eval_cfg.all_block_objective is False
    assert eval_cfg.hybrid_all_block_prefix_cache_training_v0 is False
    assert eval_cfg.hybrid_all_block_chunk_size == 0


def test_forced_bdlm_requires_block_aligned_sequence() -> None:
    cfg = ModelConfig(block_size=96, all_block_objective=False)

    with pytest.raises(ValueError, match="divisible"):
        resolve_bd3lm_validation_config(cfg, seq_len=8192, objective="bdlm")


def test_lightning_style_val_ppl_aliases_exp_mean_nll() -> None:
    fields = bd3lm_lightning_style_val_fields(6.001497745513916)

    expected_ppl = math.exp(6.001497745513916)
    assert fields["bd3lm_lightning_compatible_metric"] is True
    assert fields["val/nll"] == pytest.approx(6.001497745513916)
    assert fields["official_style_val_nll"] == pytest.approx(6.001497745513916)
    assert fields["val/ppl"] == pytest.approx(expected_ppl)
    assert fields["official_style_val_ppl"] == pytest.approx(expected_ppl)
