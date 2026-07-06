# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from block_diffusion_cuda.config import ModelConfig
import block_diffusion_cuda.diffusion as diffusion_module
from block_diffusion_cuda.diffusion import BlockDiffusionObjective
from block_diffusion_cuda.model import BlockDiffusionDenoiser, DDiTLayerNorm


def _tiny_ddit_config(**overrides) -> ModelConfig:
    values = dict(
        vocab_size=13,
        mask_token_id=13,
        d_model=16,
        n_heads=4,
        n_layers=1,
        mlp_ratio=2.0,
        block_size=2,
        window_blocks=2,
        diffusion_steps=8,
        variant="ddit_attention",
        training_objective="bd3lm",
        bd3lm_sampling_eps=1e-3,
        position_encoding="rope",
        use_timestep_conditioning=False,
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_ddit_no_timestep_conditioning_uses_constant_noise_embedding() -> None:
    torch.manual_seed(0)
    model = BlockDiffusionDenoiser(_tiny_ddit_config())

    cond = model._time_conditioning(torch.tensor([0, 3, 7], dtype=torch.long))

    assert torch.allclose(cond[0], cond[1])
    assert torch.allclose(cond[1], cond[2])
    assert not torch.allclose(cond, torch.zeros_like(cond))


def test_ddit_attention_uses_upstream_style_layernorm_and_no_qk_norm() -> None:
    model = BlockDiffusionDenoiser(_tiny_ddit_config())

    assert isinstance(model.final_norm, DDiTLayerNorm)
    assert isinstance(model.layers[0].norm1, DDiTLayerNorm)
    assert model.layers[0].mixer.normalize_qk is False


def test_diffumamba_variants_use_ddit_recipe_for_sparse_attention_layers() -> None:
    config = _tiny_ddit_config(variant="diffumamba_h", n_layers=1)
    model = BlockDiffusionDenoiser(config)

    assert isinstance(model.final_norm, DDiTLayerNorm)
    assert model.final_ada_ln is not None
    assert isinstance(model.layers[0].norm1, DDiTLayerNorm)
    assert model.layers[0].use_attention is True
    assert model.layers[0].mixer.normalize_qk is False

    cond = model._time_conditioning(torch.tensor([0, 4, 7], dtype=torch.long))
    assert torch.allclose(cond[0], cond[1])
    assert torch.allclose(cond[1], cond[2])
    assert not torch.allclose(cond, torch.zeros_like(cond))


def test_partial_bwd_exact_variant_uses_ddit_final_ada_ln() -> None:
    config = _tiny_ddit_config(variant="diffumamba_h_partial_bwd", n_layers=1)
    model = BlockDiffusionDenoiser(config)
    hidden = torch.randn(2, 3, config.d_model)
    cond = model._time_conditioning(torch.tensor([1, 2], dtype=torch.long))

    out = model._finalize_block_hidden(hidden, cond=cond)

    assert isinstance(model.final_norm, DDiTLayerNorm)
    assert model.final_ada_ln is not None
    assert out.shape == hidden.shape


def test_bdlm_mamba_no_timestep_conditioning_keeps_constant_adaln_vector() -> None:
    variant = "diffumamba_h_partial_bwd"
    model = BlockDiffusionDenoiser(_tiny_ddit_config(variant=variant, d_model=32, n_layers=1))

    cond = model._time_conditioning(torch.tensor([0, 3, 7], dtype=torch.long))

    assert torch.allclose(cond[0], cond[1]), variant
    assert torch.allclose(cond[1], cond[2]), variant
    assert not torch.allclose(cond, torch.zeros_like(cond)), variant


def test_ddit_attention_all_block_training_uses_tiled_ce(monkeypatch) -> None:
    torch.manual_seed(1)
    config = _tiny_ddit_config(all_block_objective=True, baseline_all_block_timestep_conditioning=True)
    model = BlockDiffusionDenoiser(config)
    objective = BlockDiffusionObjective(config)
    calls = {"count": 0}
    original_tiled_ce = diffusion_module.tiled_linear_cross_entropy

    def counted_tiled_ce(*args, **kwargs):
        calls["count"] += 1
        return original_tiled_ce(*args, **kwargs)

    monkeypatch.setenv("BLOCK_DIFFUSION_USE_TILED_LINEAR_CE", "1")
    monkeypatch.setattr(diffusion_module, "tiled_linear_cross_entropy", counted_tiled_ce)

    tokens = torch.randint(0, config.vocab_size, (2, config.max_seq_len), dtype=torch.long)
    stats = objective.loss(model, tokens, generator=torch.Generator().manual_seed(2))

    assert calls["count"] > 0
    assert torch.isfinite(stats["loss"])
    stats["loss"].backward()
    assert model.output_proj.weight.grad is not None
    assert torch.isfinite(model.output_proj.weight.grad).all()


def test_ddit_attention_forward_outputs_can_skip_logits() -> None:
    torch.manual_seed(3)
    config = _tiny_ddit_config(baseline_all_block_timestep_conditioning=True)
    model = BlockDiffusionDenoiser(config)
    tokens = torch.randint(0, config.vocab_size, (2, config.max_seq_len), dtype=torch.long)
    noisy = torch.full_like(tokens, config.mask_token_id)
    timesteps = torch.randint(0, config.diffusion_steps, tokens.shape, dtype=torch.long)

    outputs = model.forward_block_diffusion_baseline_outputs(
        noisy,
        tokens,
        timesteps,
        project_logits=False,
    )

    assert "block_hidden" in outputs
    assert "logits" not in outputs
    assert outputs["block_hidden"].shape == (2, config.max_seq_len, config.d_model)
