# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn.functional as F

from block_diffusion_cuda.config import ModelConfig
from block_diffusion_cuda.diffusion import BlockDiffusionObjective, CorruptedBatch


class TinyDenoiser(torch.nn.Module):
    def __init__(self, hidden: torch.Tensor, lm_weight: torch.Tensor):
        super().__init__()
        self.hidden = torch.nn.Parameter(hidden.clone())
        self.lm_weight = torch.nn.Parameter(lm_weight.clone())

    def forward_outputs(self, context_tokens, noisy_tokens, timesteps, **kwargs):
        del context_tokens, timesteps, kwargs
        return {
            "logits": None,
            "stability_logits": None,
            "block_hidden": self.hidden[: noisy_tokens.shape[0], : noisy_tokens.shape[1]],
        }

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.lm_weight.T


class TinyPaddedDenoiser(torch.nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.token_embed = torch.nn.Embedding(vocab_size, d_model)
        self.context_scale = torch.nn.Parameter(torch.randn(d_model))
        self.lm_weight = torch.nn.Parameter(torch.randn(vocab_size, d_model))

    def forward_outputs_padded_contexts(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
        project_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        del context_tokens, timesteps, project_logits
        context_term = context_lengths.to(dtype=self.token_embed.weight.dtype).view(-1, 1, 1)
        block_hidden = self.token_embed(noisy_tokens) + 0.01 * context_term * self.context_scale.view(1, 1, -1)
        return {"logits": None, "stability_logits": None, "block_hidden": block_hidden}

    def forward_block_diffusion_baseline_outputs(
        self,
        noisy_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *,
        project_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        del project_logits
        timestep_term = 0.0
        if timesteps is not None:
            timestep_term = timesteps.to(dtype=self.token_embed.weight.dtype).unsqueeze(-1) * 0.01
        block_hidden = self.token_embed(noisy_tokens) + timestep_term * self.context_scale.view(1, 1, -1)
        return {"logits": None, "stability_logits": None, "block_hidden": block_hidden}

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.lm_weight.T


def test_bd3lm_objective_matches_manual_weighted_ce() -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 3, 4)
    lm_weight = torch.randn(7, 4)
    model = TinyDenoiser(hidden, lm_weight)
    objective = BlockDiffusionObjective(
        ModelConfig(
            vocab_size=7,
            mask_token_id=6,
            block_size=3,
            training_objective="bd3lm",
            bd3lm_sampling_eps=1e-3,
        )
    )
    target_tokens = torch.tensor([[1, 2, 3], [4, 0, 1]])
    masked_positions = torch.tensor([[True, False, True], [False, True, True]])
    loss_token_mask = torch.tensor([[True, True, True], [True, True, False]])
    loss_weights = torch.tensor([2.0, 4.0])
    batch = CorruptedBatch(
        context_tokens=torch.empty(2, 0, dtype=torch.long),
        target_tokens=target_tokens,
        noisy_tokens=torch.full_like(target_tokens, 6),
        masked_positions=masked_positions,
        timesteps=torch.tensor([0, 1]),
        loss_weights=loss_weights,
        loss_token_mask=loss_token_mask,
    )

    stats = objective._loss_on_batch(model, batch)

    logits = hidden @ lm_weight.T
    token_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_tokens.reshape(-1), reduction="none")
    token_ce = token_ce.view_as(target_tokens)
    supervised = masked_positions & loss_token_mask
    expected = (token_ce * loss_weights.unsqueeze(-1) * supervised).sum() / loss_token_mask.sum()
    assert torch.allclose(stats["loss"], expected)
    assert torch.allclose(stats["bd3lm_token_nll"], expected)
    assert stats["num_masked"].item() == float(loss_token_mask.sum().item())
    assert stats["num_corrupted"].item() == float(supervised.sum().item())

    stats["loss"].backward()
    assert model.hidden.grad is not None
    assert model.lm_weight.grad is not None


def test_baseline_all_block_row_chunking_matches_unchunked(monkeypatch) -> None:
    torch.manual_seed(0)
    vocab_size = 11
    d_model = 5
    model_ref = TinyPaddedDenoiser(vocab_size, d_model)
    model_chunked = TinyPaddedDenoiser(vocab_size, d_model)
    model_chunked.load_state_dict(model_ref.state_dict())
    objective = BlockDiffusionObjective(
        ModelConfig(
            vocab_size=vocab_size,
            mask_token_id=vocab_size - 1,
            block_size=2,
            variant="ddit_attention",
            training_objective="bd3lm",
            bd3lm_sampling_eps=1e-3,
        )
    )
    batch = CorruptedBatch(
        context_tokens=torch.tensor(
            [
                [10, 10, 10, 10, 10, 10],
                [1, 2, 10, 10, 10, 10],
                [1, 2, 3, 4, 10, 10],
                [1, 2, 3, 4, 5, 6],
            ],
            dtype=torch.long,
        ),
        target_tokens=torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long),
        noisy_tokens=torch.full((4, 2), vocab_size - 1, dtype=torch.long),
        masked_positions=torch.ones(4, 2, dtype=torch.bool),
        timesteps=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        context_lengths=torch.tensor([0, 2, 4, 6], dtype=torch.long),
        loss_weights=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        loss_token_mask=torch.ones(4, 2, dtype=torch.bool),
    )

    monkeypatch.setenv("BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK", "0")
    ref = objective._loss_on_batch(model_ref, batch)
    ref["loss"].backward()

    monkeypatch.setenv("BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK", "2")
    actual = objective._loss_on_batch(model_chunked, batch)
    actual["loss"].backward()

    assert torch.allclose(actual["loss"], ref["loss"])
    assert torch.allclose(model_chunked.token_embed.weight.grad, model_ref.token_embed.weight.grad)
    assert torch.allclose(model_chunked.context_scale.grad, model_ref.context_scale.grad)
    assert torch.allclose(model_chunked.lm_weight.grad, model_ref.lm_weight.grad)


def test_baseline_full_sequence_row_chunking_matches_unchunked(monkeypatch) -> None:
    torch.manual_seed(0)
    vocab_size = 11
    d_model = 5
    model_ref = TinyPaddedDenoiser(vocab_size, d_model)
    model_chunked = TinyPaddedDenoiser(vocab_size, d_model)
    model_chunked.load_state_dict(model_ref.state_dict())
    objective = BlockDiffusionObjective(
        ModelConfig(
            vocab_size=vocab_size,
            mask_token_id=vocab_size - 1,
            block_size=2,
            variant="ddit_attention",
            training_objective="bd3lm",
            bd3lm_sampling_eps=1e-3,
            baseline_all_block_timestep_conditioning=True,
        )
    )
    batch = CorruptedBatch(
        context_tokens=torch.full((4, 6), vocab_size - 1, dtype=torch.long),
        target_tokens=torch.tensor(
            [
                [1, 2, 3, 4, 5, 6],
                [2, 3, 4, 5, 6, 7],
                [3, 4, 5, 6, 7, 8],
                [4, 5, 6, 7, 8, 9],
            ],
            dtype=torch.long,
        ),
        noisy_tokens=torch.empty(4, 0, dtype=torch.long),
        masked_positions=torch.ones(4, 6, dtype=torch.bool),
        timesteps=torch.arange(24, dtype=torch.long).view(4, 6),
        full_sequence_mode=True,
        loss_weights=torch.ones(4, 6),
    )

    monkeypatch.setenv("BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK", "0")
    ref = objective._loss_on_batch(model_ref, batch)
    ref["loss"].backward()

    monkeypatch.setenv("BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK", "2")
    actual = objective._loss_on_batch(model_chunked, batch)
    actual["loss"].backward()

    assert torch.allclose(actual["loss"], ref["loss"])
    assert torch.allclose(model_chunked.token_embed.weight.grad, model_ref.token_embed.weight.grad)
    assert torch.allclose(model_chunked.context_scale.grad, model_ref.context_scale.grad)
    assert torch.allclose(model_chunked.lm_weight.grad, model_ref.lm_weight.grad)
