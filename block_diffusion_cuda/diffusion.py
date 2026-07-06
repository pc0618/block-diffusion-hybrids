# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import (
    DDIT_ATTENTION_VARIANTS,
    PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS,
    BlockDiffusionDenoiser,
    PackedPrefixCache,
    PackedPrefixLayerCache,
    PrefixCache,
)
from .tiled_cross_entropy import tiled_linear_argmax, tiled_linear_cross_entropy, use_tiled_linear_ce_default

ATTENTION_BASELINE_VARIANTS = set(DDIT_ATTENTION_VARIANTS)


def _env_bool_mode(name: str, default: str = "0") -> str:
    value = os.environ.get(name, default).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return "1"
    if value in {"0", "false", "no", "off"}:
        return "0"
    return value


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _lm_head_weight(model: torch.nn.Module) -> torch.Tensor | None:
    output_proj = getattr(model, "output_proj", None)
    if output_proj is not None and hasattr(output_proj, "weight"):
        return output_proj.weight
    lm_weight = getattr(model, "lm_weight", None)
    if isinstance(lm_weight, torch.Tensor):
        return lm_weight
    return None


@dataclass(frozen=True)
class NoiseSchedule:
    """Map diffusion time to the probability of masking a token."""

    name: str = "loglinear"
    eps: float = 1e-3
    exp: float = 2.0

    def move_chance(self, t: torch.Tensor) -> torch.Tensor:
        if self.name == "loglinear":
            return t.clamp(min=self.eps, max=1.0)
        if self.name == "cosine":
            return (1.0 - torch.cos(t * torch.pi / 2.0)).clamp(min=self.eps, max=1.0)
        if self.name == "exp":
            return t.pow(self.exp).clamp(min=self.eps, max=1.0)
        raise ValueError(f"unsupported noise schedule {self.name!r}")


@dataclass
class CorruptedBatch:
    """Prepared denoising batch with clean targets, noisy inputs, and loss masks."""

    context_tokens: torch.Tensor
    target_tokens: torch.Tensor
    noisy_tokens: torch.Tensor
    masked_positions: torch.Tensor
    timesteps: torch.Tensor
    context_lengths: torch.Tensor | None = None
    full_sequence_mode: bool = False
    loss_weights: torch.Tensor | None = None
    loss_token_mask: torch.Tensor | None = None


class BlockDiffusionObjective:
    """Construct corruption, training losses, and samplers for MDLM/BDLM models."""

    def __init__(self, config: ModelConfig, schedule: NoiseSchedule | None = None):
        self.config = config
        self.schedule = schedule or NoiseSchedule()

    def _uses_bd3lm_objective(self) -> bool:
        return self.config.training_objective == "bd3lm"

    def _sample_bd3lm_t(
        self,
        batch: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        eps = float(self.config.bd3lm_sampling_eps)
        if not (0.0 < eps < 1.0):
            raise ValueError(f"bd3lm_sampling_eps must be in (0, 1), got {eps}")
        return eps + (1.0 - eps) * torch.rand((batch,), generator=generator, device=device)

    def _timesteps_from_continuous_t(self, continuous_t: torch.Tensor) -> torch.Tensor:
        # The hybrid models use discrete timestep embeddings. The noising/loss
        # objective remains continuous; this integer only selects the conditioning
        # bucket when timestep conditioning is enabled.
        return torch.floor(continuous_t * float(self.config.diffusion_steps)).to(torch.long).clamp(
            min=0,
            max=max(0, self.config.diffusion_steps - 1),
        )

    def _token_loss_weights(self, batch: CorruptedBatch) -> torch.Tensor | None:
        weights = batch.loss_weights
        if weights is None:
            return None
        if weights.shape == batch.target_tokens.shape:
            return weights.to(device=batch.target_tokens.device)
        if weights.ndim == 1 and weights.shape[0] == batch.target_tokens.shape[0]:
            return weights.to(device=batch.target_tokens.device).unsqueeze(-1).expand_as(batch.target_tokens)
        raise ValueError(
            f"loss_weights must be shape {tuple(batch.target_tokens.shape)} or "
            f"({batch.target_tokens.shape[0]},), got {tuple(weights.shape)}"
        )

    def _loss_token_mask(self, batch: CorruptedBatch) -> torch.Tensor:
        if batch.loss_token_mask is None:
            return torch.ones_like(batch.target_tokens, dtype=torch.bool)
        if batch.loss_token_mask.shape != batch.target_tokens.shape:
            raise ValueError(
                f"loss_token_mask must have shape {tuple(batch.target_tokens.shape)}, "
                f"got {tuple(batch.loss_token_mask.shape)}"
            )
        return batch.loss_token_mask.to(device=batch.target_tokens.device, dtype=torch.bool)

    def _bd3lm_loss_denominator(self, batch: CorruptedBatch) -> torch.Tensor:
        return self._loss_token_mask(batch).sum().to(dtype=torch.float32)

    def _loss_count_for_batch(self, batch: CorruptedBatch) -> torch.Tensor:
        if self._uses_bd3lm_objective():
            return self._bd3lm_loss_denominator(batch).to(device=batch.target_tokens.device).clamp_min(1.0)
        return batch.masked_positions.sum().float().clamp_min(1.0)

    def _slice_packed_prefix_cache(
        self,
        packed_cache: PackedPrefixCache,
        start: int,
        end: int,
    ) -> PackedPrefixCache:
        context_lengths = packed_cache.context_lengths[start:end]
        max_context_len = int(context_lengths.max().item()) if context_lengths.numel() else 0
        layers: list[PackedPrefixLayerCache] = []
        for layer in packed_cache.layers:
            if layer.mixer_kind == "attention":
                if layer.attn_k is None or layer.attn_v is None:
                    raise RuntimeError("missing packed attention cache")
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="attention",
                        attn_k=layer.attn_k[start:end, :, :max_context_len, :],
                        attn_v=layer.attn_v[start:end, :, :max_context_len, :],
                    )
                )
            elif layer.mixer_kind == "mamba":
                if layer.mamba_conv_state is None or layer.mamba_ssm_state is None:
                    raise RuntimeError("missing packed Mamba cache")
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="mamba",
                        mamba_conv_state=layer.mamba_conv_state[start:end],
                        mamba_ssm_state=layer.mamba_ssm_state[start:end],
                    )
                )
            else:
                raise RuntimeError(f"unsupported packed cache mixer kind {layer.mixer_kind!r}")
        return PackedPrefixCache(batch_size=end - start, context_lengths=context_lengths, layers=layers)

    def _index_select_packed_prefix_cache(
        self,
        packed_cache: PackedPrefixCache,
        indices: torch.Tensor,
    ) -> PackedPrefixCache:
        context_lengths = packed_cache.context_lengths.index_select(0, indices)
        max_context_len = int(context_lengths.max().item()) if context_lengths.numel() else 0
        layers: list[PackedPrefixLayerCache] = []
        for layer in packed_cache.layers:
            if layer.mixer_kind == "attention":
                if layer.attn_k is None or layer.attn_v is None:
                    raise RuntimeError("missing packed attention cache")
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="attention",
                        attn_k=layer.attn_k.index_select(0, indices)[:, :, :max_context_len, :].contiguous(),
                        attn_v=layer.attn_v.index_select(0, indices)[:, :, :max_context_len, :].contiguous(),
                    )
                )
            elif layer.mixer_kind == "mamba":
                if layer.mamba_conv_state is None or layer.mamba_ssm_state is None:
                    raise RuntimeError("missing packed Mamba cache")
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="mamba",
                        mamba_conv_state=layer.mamba_conv_state.index_select(0, indices)
                        .transpose(1, 2)
                        .contiguous()
                        .transpose(1, 2),
                        mamba_ssm_state=layer.mamba_ssm_state.index_select(0, indices).contiguous(),
                    )
                )
            else:
                raise RuntimeError(f"unsupported packed cache mixer kind {layer.mixer_kind!r}")
        return PackedPrefixCache(batch_size=int(indices.numel()), context_lengths=context_lengths, layers=layers)

    def _select_packed_prefix_cache_for_dense_chunk(
        self,
        packed_cache: PackedPrefixCache,
        *,
        start: int,
        end: int,
    ) -> PackedPrefixCache:
        if start == 0 and end == packed_cache.batch_size:
            return packed_cache
        return self._slice_packed_prefix_cache(packed_cache, start, end)

    def _num_blocks(self, tokens: torch.Tensor) -> int:
        _, seq_len = tokens.shape
        if seq_len % self.config.block_size != 0:
            raise ValueError(
                f"training tokens length {seq_len} must be divisible by block_size {self.config.block_size}"
            )
        num_blocks = seq_len // self.config.block_size
        if num_blocks < 1:
            raise ValueError("need at least one block per training sample")
        return num_blocks

    def _slice_block(
        self,
        tokens: torch.Tensor,
        *,
        block_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_blocks = self._num_blocks(tokens)
        if not (0 <= block_index < num_blocks):
            raise ValueError(f"block_index {block_index} out of range for num_blocks {num_blocks}")
        start = block_index * self.config.block_size
        end = start + self.config.block_size
        context = tokens[:, :start]
        target = tokens[:, start:end]
        return context, target

    def _sample_target_block(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_blocks = self._num_blocks(tokens)
        block_index = torch.randint(0, num_blocks, (1,), generator=generator, device=tokens.device).item()
        return self._slice_block(tokens, block_index=block_index)

    def _reverse_step_tensors(
        self,
        *,
        batch: int,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
        timestep_tensors: list[torch.Tensor] = []
        remask_prob_tensors: list[torch.Tensor | None] = []
        for step in reversed(range(self.config.diffusion_steps)):
            timestep_tensors.append(torch.full((batch,), step, dtype=torch.long, device=device))
            if step == 0:
                remask_prob_tensors.append(None)
                continue
            next_t = torch.full((batch,), step - 1, dtype=torch.float32, device=device)
            remask_prob_tensors.append(
                self.schedule.move_chance((next_t + 1.0) / float(self.config.diffusion_steps)).unsqueeze(-1)
            )
        return timestep_tensors, remask_prob_tensors

    @staticmethod
    def _maybe_scale_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        scale = max(temperature, 1e-5)
        return logits if scale == 1.0 else logits / scale

    def _sample_logits(
        self,
        logits: torch.Tensor,
        *,
        temperature: float,
        top_k: int | None,
        output_shape: tuple[int, ...],
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """Sample from logits robustly for random-init throughput sweeps.

        Very large random BF16 Mamba stacks can produce non-finite logits before
        any training. These benchmarks measure systems throughput, so sanitize
        logits/probabilities instead of letting multinomial abort the row.
        """
        logits = self._maybe_scale_logits(logits, temperature).float()
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
        if top_k is not None:
            top_values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
            cutoff = top_values[..., -1:].clone()
            logits = logits.masked_fill(logits < cutoff, -1.0e4)
        probs = logits.softmax(dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        normalizer = probs.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(probs, 1.0 / float(probs.shape[-1]))
        probs = torch.where(normalizer > 0, probs / normalizer.clamp_min(1e-20), uniform)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1, generator=generator)
        return sampled.view(*output_shape)

    def _remask_sampled(
        self,
        sampled: torch.Tensor,
        *,
        remask_prob: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        remask = torch.rand(sampled.shape, generator=generator, device=sampled.device) < remask_prob
        return sampled.masked_fill(remask, self.config.mask_token_id)

    def corrupt(
        self,
        target_tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        """Sample a diffusion time and return a masked version of target tokens."""
        batch = target_tokens.shape[0]
        if self._uses_bd3lm_objective():
            continuous_t = self._sample_bd3lm_t(batch, device=target_tokens.device, generator=generator)
            timesteps = self._timesteps_from_continuous_t(continuous_t)
            return self.corrupt_at_timesteps(
                target_tokens,
                timesteps=timesteps,
                continuous_t=continuous_t,
                generator=generator,
            )
        timesteps = torch.randint(
            0,
            self.config.diffusion_steps,
            (batch,),
            generator=generator,
            device=target_tokens.device,
        )
        return self.corrupt_at_timesteps(target_tokens, timesteps=timesteps, generator=generator)

    def corrupt_at_timesteps(
        self,
        target_tokens: torch.Tensor,
        *,
        timesteps: torch.Tensor,
        continuous_t: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        """Mask target tokens at specified reverse-process timesteps."""
        if continuous_t is None:
            continuous_t = (timesteps.float() + 1.0) / float(self.config.diffusion_steps)
        else:
            continuous_t = continuous_t.to(device=target_tokens.device, dtype=torch.float32)
        move_chance = self.schedule.move_chance(continuous_t).unsqueeze(-1)
        masked = torch.rand(target_tokens.shape, generator=generator, device=target_tokens.device) < move_chance
        batch = target_tokens.shape[0]
        if not self._uses_bd3lm_objective() and not masked.any(dim=-1).all():
            rescue = torch.randint(
                0,
                target_tokens.shape[1],
                (batch,),
                generator=generator,
                device=target_tokens.device,
            )
            masked[torch.arange(batch, device=target_tokens.device), rescue] = True
        noisy = torch.where(masked, torch.full_like(target_tokens, self.config.mask_token_id), target_tokens)
        return CorruptedBatch(
            context_tokens=target_tokens.new_empty(batch, 0),
            target_tokens=target_tokens,
            noisy_tokens=noisy,
            masked_positions=masked,
            timesteps=timesteps,
            loss_weights=continuous_t.clamp_min(float(self.config.bd3lm_sampling_eps)).reciprocal()
            if self._uses_bd3lm_objective()
            else None,
        )

    def prepare_batch(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        """Prepare one context/current-block denoising example batch."""
        context, target = self._sample_target_block(tokens, generator=generator)
        corrupted = self.corrupt(target, generator=generator)
        corrupted.context_tokens = context
        return corrupted

    def prepare_all_blocks(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> list[CorruptedBatch]:
        """Prepare one active-block denoising batch for every block in the sequence."""
        batches: list[CorruptedBatch] = []
        for block_index in range(self._num_blocks(tokens)):
            context, target = self._slice_block(tokens, block_index=block_index)
            corrupted = self.corrupt(target, generator=generator)
            corrupted.context_tokens = context
            batches.append(corrupted)
        return batches

    def prepare_all_blocks_vectorized_baseline(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        return self.prepare_all_blocks_vectorized(tokens, generator=generator)

    def prepare_all_blocks_vectorized(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        """Stack all active-block denoising rows into one vectorized batch."""
        batch_size, _ = tokens.shape
        num_blocks = self._num_blocks(tokens)
        block_size = self.config.block_size
        max_context_len = (num_blocks - 1) * block_size
        total_examples = batch_size * num_blocks

        pad_token_id = self.config.mask_token_id
        context_tokens = tokens.new_full((total_examples, max_context_len), pad_token_id)
        target_tokens = tokens.new_empty((total_examples, block_size))
        context_lengths = torch.empty((total_examples,), dtype=torch.long, device=tokens.device)

        for block_index in range(num_blocks):
            start = block_index * block_size
            end = start + block_size
            row_start = block_index * batch_size
            row_end = row_start + batch_size
            context_len = start
            if context_len > 0:
                context_tokens[row_start:row_end, :context_len] = tokens[:, :context_len]
            target_tokens[row_start:row_end] = tokens[:, start:end]
            context_lengths[row_start:row_end] = context_len

        corrupted = self.corrupt(target_tokens, generator=generator)
        corrupted.context_tokens = context_tokens
        corrupted.context_lengths = context_lengths
        return corrupted

    def _slice_corrupted_batch(self, batch: CorruptedBatch, start: int, end: int) -> CorruptedBatch:
        return CorruptedBatch(
            context_tokens=batch.context_tokens[start:end],
            target_tokens=batch.target_tokens[start:end],
            noisy_tokens=batch.noisy_tokens[start:end],
            masked_positions=batch.masked_positions[start:end],
            timesteps=batch.timesteps[start:end],
            context_lengths=None if batch.context_lengths is None else batch.context_lengths[start:end],
            full_sequence_mode=batch.full_sequence_mode,
            loss_weights=None if batch.loss_weights is None else batch.loss_weights[start:end],
            loss_token_mask=None if batch.loss_token_mask is None else batch.loss_token_mask[start:end],
        )

    def prepare_all_blocks_reference_baseline(
        self,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> CorruptedBatch:
        batch_size, seq_len = tokens.shape
        num_blocks = self._num_blocks(tokens)
        if self._uses_bd3lm_objective():
            block_t = self._sample_bd3lm_t(batch_size * num_blocks, device=tokens.device, generator=generator).view(
                batch_size,
                num_blocks,
            )
            block_timesteps = self._timesteps_from_continuous_t(block_t)
        else:
            block_t = None
            block_timesteps = torch.randint(
                0,
                self.config.diffusion_steps,
                (batch_size, num_blocks),
                generator=generator,
                device=tokens.device,
            )
        token_timesteps = block_timesteps.repeat_interleave(self.config.block_size, dim=-1)
        if block_t is None:
            continuous_t = (token_timesteps.float() + 1.0) / float(self.config.diffusion_steps)
        else:
            continuous_t = block_t.repeat_interleave(self.config.block_size, dim=-1)
        move_chance = self.schedule.move_chance(continuous_t)
        masked = torch.rand(tokens.shape, generator=generator, device=tokens.device) < move_chance

        noisy = torch.where(masked, torch.full_like(tokens, self.config.mask_token_id), tokens)
        return CorruptedBatch(
            context_tokens=noisy,
            target_tokens=tokens,
            noisy_tokens=tokens.new_empty(batch_size, 0),
            masked_positions=masked,
            timesteps=token_timesteps,
            full_sequence_mode=True,
            loss_weights=continuous_t.clamp_min(float(self.config.bd3lm_sampling_eps)).reciprocal()
            if self._uses_bd3lm_objective()
            else None,
        )

    def backward_all_blocks_streaming(
        self,
        model: BlockDiffusionDenoiser,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        grad_scale: float = 1.0,
        backward_fn: Callable[[torch.Tensor], object] | None = None,
        backward_boundary_fn: Callable[[bool], object] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self.config.all_block_objective:
            raise RuntimeError("all-block backward streaming is only valid for the all-block objective")
        raw_model = _unwrap_model(model)

        def backward(loss: torch.Tensor, *, is_last_internal_backward: bool = True) -> None:
            if backward_boundary_fn is not None:
                backward_boundary_fn(is_last_internal_backward)
            if backward_fn is None:
                loss.backward()
            else:
                backward_fn(loss)

        if self.config.variant in ATTENTION_BASELINE_VARIANTS:
            batch = self.prepare_all_blocks_reference_baseline(tokens, generator=generator)
            default_row_chunk = "8" if self.config.block_size < batch.target_tokens.shape[1] else "0"
            row_chunk_value = os.environ.get("BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK", default_row_chunk)
            if row_chunk_value is None or row_chunk_value.strip().lower() == "auto":
                row_chunk_value = default_row_chunk
            row_chunk = int(row_chunk_value or "0")
            if row_chunk > 0 and batch.target_tokens.shape[0] > row_chunk:
                total_masked = self._loss_count_for_batch(batch)
                aggregated: dict[str, torch.Tensor] = {
                    "loss": torch.zeros((), device=tokens.device),
                    "masked_accuracy": torch.zeros((), device=tokens.device),
                    "num_masked": total_masked.detach(),
                    "num_corrupted": torch.zeros((), device=tokens.device),
                }
                accuracy_weight = torch.zeros((), device=tokens.device)
                mean_sums: dict[str, torch.Tensor] = {}
                mean_weights: dict[str, torch.Tensor] = {}
                sum_stats: dict[str, torch.Tensor] = {}
                for start in range(0, batch.target_tokens.shape[0], row_chunk):
                    end = min(batch.target_tokens.shape[0], start + row_chunk)
                    chunk = self._slice_corrupted_batch(batch, start, end)
                    stats = self._loss_on_batch(
                        model,
                        chunk,
                        generator=generator,
                        )
                    chunk_weight = (stats["num_masked"] / total_masked).detach()
                    backward(
                        stats["loss"] * chunk_weight * grad_scale,
                        is_last_internal_backward=(end >= batch.target_tokens.shape[0]),
                    )
                    aggregated["loss"] = aggregated["loss"] + stats["loss"].detach() * chunk_weight
                    chunk_accuracy_weight = stats.get("num_corrupted", stats["num_masked"]).detach()
                    if float(chunk_accuracy_weight.item()) <= 0.0:
                        chunk_accuracy_weight = stats["num_masked"].detach()
                    aggregated["masked_accuracy"] = (
                        aggregated["masked_accuracy"]
                        + stats["masked_accuracy"].detach() * chunk_accuracy_weight
                    )
                    accuracy_weight = accuracy_weight + chunk_accuracy_weight
                    aggregated["num_corrupted"] = aggregated["num_corrupted"] + stats.get(
                        "num_corrupted",
                        stats["num_masked"],
                    ).detach()
                    for key, value in stats.items():
                        if key in {"loss", "masked_accuracy", "num_masked", "num_corrupted"}:
                            continue
                        if key in {"bd3lm_token_count", "bd3lm_weighted_nll_sum"}:
                            if key not in sum_stats:
                                sum_stats[key] = torch.zeros_like(value, device=value.device)
                            sum_stats[key] = sum_stats[key] + value.detach()
                            continue
                        if key not in mean_sums:
                            mean_sums[key] = torch.zeros_like(value, device=value.device)
                            mean_weights[key] = torch.zeros((), device=value.device)
                        mean_sums[key] = mean_sums[key] + value.detach() * chunk_weight.to(value.device)
                        mean_weights[key] = mean_weights[key] + chunk_weight.to(value.device)
                    del stats, chunk
                aggregated["masked_accuracy"] = aggregated["masked_accuracy"] / accuracy_weight.clamp_min(1.0)
                for key, value in mean_sums.items():
                    aggregated[key] = value / mean_weights[key].clamp_min(1e-12)
                for key, value in sum_stats.items():
                    aggregated[key] = value
                if "bd3lm_weighted_nll_sum" in aggregated:
                    aggregated["bd3lm_token_nll"] = aggregated["bd3lm_weighted_nll_sum"] / aggregated[
                        "num_masked"
                    ].clamp_min(1.0)
                return {
                    "loss": aggregated["loss"].detach(),
                    "masked_accuracy": aggregated["masked_accuracy"].detach(),
                    "num_masked": aggregated["num_masked"].detach(),
                    **{
                        key: value.detach()
                        for key, value in aggregated.items()
                        if key not in {"loss", "masked_accuracy", "num_masked"}
                    },
                }
            stats = self._loss_on_batch(
                model,
                batch,
                generator=generator,
            )
            backward(stats["loss"] * grad_scale)
            return {
                "loss": stats["loss"].detach(),
                "masked_accuracy": stats["masked_accuracy"].detach(),
                "num_masked": stats["num_masked"].detach(),
                **{k: v.detach() for k, v in stats.items() if k not in {"loss", "masked_accuracy", "num_masked"}},
            }
        if self._use_exact_vectorized_hybrid_all_block_path():
            batch = self.prepare_all_blocks_vectorized(tokens, generator=generator)
            if os.environ.get("BLOCK_DIFFUSION_DISABLE_PACKED_BOUNDARY_MAMBA_ALL_BLOCK") != "1":
                stats = self._loss_on_batch(
                    model,
                    batch,
                    generator=generator,
                )
                backward(stats["loss"] * grad_scale)
                return {
                    "loss": stats["loss"].detach(),
                    "masked_accuracy": stats["masked_accuracy"].detach(),
                    "num_masked": stats["num_masked"].detach(),
                    **{k: v.detach() for k, v in stats.items() if k not in {"loss", "masked_accuracy", "num_masked"}},
                }
            total_examples = batch.target_tokens.shape[0]
            chunk_size = max(1, int(self.config.hybrid_all_block_chunk_size))
            total_masked = self._loss_count_for_batch(batch)
            aggregated: dict[str, torch.Tensor] = {
                "loss": torch.zeros((), device=tokens.device),
                "masked_accuracy": torch.zeros((), device=tokens.device),
                "num_masked": total_masked.detach(),
            }
            mean_sums: dict[str, torch.Tensor] = {}
            mean_weights: dict[str, torch.Tensor] = {}

            for start in range(0, total_examples, chunk_size):
                chunk = self._slice_corrupted_batch(batch, start, min(start + chunk_size, total_examples))
                stats = self._loss_on_batch(
                    model,
                    chunk,
                    generator=generator,
                )
                chunk_weight = (stats["num_masked"] / total_masked).detach()
                backward(
                    stats["loss"] * chunk_weight * grad_scale,
                    is_last_internal_backward=(start + chunk_size >= total_examples),
                )

                aggregated["loss"] = aggregated["loss"] + stats["loss"].detach() * chunk_weight
                aggregated["masked_accuracy"] = (
                    aggregated["masked_accuracy"]
                    + stats["masked_accuracy"].detach() * stats["num_masked"].detach()
                )
                for key, value in stats.items():
                    if key in {"loss", "masked_accuracy", "num_masked"}:
                        continue
                    if key not in mean_sums:
                        mean_sums[key] = torch.zeros_like(value, device=value.device)
                        mean_weights[key] = torch.zeros((), device=value.device)
                    mean_sums[key] = mean_sums[key] + value.detach() * chunk_weight.to(value.device)
                    mean_weights[key] = mean_weights[key] + chunk_weight.to(value.device)

            aggregated["masked_accuracy"] = aggregated["masked_accuracy"] / total_masked
            for key, value in mean_sums.items():
                aggregated[key] = value / mean_weights[key].clamp_min(1e-12)
            return aggregated

        batches = self.prepare_all_blocks(tokens, generator=generator)
        prefix_caches: list[PrefixCache] | None = None
        if self._use_packed_hybrid_all_block_path():
            packed_cache = None
            if (
                not self._packed_prefix_build_requires_grad()
                and self._use_direct_packed_all_block_prefix()
                and os.environ.get("BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX") != "1"
            ):
                with torch.no_grad():
                    packed_cache = raw_model.build_packed_all_block_prefix_cache_v0(tokens)
            if packed_cache is None:
                prefix_caches = raw_model.build_all_block_prefix_caches_v0(
                    tokens,
                    detach_cache=not self._packed_prefix_build_requires_grad(),
                )
            packed_block_chunk = int(os.environ.get("BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK", "0") or "0")
            if packed_block_chunk <= 0:
                packed_block_chunk = num_blocks = len(batches)
            else:
                num_blocks = len(batches)
            total_masked = torch.stack([self._loss_count_for_batch(batch) for batch in batches]).sum().clamp_min(1.0)
            if packed_block_chunk >= num_blocks:
                if packed_cache is None:
                    assert prefix_caches is not None
                    packed_cache = raw_model.pack_all_block_prefix_caches_v0(prefix_caches)
                stats = self._loss_on_packed_prefix_cached_all_blocks_lite(
                    model,
                    batches,
                    packed_cache=packed_cache,
                    generator=generator,
                )
                backward(stats["loss"] * grad_scale)
                return {
                    "loss": stats["loss"].detach(),
                    "masked_accuracy": stats["masked_accuracy"].detach(),
                    "num_masked": stats["num_masked"].detach(),
                    **{k: v.detach() for k, v in stats.items() if k not in {"loss", "masked_accuracy", "num_masked"}},
                }
            aggregated: dict[str, torch.Tensor] = {
                "loss": torch.zeros((), device=tokens.device),
                "masked_accuracy": torch.zeros((), device=tokens.device),
                "num_masked": total_masked.detach(),
            }
            mean_sums: dict[str, torch.Tensor] = {}
            mean_weights: dict[str, torch.Tensor] = {}
            batch_size = batches[0].target_tokens.shape[0]
            for block_start in range(0, num_blocks, packed_block_chunk):
                block_end = min(block_start + packed_block_chunk, num_blocks)
                example_start = block_start * batch_size
                example_end = block_end * batch_size
                chunk_batches = batches[block_start:block_end]
                if packed_cache is None:
                    assert prefix_caches is not None
                    chunk_cache = raw_model.pack_all_block_prefix_caches_v0(prefix_caches[block_start:block_end])
                else:
                    chunk_cache = self._slice_packed_prefix_cache(packed_cache, example_start, example_end)
                stats = self._loss_on_packed_prefix_cached_all_blocks_lite(
                    model,
                    chunk_batches,
                    packed_cache=chunk_cache,
                    generator=generator,
                )
                block_weight = torch.full_like(stats["loss"], float(block_end - block_start) / float(num_blocks))
                backward(
                    stats["loss"] * block_weight * grad_scale,
                    is_last_internal_backward=(block_end >= num_blocks),
                )
                aggregated["loss"] = aggregated["loss"] + stats["loss"].detach() * block_weight.detach()
                aggregated["masked_accuracy"] = (
                    aggregated["masked_accuracy"]
                    + stats["masked_accuracy"].detach() * stats["num_masked"].detach()
                )
                for key, value in stats.items():
                    if key in {"loss", "masked_accuracy", "num_masked"}:
                        continue
                    if key not in mean_sums:
                        mean_sums[key] = torch.zeros_like(value, device=value.device)
                        mean_weights[key] = torch.zeros((), device=value.device)
                    mean_sums[key] = mean_sums[key] + value.detach() * block_weight.to(value.device)
                    mean_weights[key] = mean_weights[key] + block_weight.to(value.device)
                del stats, chunk_cache, chunk_batches
            aggregated["masked_accuracy"] = aggregated["masked_accuracy"] / total_masked
            for key, value in mean_sums.items():
                aggregated[key] = value / mean_weights[key].clamp_min(1e-12)
            return {
                "loss": aggregated["loss"].detach(),
                "masked_accuracy": aggregated["masked_accuracy"].detach(),
                "num_masked": aggregated["num_masked"].detach(),
                **{k: v.detach() for k, v in aggregated.items() if k not in {"loss", "masked_accuracy", "num_masked"}},
            }
        if self._uses_shared_hybrid_prefix_caches():
            prefix_caches = raw_model.build_all_block_prefix_caches_v0(
                tokens,
                detach_cache=not self._packed_prefix_build_requires_grad(),
            )
        num_blocks = len(batches)
        total_masked = torch.stack([self._loss_count_for_batch(batch) for batch in batches]).sum().clamp_min(1.0)
        aggregated: dict[str, torch.Tensor] = {
            "loss": torch.zeros((), device=tokens.device),
            "masked_accuracy": torch.zeros((), device=tokens.device),
            "num_masked": total_masked.detach(),
        }
        mean_keys = (
            "stability_loss",
            "stability_accuracy",
            "prefix_invariance_loss",
        )
        mean_sums: dict[str, torch.Tensor] = {}
        mean_counts: dict[str, int] = {}

        for block_index, batch in enumerate(batches):
            stats = self._loss_on_batch(
                model,
                batch,
                generator=generator,
                prefix_cache=None if prefix_caches is None else prefix_caches[block_index],
            )
            if self.config.variant in ATTENTION_BASELINE_VARIANTS:
                block_weight = stats["num_masked"] / total_masked
            else:
                block_weight = torch.full_like(stats["loss"], 1.0 / float(num_blocks))
            scaled_block_loss = stats["loss"] * block_weight * grad_scale
            backward(scaled_block_loss, is_last_internal_backward=(block_index + 1 >= num_blocks))

            aggregated["loss"] = aggregated["loss"] + stats["loss"].detach() * block_weight.detach()
            aggregated["masked_accuracy"] = (
                aggregated["masked_accuracy"]
                + stats["masked_accuracy"].detach() * stats["num_masked"].detach()
            )

            for key in mean_keys:
                if key not in stats:
                    continue
                if key not in mean_sums:
                    mean_sums[key] = torch.zeros_like(stats[key], device=stats[key].device)
                    mean_counts[key] = 0
                mean_sums[key] = mean_sums[key] + stats[key].detach()
                mean_counts[key] += 1

        aggregated["masked_accuracy"] = aggregated["masked_accuracy"] / total_masked
        for key, value in mean_sums.items():
            aggregated[key] = value / float(mean_counts[key])
        return aggregated

    def _use_packed_hybrid_all_block_path(self) -> bool:
        return (
            self.config.all_block_objective
            and self.config.hybrid_all_block_prefix_cache_training_v0
            and self.config.variant in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS
        )

    def _use_exact_vectorized_hybrid_all_block_path(self) -> bool:
        return (
            self.config.all_block_objective
            and self.config.hybrid_all_block_prefix_cache_training_v0
            and (
                self.config.variant in {"diffumamba_h", "diffumamba_h_partial_bwd"}
            )
        )

    def _uses_shared_hybrid_prefix_caches(self) -> bool:
        return (
            self.config.all_block_objective
            and self.config.hybrid_all_block_prefix_cache_training_v0
            and self.config.variant in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS
        )

    def _packed_prefix_build_requires_grad(self) -> bool:
        return self.config.variant == "diffumamba_h_partial_bwd"

    def _use_direct_packed_all_block_prefix(self) -> bool:
        return False

    def _chunked_masked_lm_stats_by_block(
        self,
        model: BlockDiffusionDenoiser,
        block_hidden: torch.Tensor,
        target_tokens: torch.Tensor,
        masked_positions: torch.Tensor,
        *,
        example_block_ids: torch.Tensor,
        num_blocks: int,
        token_loss_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute masked LM loss and accuracy in chunks without full-logits residency."""
        if block_hidden.shape[:2] != target_tokens.shape:
            raise ValueError("block_hidden and target_tokens must agree on batch and sequence dimensions")
        if target_tokens.shape != masked_positions.shape:
            raise ValueError("target_tokens and masked_positions must have the same shape")
        if token_loss_weights is not None and token_loss_weights.shape != target_tokens.shape:
            raise ValueError("token_loss_weights and target_tokens must have the same shape")

        chunk_rows = int(os.environ.get("BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS", "4096"))
        chunk_rows = max(1, chunk_rows)
        num_examples, block_len = target_tokens.shape
        flat_mask = masked_positions.reshape(-1).bool()
        masked_idx = flat_mask.nonzero(as_tuple=False).flatten()
        counts_by_example = masked_positions.sum(dim=1).to(dtype=torch.float32)
        masked_counts = block_hidden.new_zeros(num_blocks, dtype=torch.float32)
        masked_counts = masked_counts.scatter_add(
            0,
            example_block_ids.to(device=block_hidden.device, dtype=torch.long),
            counts_by_example,
        )
        if masked_idx.numel() == 0:
            zero = block_hidden.sum() * 0.0
            return {
                "mean_loss": zero,
                "loss_sum": zero,
                "weighted_loss_sum": zero,
                "per_block_loss": block_hidden.new_zeros(num_blocks, dtype=torch.float32),
                "per_block_accuracy": block_hidden.new_zeros(num_blocks, dtype=torch.float32),
                "masked_counts": masked_counts,
                "accuracy": masked_counts.sum() * 0.0,
            }

        raw_model = _unwrap_model(model)
        flat_hidden = block_hidden.reshape(num_examples * block_len, block_hidden.shape[-1])
        flat_targets = target_tokens.reshape(-1)
        row_ids = torch.div(masked_idx, block_len, rounding_mode="floor")
        lm_head_weight = _lm_head_weight(raw_model)
        use_tiled_ce = use_tiled_linear_ce_default() and lm_head_weight is not None
        loss_chunks: list[torch.Tensor] = []
        weighted_loss_chunks: list[torch.Tensor] = []
        block_id_chunks: list[torch.Tensor] = []
        correct_chunks: list[torch.Tensor] = []
        flat_weights = None if token_loss_weights is None else token_loss_weights.reshape(-1)
        for start in range(0, int(masked_idx.numel()), chunk_rows):
            idx = masked_idx[start : start + chunk_rows]
            hidden_chunk = flat_hidden.index_select(0, idx)
            targets = flat_targets.index_select(0, idx)
            if use_tiled_ce:
                if hidden_chunk.device != lm_head_weight.device:
                    hidden_chunk = hidden_chunk.to(device=lm_head_weight.device, non_blocking=True)
                    targets = targets.to(device=lm_head_weight.device, non_blocking=True)
                losses = tiled_linear_cross_entropy(
                    hidden_chunk,
                    lm_head_weight,
                    targets,
                    reduction="none",
                )
                with torch.no_grad():
                    predictions = tiled_linear_argmax(hidden_chunk, lm_head_weight)
            else:
                logits = raw_model.project_logits(hidden_chunk)
                losses = F.cross_entropy(logits, targets, reduction="none")
                with torch.no_grad():
                    predictions = logits.argmax(dim=-1)
            losses = losses.to(device=block_hidden.device)
            loss_chunks.append(losses)
            if flat_weights is None:
                weighted_loss_chunks.append(losses)
            else:
                weighted_loss_chunks.append(
                    losses * flat_weights.index_select(0, idx).to(device=losses.device, dtype=losses.dtype)
                )
            block_id_chunks.append(example_block_ids.index_select(0, row_ids[start : start + chunk_rows]))
            with torch.no_grad():
                correct_chunks.append(
                    (predictions.to(device=block_hidden.device) == targets.to(device=block_hidden.device)).to(
                        dtype=torch.float32
                    )
                )

        flat_losses = torch.cat(loss_chunks, dim=0)
        flat_weighted_losses = torch.cat(weighted_loss_chunks, dim=0)
        flat_block_ids = torch.cat(block_id_chunks, dim=0).to(device=block_hidden.device, dtype=torch.long)
        loss_sums = block_hidden.new_zeros(num_blocks, dtype=flat_losses.dtype)
        loss_sums = loss_sums.scatter_add(0, flat_block_ids, flat_losses)
        per_block_loss = loss_sums / masked_counts.to(dtype=flat_losses.dtype).clamp_min(1.0)

        correct = torch.cat(correct_chunks, dim=0).to(device=block_hidden.device)
        acc_sums = block_hidden.new_zeros(num_blocks, dtype=torch.float32)
        acc_sums = acc_sums.scatter_add(0, flat_block_ids, correct)
        per_block_accuracy = acc_sums / masked_counts.clamp_min(1.0)
        return {
            "mean_loss": per_block_loss.mean(),
            "loss_sum": flat_losses.sum(),
            "weighted_loss_sum": flat_weighted_losses.sum(),
            "per_block_loss": per_block_loss,
            "per_block_accuracy": per_block_accuracy,
            "masked_counts": masked_counts,
            "accuracy": correct.mean(),
        }

    def _loss_on_packed_prefix_cached_all_blocks_lite(
        self,
        model: BlockDiffusionDenoiser,
        batches: list[CorruptedBatch],
        *,
        prefix_caches: list[PrefixCache] | None = None,
        packed_cache: PackedPrefixCache | None = None,
        generator: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        """Optimized all-block loss for cached BDLM Mamba-H prefix states."""
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "packed prefix-cached all-block loss is only implemented for "
                "ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        if not batches:
            raise RuntimeError("cannot compute packed all-block loss for an empty batch list")
        raw_model = _unwrap_model(model)

        batch_size = batches[0].target_tokens.shape[0]
        num_blocks = len(batches)
        if packed_cache is None:
            if prefix_caches is None:
                raise RuntimeError("packed all-block loss requires prefix_caches or packed_cache")
            packed_cache = raw_model.pack_all_block_prefix_caches_v0(prefix_caches)
        noisy_tokens = torch.cat([batch.noisy_tokens for batch in batches], dim=0)
        target_tokens = torch.cat([batch.target_tokens for batch in batches], dim=0)
        masked_positions = torch.cat([batch.masked_positions for batch in batches], dim=0)
        timesteps = torch.cat([batch.timesteps for batch in batches], dim=0)
        token_loss_weights = None
        loss_denominator = None
        if self._uses_bd3lm_objective():
            token_loss_weights = torch.cat(
                [
                    torch.ones_like(batch.target_tokens, dtype=torch.float32)
                    if self._token_loss_weights(batch) is None
                    else self._token_loss_weights(batch)
                    for batch in batches
                ],
                dim=0,
            )
            loss_token_mask = torch.cat([self._loss_token_mask(batch) for batch in batches], dim=0)
            masked_positions = masked_positions & loss_token_mask
            loss_denominator = loss_token_mask.sum().to(dtype=torch.float32)

        outputs = raw_model.denoise_block_outputs_with_packed_cache(
            packed_cache,
            noisy_tokens,
            timesteps,
            project_logits=False,
        )
        block_hidden = outputs["block_hidden"]

        example_block_ids = torch.arange(num_blocks, device=target_tokens.device).repeat_interleave(batch_size)
        lm_stats = self._chunked_masked_lm_stats_by_block(
            model,
            block_hidden,
            target_tokens,
            masked_positions,
            example_block_ids=example_block_ids,
            num_blocks=num_blocks,
            token_loss_weights=token_loss_weights,
        )
        masked_counts = lm_stats["masked_counts"]
        token_weighted_loss = (
            lm_stats["per_block_loss"] * masked_counts.to(dtype=lm_stats["per_block_loss"].dtype)
        ).sum() / masked_counts.to(dtype=lm_stats["per_block_loss"].dtype).sum().clamp_min(1.0)
        if self._uses_bd3lm_objective():
            assert loss_denominator is not None
            loss = lm_stats["weighted_loss_sum"] / loss_denominator.to(
                dtype=lm_stats["weighted_loss_sum"].dtype
            ).clamp_min(1.0)
        else:
            loss = lm_stats["mean_loss"]
        loss = loss + raw_model.packed_prefix_training_grad_anchor()
        total_masked = (
            loss_denominator.to(device=masked_counts.device, dtype=torch.float32)
            if loss_denominator is not None
            else masked_counts.sum().clamp_min(1.0)
        )

        stats = {
            "loss": loss,
            "masked_accuracy": lm_stats["accuracy"].detach(),
            "num_masked": total_masked.detach(),
            "token_weighted_lm_loss": token_weighted_loss.detach(),
            "block_mean_lm_loss": lm_stats["mean_loss"].detach(),
        }
        if self._uses_bd3lm_objective():
            stats["bd3lm_token_nll"] = loss.detach()
            stats["bd3lm_token_count"] = total_masked.detach()
            stats["bd3lm_weighted_nll_sum"] = lm_stats["weighted_loss_sum"].detach()

        return stats

        return stats

    def _loss_on_batch(
        self,
        model: BlockDiffusionDenoiser,
        batch: CorruptedBatch,
        *,
        generator: torch.Generator | None = None,
        prefix_cache: PrefixCache | None = None,
    ) -> dict[str, torch.Tensor]:
        """Dispatch loss computation for one prepared full-sequence or BDLM batch."""
        raw_model = _unwrap_model(model)
        collect_prefix_states = self.config.prefix_invariance_loss_weight > 0.0 and batch.context_tokens.shape[1] > 0
        if prefix_cache is not None and collect_prefix_states:
            raise RuntimeError("collect_prefix_states is not implemented for cached all-block training")
        if batch.full_sequence_mode:
            if self.config.variant not in ATTENTION_BASELINE_VARIANTS:
                raise RuntimeError("full-sequence all-block batches are only implemented for attention baseline variants")
            full_sequence_timesteps = (
                batch.timesteps
                if self.config.baseline_all_block_timestep_conditioning
                else None
            )
            logits = None
            stability_logits = None
            default_row_chunk = "8" if self.config.block_size < batch.target_tokens.shape[1] else "0"
            row_chunk_value = os.environ.get("BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK", default_row_chunk)
            if row_chunk_value is None or row_chunk_value.strip().lower() == "auto":
                row_chunk_value = default_row_chunk
            row_chunk = int(row_chunk_value or "0")
            if row_chunk > 0 and batch.target_tokens.shape[0] > row_chunk:
                hidden_chunks: list[torch.Tensor] = []
                for start in range(0, batch.target_tokens.shape[0], row_chunk):
                    end = min(batch.target_tokens.shape[0], start + row_chunk)
                    outputs = raw_model.forward_block_diffusion_baseline_outputs(
                        batch.context_tokens[start:end],
                        batch.target_tokens[start:end],
                        None if full_sequence_timesteps is None else full_sequence_timesteps[start:end],
                        project_logits=False,
                    )
                    hidden_chunks.append(outputs["block_hidden"])
                block_hidden = torch.cat(hidden_chunks, dim=0)
            else:
                outputs = raw_model.forward_block_diffusion_baseline_outputs(
                    batch.context_tokens,
                    batch.target_tokens,
                    full_sequence_timesteps,
                    project_logits=False,
                )
                block_hidden = outputs["block_hidden"]
        elif batch.context_lengths is not None:
            if self.config.variant in ATTENTION_BASELINE_VARIANTS:
                logits = None
                stability_logits = None
                row_chunk = int(
                    os.environ.get(
                        "BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK",
                        os.environ.get("BLOCK_DIFFUSION_ATTENTION_PACKED_BATCH_CHUNK", "64"),
                    )
                    or "0"
                )
                if row_chunk > 0 and batch.noisy_tokens.shape[0] > row_chunk:
                    hidden_chunks: list[torch.Tensor] = []
                    for start in range(0, batch.noisy_tokens.shape[0], row_chunk):
                        end = min(batch.noisy_tokens.shape[0], start + row_chunk)
                        context_lengths = batch.context_lengths[start:end]
                        max_context_len = int(context_lengths.max().item()) if context_lengths.numel() else 0
                        outputs = raw_model.forward_outputs_padded_contexts(
                            batch.context_tokens[start:end, :max_context_len],
                            batch.noisy_tokens[start:end],
                            batch.timesteps[start:end],
                            context_lengths=context_lengths,
                            project_logits=False,
                        )
                        hidden_chunks.append(outputs["block_hidden"])
                    block_hidden = torch.cat(hidden_chunks, dim=0)
                else:
                    outputs = raw_model.forward_outputs_padded_contexts(
                        batch.context_tokens,
                        batch.noisy_tokens,
                        batch.timesteps,
                        context_lengths=batch.context_lengths,
                        project_logits=False,
                    )
                    block_hidden = outputs["block_hidden"]
            elif self.config.variant in {"diffumamba_h", "diffumamba_h_partial_bwd"}:
                outputs = raw_model.forward_outputs_padded_contexts_exact_hybrid(
                    batch.context_tokens,
                    batch.noisy_tokens,
                    batch.timesteps,
                    context_lengths=batch.context_lengths,
                    target_tokens=batch.target_tokens,
                    project_logits=False,
                )
                logits = None
                stability_logits = None
                block_hidden = outputs["block_hidden"]
            else:
                raise RuntimeError(
                    "vectorized padded all-block batches are currently only implemented for the baseline "
                    "and DiffuMamba-H variants"
                )
        elif prefix_cache is not None:
            outputs = raw_model.denoise_block_outputs_with_cache(
                prefix_cache,
                batch.noisy_tokens,
                batch.timesteps,
                project_logits=False,
            )
            logits = None
            stability_logits = None
            block_hidden = outputs["block_hidden"]
        else:
            outputs = raw_model.forward_outputs(
                batch.context_tokens,
                batch.noisy_tokens,
                batch.timesteps,
                collect_prefix_states=collect_prefix_states,
                project_logits=False,
            )
            logits = None
            stability_logits = None
            block_hidden = outputs["block_hidden"]
        bd3lm_objective = self._uses_bd3lm_objective()
        loss_token_mask = self._loss_token_mask(batch)
        masked_for_loss = batch.masked_positions & loss_token_mask
        token_loss_weights = self._token_loss_weights(batch) if bd3lm_objective else None
        bd3lm_loss_denominator = self._bd3lm_loss_denominator(batch) if bd3lm_objective else None
        lm_stats = None
        lm_token_weighted_loss = None
        lm_block_mean_loss = None
        if logits is None:
            if block_hidden is None:
                raise RuntimeError("chunked LM-head loss requires block_hidden")
            if batch.context_lengths is None:
                example_block_ids = torch.zeros(
                    batch.target_tokens.shape[0],
                    dtype=torch.long,
                    device=batch.target_tokens.device,
                )
                num_blocks = 1
            else:
                example_block_ids = torch.div(
                    batch.context_lengths.to(device=batch.target_tokens.device, dtype=torch.long),
                    self.config.block_size,
                    rounding_mode="floor",
                )
                num_blocks = int(example_block_ids.max().item()) + 1 if example_block_ids.numel() else 0
            lm_stats = self._chunked_masked_lm_stats_by_block(
                model,
                block_hidden,
                batch.target_tokens,
                masked_for_loss,
                example_block_ids=example_block_ids,
                num_blocks=num_blocks,
                token_loss_weights=token_loss_weights,
            )
            masked_counts = lm_stats["masked_counts"].to(dtype=lm_stats["per_block_loss"].dtype)
            lm_token_weighted_loss = (
                lm_stats["per_block_loss"] * masked_counts
            ).sum() / masked_counts.sum().clamp_min(1.0)
            lm_block_mean_loss = lm_stats["mean_loss"]
            if bd3lm_objective:
                assert bd3lm_loss_denominator is not None
                loss = lm_stats["weighted_loss_sum"] / bd3lm_loss_denominator.to(
                    device=lm_stats["weighted_loss_sum"].device,
                    dtype=lm_stats["weighted_loss_sum"].dtype,
                ).clamp_min(1.0)
            elif (
                self.config.all_block_objective
                and self.config.hybrid_all_block_prefix_cache_training_v0
                and self.config.variant in {"diffumamba_h", "diffumamba_h_partial_bwd"}
            ):
                # Match the packed prefix-cache all-block objective: each block
                # contributes equally after averaging over its masked positions.
                loss = lm_block_mean_loss
            else:
                loss = lm_token_weighted_loss
        else:
            flat_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch.target_tokens.reshape(-1),
                reduction="none",
            ).view_as(batch.target_tokens)
            if bd3lm_objective:
                assert bd3lm_loss_denominator is not None
                weights = (
                    torch.ones_like(flat_loss, dtype=flat_loss.dtype)
                    if token_loss_weights is None
                    else token_loss_weights.to(device=flat_loss.device, dtype=flat_loss.dtype)
                )
                loss = (flat_loss * weights * masked_for_loss.to(dtype=flat_loss.dtype)).sum() / (
                    bd3lm_loss_denominator.to(device=flat_loss.device, dtype=flat_loss.dtype)
                ).clamp_min(1.0)
            else:
                masked_loss = flat_loss[masked_for_loss]
                loss = masked_loss.mean()
        stability_loss = None
        stability_accuracy = None
        prefix_invariance_loss = None
        if stability_logits is not None:
            stable_targets = (~batch.masked_positions).to(stability_logits.dtype)
            stability_loss = F.binary_cross_entropy_with_logits(stability_logits, stable_targets)
            loss = loss + self.config.active_state_loss_weight * stability_loss
        if collect_prefix_states:
            assert "prefix_trace" in outputs
            next_timesteps = (batch.timesteps - 1).clamp_min(0)
            with torch.no_grad():
                teacher_outputs = raw_model.forward_outputs(
                    batch.context_tokens,
                    batch.noisy_tokens,
                    next_timesteps,
                    collect_prefix_states=True,
                )
            current_prefix = outputs["prefix_trace"].final_context
            teacher_prefix = teacher_outputs["prefix_trace"].final_context.detach()
            prefix_invariance_loss = F.mse_loss(current_prefix, teacher_prefix)
            loss = loss + self.config.prefix_invariance_loss_weight * prefix_invariance_loss
        with torch.no_grad():
            if lm_stats is not None:
                token_accuracy = lm_stats["accuracy"]
            else:
                accuracy_positions = masked_for_loss
                if accuracy_positions.any():
                    token_accuracy = (logits.argmax(dim=-1) == batch.target_tokens)[accuracy_positions].float().mean()
                else:
                    token_accuracy = flat_loss.new_zeros(())
            if stability_logits is not None:
                stability_predictions = stability_logits >= 0
                stability_accuracy = (stability_predictions == (stable_targets > 0.5)).float().mean()
        loss_count = (
            bd3lm_loss_denominator.to(device=loss.device, dtype=torch.float32)
            if bd3lm_objective and bd3lm_loss_denominator is not None
            else masked_for_loss.sum().float()
        )
        stats = {
            "loss": loss,
            "masked_accuracy": token_accuracy,
            "num_masked": loss_count,
            "num_corrupted": masked_for_loss.sum().float(),
        }
        if lm_token_weighted_loss is not None and lm_block_mean_loss is not None:
            stats["token_weighted_lm_loss"] = lm_token_weighted_loss.detach()
            stats["block_mean_lm_loss"] = lm_block_mean_loss.detach()
        if bd3lm_objective:
            stats["bd3lm_token_nll"] = loss.detach()
            stats["bd3lm_token_count"] = loss_count.detach()
            if lm_stats is not None:
                stats["bd3lm_weighted_nll_sum"] = lm_stats["weighted_loss_sum"].detach()
            else:
                stats["bd3lm_weighted_nll_sum"] = (loss.detach() * loss_count.detach()).detach()
        if stability_loss is not None and stability_accuracy is not None:
            stats["stability_loss"] = stability_loss.detach()
            stats["stability_accuracy"] = stability_accuracy.detach()
        if prefix_invariance_loss is not None:
            stats["prefix_invariance_loss"] = prefix_invariance_loss.detach()
        return stats

    def loss(
        self,
        model: BlockDiffusionDenoiser,
        tokens: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Public training loss entrypoint used by the trainer."""
        raw_model = _unwrap_model(model)
        if not self.config.all_block_objective:
            batch = self.prepare_batch(tokens, generator=generator)
            return self._loss_on_batch(
                model,
                batch,
                generator=generator,
            )

        if self.config.variant in ATTENTION_BASELINE_VARIANTS:
            batch = self.prepare_all_blocks_reference_baseline(tokens, generator=generator)
            return self._loss_on_batch(
                model,
                batch,
                generator=generator,
            )
        if self._use_exact_vectorized_hybrid_all_block_path():
            batch = self.prepare_all_blocks_vectorized(tokens, generator=generator)
            return self._loss_on_batch(
                model,
                batch,
                generator=generator,
            )

        batches = self.prepare_all_blocks(tokens, generator=generator)
        prefix_caches: list[PrefixCache] | None = None
        if self._use_packed_hybrid_all_block_path():
            packed_cache = None
            if (
                self._use_direct_packed_all_block_prefix()
                and os.environ.get("BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX") != "1"
            ):
                with torch.no_grad():
                    packed_cache = raw_model.build_packed_all_block_prefix_cache_v0(tokens)
            if packed_cache is None:
                with torch.no_grad():
                    prefix_caches = raw_model.build_all_block_prefix_caches_v0(tokens)
            return self._loss_on_packed_prefix_cached_all_blocks_lite(
                model,
                batches,
                prefix_caches=prefix_caches,
                packed_cache=packed_cache,
                generator=generator,
            )
        per_block_stats = [
            self._loss_on_batch(
                model,
                batch,
                generator=generator,
                prefix_cache=None if prefix_caches is None else prefix_caches[block_index],
            )
            for block_index, batch in enumerate(batches)
        ]
        total_masked = torch.stack([stats["num_masked"] for stats in per_block_stats]).sum()
        if self.config.variant in ATTENTION_BASELINE_VARIANTS:
            total_loss = (
                torch.stack([stats["loss"] * stats["num_masked"] for stats in per_block_stats]).sum()
                / total_masked.clamp_min(1.0)
            )
        else:
            total_loss = torch.stack([stats["loss"] for stats in per_block_stats]).mean()
        masked_accuracy = (
            torch.stack([stats["masked_accuracy"] * stats["num_masked"] for stats in per_block_stats]).sum()
            / total_masked.clamp_min(1.0)
        )
        aggregated = {
            "loss": total_loss,
            "masked_accuracy": masked_accuracy.detach(),
            "num_masked": total_masked.detach(),
        }
        for key in (
            "stability_loss",
            "stability_accuracy",
            "prefix_invariance_loss",
        ):
            present = [stats[key] for stats in per_block_stats if key in stats]
            if present:
                aggregated[key] = torch.stack(present).mean()
        return aggregated

    @torch.no_grad()
    def sample_block(
        self,
        model: BlockDiffusionDenoiser,
        *,
        context_tokens: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample one block by iterative masked denoising without a prefix cache."""
        device = context_tokens.device
        batch = context_tokens.shape[0]
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        timestep_tensors, remask_probs = self._reverse_step_tensors(batch=batch, device=device)
        for step_index, step in enumerate(reversed(range(self.config.diffusion_steps))):
            t = timestep_tensors[step_index]
            sampled = self._sample_logits(
                model(context_tokens, current, t),
                temperature=temperature,
                top_k=top_k,
                output_shape=(batch, self.config.block_size),
                generator=generator,
            )
            if step == 0:
                current = sampled
                continue
            current = self._remask_sampled(sampled, remask_prob=remask_probs[step_index], generator=generator)
        return current

    @torch.no_grad()
    def sample_block_with_cache(
        self,
        model: BlockDiffusionDenoiser,
        *,
        prefix_cache,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        denoise_fn=None,
    ) -> torch.Tensor:
        """Sample one block by iterative denoising from a reusable prefix cache."""
        batch = prefix_cache.batch_size
        device = next(model.parameters()).device
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        timestep_tensors, remask_probs = self._reverse_step_tensors(batch=batch, device=device)
        for step_index, step in enumerate(reversed(range(self.config.diffusion_steps))):
            t = timestep_tensors[step_index]
            if denoise_fn is None:
                logits = model.denoise_block_with_cache(prefix_cache, current, t)
            else:
                logits = denoise_fn(prefix_cache, current, t)
            sampled = self._sample_logits(
                logits,
                temperature=temperature,
                top_k=top_k,
                output_shape=(batch, self.config.block_size),
                generator=generator,
            )
            if step == 0:
                current = sampled
                continue
            current = self._remask_sampled(sampled, remask_prob=remask_probs[step_index], generator=generator)
        return current

    @torch.no_grad()
    def sample_block_with_cache_cuda_graph(
        self,
        model: BlockDiffusionDenoiser,
        *,
        prefix_cache,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample one block while replaying a fixed-shape cached-denoise graph.

        The prefix cache is fixed within a reverse-diffusion block, so it is
        safe to capture the cached denoiser for that block. A new graph is
        captured after each prefix-cache append because the cache tensors change.
        """
        device = next(model.parameters()).device
        if device.type != "cuda":
            return self.sample_block_with_cache(
                model,
                prefix_cache=prefix_cache,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
        batch = prefix_cache.batch_size
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        timestep_tensors, remask_probs = self._reverse_step_tensors(batch=batch, device=device)
        static_noisy = torch.empty_like(current)
        static_timestep = torch.empty_like(timestep_tensors[0])
        static_noisy.copy_(current)
        static_timestep.copy_(timestep_tensors[0])
        graph = torch.cuda.CUDAGraph()
        logits = model.denoise_block_with_cache(prefix_cache, static_noisy, static_timestep)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph):
            logits = model.denoise_block_with_cache(prefix_cache, static_noisy, static_timestep)
        for step_index, step in enumerate(reversed(range(self.config.diffusion_steps))):
            static_noisy.copy_(current)
            static_timestep.copy_(timestep_tensors[step_index])
            graph.replay()
            step_logits = self._maybe_scale_logits(logits, temperature)
            if top_k is not None:
                top_values, _ = torch.topk(step_logits, k=min(top_k, step_logits.shape[-1]), dim=-1)
                cutoff = top_values[..., -1:].clone()
                step_logits = step_logits.masked_fill(step_logits < cutoff, float("-inf"))
            probs = step_logits.softmax(dim=-1)
            sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1, generator=generator)
            sampled = sampled.view(batch, self.config.block_size)
            if step == 0:
                current = sampled
                continue
            current = self._remask_sampled(sampled, remask_prob=remask_probs[step_index], generator=generator)
        return current

    def _allocate_static_packed_cache_from_prefix(
        self,
        prefix_cache: PrefixCache,
        *,
        max_context_len: int,
    ) -> PackedPrefixCache:
        if prefix_cache.position_offset != 0:
            raise RuntimeError("stable cached-denoise graph does not support slid prefix-cache position offsets")
        if max_context_len < prefix_cache.context_len:
            raise RuntimeError(
                f"static cache capacity {max_context_len} is smaller than prefix length {prefix_cache.context_len}"
            )
        context_lengths = torch.empty(
            prefix_cache.batch_size,
            dtype=torch.long,
            device=self._prefix_cache_device(prefix_cache),
        )
        layers: list[PackedPrefixLayerCache] = []
        for layer_cache in prefix_cache.layers:
            if layer_cache.mixer_kind == "attention":
                if layer_cache.attn_k is None or layer_cache.attn_v is None:
                    raise RuntimeError("missing attention prefix cache")
                batch, heads, _context_len, head_dim = layer_cache.attn_k.shape
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="attention",
                        attn_k=torch.zeros(
                            batch,
                            heads,
                            max_context_len,
                            head_dim,
                            dtype=layer_cache.attn_k.dtype,
                            device=layer_cache.attn_k.device,
                        ),
                        attn_v=torch.zeros(
                            batch,
                            heads,
                            max_context_len,
                            head_dim,
                            dtype=layer_cache.attn_v.dtype,
                            device=layer_cache.attn_v.device,
                        ),
                    )
                )
            elif layer_cache.mixer_kind == "mamba":
                if layer_cache.mamba_cache is None:
                    raise RuntimeError("missing Mamba prefix cache")
                if len(layer_cache.mamba_cache) != 3:
                    raise RuntimeError("stable cached-denoise graph currently supports native Mamba-2 cache states only")
                conv_state, ssm_state, _context_len = layer_cache.mamba_cache
                conv_cache_width = min(conv_state.shape[-1], max(1, self.config.mamba_d_conv - 1))
                conv_state_buffer = torch.empty(
                    conv_state.shape[0],
                    conv_cache_width,
                    conv_state.shape[1],
                    dtype=conv_state.dtype,
                    device=conv_state.device,
                ).transpose(1, 2)
                layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="mamba",
                        mamba_conv_state=conv_state_buffer,
                        mamba_ssm_state=torch.empty_like(ssm_state),
                    )
                )
            else:
                raise RuntimeError(
                    f"stable cached-denoise graph does not support prefix mixer kind {layer_cache.mixer_kind!r}"
                )
        packed_cache = PackedPrefixCache(
            batch_size=prefix_cache.batch_size,
            context_lengths=context_lengths,
            layers=layers,
        )
        self._copy_prefix_cache_to_static_packed_cache(packed_cache, prefix_cache)
        return packed_cache

    @staticmethod
    def _prefix_cache_device(prefix_cache: PrefixCache) -> torch.device:
        for layer_cache in prefix_cache.layers:
            if layer_cache.attn_k is not None:
                return layer_cache.attn_k.device
            if layer_cache.mamba_cache is not None:
                return layer_cache.mamba_cache[0].device
            if layer_cache.gdn_state is not None:
                return layer_cache.gdn_state.device
        return torch.device("cpu")

    def _copy_prefix_cache_to_static_packed_cache(
        self,
        static_cache: PackedPrefixCache,
        prefix_cache: PrefixCache,
    ) -> None:
        if prefix_cache.position_offset != 0:
            raise RuntimeError("stable cached-denoise graph does not support slid prefix-cache position offsets")
        static_cache.context_lengths.fill_(prefix_cache.context_len)
        for static_layer, layer_cache in zip(static_cache.layers, prefix_cache.layers, strict=True):
            if static_layer.mixer_kind != layer_cache.mixer_kind:
                raise RuntimeError(
                    f"static cache mixer kind {static_layer.mixer_kind!r} does not match "
                    f"prefix mixer kind {layer_cache.mixer_kind!r}"
                )
            if layer_cache.mixer_kind == "attention":
                if (
                    static_layer.attn_k is None
                    or static_layer.attn_v is None
                    or layer_cache.attn_k is None
                    or layer_cache.attn_v is None
                ):
                    raise RuntimeError("missing attention cache tensor")
                copy_len = min(prefix_cache.context_len, layer_cache.attn_k.shape[2], static_layer.attn_k.shape[2])
                if copy_len > 0:
                    static_layer.attn_k[:, :, :copy_len].copy_(layer_cache.attn_k[:, :, :copy_len])
                    static_layer.attn_v[:, :, :copy_len].copy_(layer_cache.attn_v[:, :, :copy_len])
            elif layer_cache.mixer_kind == "mamba":
                if (
                    static_layer.mamba_conv_state is None
                    or static_layer.mamba_ssm_state is None
                    or layer_cache.mamba_cache is None
                ):
                    raise RuntimeError("missing Mamba cache tensor")
                if len(layer_cache.mamba_cache) != 3:
                    raise RuntimeError("stable cached-denoise graph currently supports native Mamba-2 cache states only")
                conv_state, ssm_state, _context_len = layer_cache.mamba_cache
                static_layer.mamba_conv_state.copy_(conv_state[..., -static_layer.mamba_conv_state.shape[-1] :])
                static_layer.mamba_ssm_state.copy_(ssm_state)
            else:
                raise RuntimeError(
                    f"stable cached-denoise graph does not support prefix mixer kind {layer_cache.mixer_kind!r}"
                )

    @torch.no_grad()
    def sample_sequence_with_cache_stable_cuda_graph(
        self,
        model: BlockDiffusionDenoiser,
        *,
        num_blocks: int,
        prompt_tokens: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample with one fixed-shape cached-denoise graph reused across blocks.

        This path copies each block's dynamic prefix cache into stable padded
        buffers, then replays a single graph over `denoise_block_outputs_with_packed_cache`.
        It avoids per-block graph recapture for native Mamba-2 cache states. For
        hybrid rows, attention layers use padded K/V buffers with a dynamic
        context-length mask, so this is an opt-in benchmark path rather than the
        default fastest path for every sequence length.
        """
        context, context_len = self._allocate_generation_context(model, prompt_tokens, num_blocks=num_blocks)
        prefix_cache = self._initial_prefix_cache(model, context[:, :context_len])
        device = next(model.parameters()).device
        if device.type != "cuda":
            return self.sample_sequence_with_cache(
                model,
                num_blocks=num_blocks,
                prompt_tokens=prompt_tokens,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
        static_cache = self._allocate_static_packed_cache_from_prefix(
            prefix_cache,
            max_context_len=self.config.max_context_tokens,
        )
        batch = prefix_cache.batch_size
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        timestep_tensors, remask_probs = self._reverse_step_tensors(batch=batch, device=device)
        static_noisy = torch.empty_like(current)
        static_timestep = torch.empty_like(timestep_tensors[0])
        static_noisy.copy_(current)
        static_timestep.copy_(timestep_tensors[0])

        outputs = model.denoise_block_outputs_with_packed_cache(static_cache, static_noisy, static_timestep)
        logits = outputs["logits"]
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = model.denoise_block_outputs_with_packed_cache(static_cache, static_noisy, static_timestep)
            logits = outputs["logits"]

        for block_idx in range(num_blocks):
            self._copy_prefix_cache_to_static_packed_cache(static_cache, prefix_cache)
            current.fill_(self.config.mask_token_id)
            for step_index, step in enumerate(reversed(range(self.config.diffusion_steps))):
                static_noisy.copy_(current)
                static_timestep.copy_(timestep_tensors[step_index])
                graph.replay()
                step_logits = self._maybe_scale_logits(logits, temperature)
                if top_k is not None:
                    top_values, _ = torch.topk(step_logits, k=min(top_k, step_logits.shape[-1]), dim=-1)
                    cutoff = top_values[..., -1:].clone()
                    step_logits = step_logits.masked_fill(step_logits < cutoff, float("-inf"))
                probs = step_logits.softmax(dim=-1)
                sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1, generator=generator)
                sampled = sampled.view(batch, self.config.block_size)
                if step == 0:
                    current.copy_(sampled)
                    continue
                current.copy_(self._remask_sampled(sampled, remask_prob=remask_probs[step_index], generator=generator))
            block = current.clone()
            block_len = block.shape[1]
            context[:, context_len : context_len + block_len].copy_(block)
            context_len += block_len
            if block_idx + 1 == num_blocks:
                break
            prefix_cache = self._append_block_to_prefix_cache(
                model,
                prefix_cache=prefix_cache,
                context=context[:, :context_len],
                block=block,
            )
        return context[:, :context_len]

    @torch.no_grad()
    def sample_block_with_fast_dllm(
        self,
        model: BlockDiffusionDenoiser,
        *,
        context_tokens: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        confidence_threshold: float = 0.9,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Training-free confidence-aware parallel decoding.

        This implements the Fast-dLLM-style confidence freezing rule on the
        model's native block size. High-confidence positions are committed
        early and removed from later remasking steps.
        """
        device = context_tokens.device
        batch = context_tokens.shape[0]
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        active_mask = torch.ones_like(current, dtype=torch.bool)
        total_active_tokens = 0.0
        active_steps = 0.0

        for step in reversed(range(self.config.diffusion_steps)):
            t = torch.full((batch,), step, dtype=torch.long, device=device)
            logits = model(context_tokens, current, t) / max(temperature, 1e-5)
            if top_k is not None:
                top_values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
                cutoff = top_values[..., -1:].clone()
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = logits.softmax(dim=-1)
            sampled = torch.multinomial(
                probs.view(-1, probs.shape[-1]),
                num_samples=1,
                generator=generator,
            ).view(batch, self.config.block_size)

            next_block = torch.where(active_mask, sampled, current)
            total_active_tokens += float(active_mask.sum().item())
            active_steps += 1.0
            if step == 0:
                current = next_block
                break

            confidence = probs.max(dim=-1).values
            next_active = active_mask & (confidence < confidence_threshold)
            next_t = torch.full((batch,), step - 1, dtype=torch.float32, device=device)
            remask_prob = self.schedule.move_chance((next_t + 1.0) / float(self.config.diffusion_steps)).unsqueeze(-1)
            remask = torch.rand(sampled.shape, generator=generator, device=device) < remask_prob
            remask = remask & next_active
            current = torch.where(remask, torch.full_like(next_block, self.config.mask_token_id), next_block)
            active_mask = next_active
            if not active_mask.any():
                break

        stats = {
            "fast_dllm_active_steps": active_steps,
            "fast_dllm_avg_active_tokens": total_active_tokens / max(active_steps, 1.0),
            "fast_dllm_final_frozen_tokens": float((~active_mask).sum().item()),
        }
        return current, stats

    @torch.no_grad()
    def sample_block_with_fast_dllm_cache(
        self,
        model: BlockDiffusionDenoiser,
        *,
        prefix_cache,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        confidence_threshold: float = 0.9,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Fast-dLLM-style decoding on top of an exact prefix-cache path."""
        batch = prefix_cache.batch_size
        device = next(model.parameters()).device
        current = torch.full(
            (batch, self.config.block_size),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        active_mask = torch.ones_like(current, dtype=torch.bool)
        total_active_tokens = 0.0
        active_steps = 0.0

        for step in reversed(range(self.config.diffusion_steps)):
            t = torch.full((batch,), step, dtype=torch.long, device=device)
            logits = model.denoise_block_with_cache(prefix_cache, current, t) / max(temperature, 1e-5)
            if top_k is not None:
                top_values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
                cutoff = top_values[..., -1:].clone()
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = logits.softmax(dim=-1)
            sampled = torch.multinomial(
                probs.view(-1, probs.shape[-1]),
                num_samples=1,
                generator=generator,
            ).view(batch, self.config.block_size)

            next_block = torch.where(active_mask, sampled, current)
            total_active_tokens += float(active_mask.sum().item())
            active_steps += 1.0
            if step == 0:
                current = next_block
                break

            confidence = probs.max(dim=-1).values
            next_active = active_mask & (confidence < confidence_threshold)
            next_t = torch.full((batch,), step - 1, dtype=torch.float32, device=device)
            remask_prob = self.schedule.move_chance((next_t + 1.0) / float(self.config.diffusion_steps)).unsqueeze(-1)
            remask = torch.rand(sampled.shape, generator=generator, device=device) < remask_prob
            remask = remask & next_active
            current = torch.where(remask, torch.full_like(next_block, self.config.mask_token_id), next_block)
            active_mask = next_active
            if not active_mask.any():
                break

        stats = {
            "fast_dllm_active_steps": active_steps,
            "fast_dllm_avg_active_tokens": total_active_tokens / max(active_steps, 1.0),
            "fast_dllm_final_frozen_tokens": float((~active_mask).sum().item()),
        }
        return current, stats

    def _active_span(active_mask: torch.Tensor, *, halo: int) -> tuple[int, int] | None:
        """Return the union span of active positions across the batch."""
        active_positions = torch.nonzero(active_mask, as_tuple=False)
        if active_positions.numel() == 0:
            return None
        block_len = active_mask.shape[1]
        start = max(0, int(active_positions[:, 1].min().item()) - halo)
        end = min(block_len, int(active_positions[:, 1].max().item()) + halo + 1)
        return start, end

    @torch.no_grad()
    def sample_block_with_active_set(
        self,
        model: BlockDiffusionDenoiser,
        *,
        prefix_cache,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        confidence_threshold: float = 0.9,
        halo: int = 8,
        freeze_rule: str = "confidence",
        persistence_steps: int = 2,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Approximate block denoising with confidence-driven shrinking support.

        Frozen positions are left unchanged on later diffusion steps. The model
        recomputes only a contiguous active span plus a small halo.
        """
        batch = prefix_cache.batch_size
        device = next(model.parameters()).device
        block_len = self.config.block_size
        current = torch.full(
            (batch, block_len),
            self.config.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        active_mask = torch.ones_like(current, dtype=torch.bool)
        last_prediction = torch.full_like(current, self.config.mask_token_id)
        stable_counts = torch.zeros_like(current, dtype=torch.long)
        total_active_tokens = 0.0
        total_span_width = 0.0
        active_steps = 0

        for step in reversed(range(self.config.diffusion_steps)):
            if not active_mask.any():
                break
            span = self._active_span(active_mask, halo=halo)
            if span is None:
                break
            span_start, span_end = span
            t = torch.full((batch,), step, dtype=torch.long, device=device)
            if freeze_rule == "head":
                span_outputs = model.denoise_block_span_outputs_with_cache(
                    prefix_cache,
                    current,
                    t,
                    span_start=span_start,
                    span_end=span_end,
                )
                span_logits = span_outputs["logits"]
                stability_logits = span_outputs.get("stability_logits")
            else:
                span_logits = model.denoise_block_span_with_cache(
                    prefix_cache,
                    current,
                    t,
                    span_start=span_start,
                    span_end=span_end,
                )
                stability_logits = None
            span_logits = span_logits / max(temperature, 1e-5)
            if top_k is not None:
                top_values, _ = torch.topk(span_logits, k=min(top_k, span_logits.shape[-1]), dim=-1)
                cutoff = top_values[..., -1:].clone()
                span_logits = span_logits.masked_fill(span_logits < cutoff, float("-inf"))

            span_probs = span_logits.softmax(dim=-1)
            sampled = torch.multinomial(
                span_probs.view(-1, span_probs.shape[-1]),
                num_samples=1,
                generator=generator,
            ).view(batch, span_end - span_start)

            next_block = current.clone()
            span_active = active_mask[:, span_start:span_end]
            next_block[:, span_start:span_end] = torch.where(
                span_active,
                sampled,
                next_block[:, span_start:span_end],
            )

            total_active_tokens += float(active_mask.sum().item())
            total_span_width += float(span_end - span_start)
            active_steps += 1

            if step == 0:
                current = next_block
                active_mask.zero_()
                break

            if freeze_rule == "confidence":
                confidence = span_probs.max(dim=-1).values
                newly_frozen = span_active & (confidence >= confidence_threshold)
            elif freeze_rule == "persistence":
                prediction = span_probs.argmax(dim=-1)
                prev_prediction = last_prediction[:, span_start:span_end]
                prev_counts = stable_counts[:, span_start:span_end]
                next_counts = torch.where(
                    prediction == prev_prediction,
                    prev_counts + 1,
                    torch.ones_like(prev_counts),
                )
                last_prediction[:, span_start:span_end] = prediction
                stable_counts[:, span_start:span_end] = next_counts
                newly_frozen = span_active & (next_counts >= persistence_steps)
            elif freeze_rule == "head":
                if stability_logits is None:
                    raise RuntimeError("freeze_rule='head' requires stability logits from the model")
                stable_probability = stability_logits.sigmoid()
                newly_frozen = span_active & (stable_probability >= confidence_threshold)
            else:
                raise ValueError(f"unsupported freeze rule {freeze_rule!r}")
            next_active = active_mask.clone()
            next_active[:, span_start:span_end] = span_active & ~newly_frozen

            next_t = torch.full((batch,), step - 1, dtype=torch.float32, device=device)
            remask_prob = self.schedule.move_chance((next_t + 1.0) / float(self.config.diffusion_steps)).unsqueeze(-1)
            remask = torch.rand((batch, span_end - span_start), generator=generator, device=device) < remask_prob
            remask = remask & next_active[:, span_start:span_end]
            next_block[:, span_start:span_end] = torch.where(
                remask,
                torch.full_like(next_block[:, span_start:span_end], self.config.mask_token_id),
                next_block[:, span_start:span_end],
            )

            current = next_block
            active_mask = next_active

        stats = {
            "active_steps": active_steps,
            "avg_active_tokens": total_active_tokens / max(active_steps, 1),
            "avg_active_span_width": total_span_width / max(active_steps, 1),
            "final_frozen_tokens": float((~active_mask).sum().item()),
        }
        return current, stats

    @torch.no_grad()
    def sample_sequence(
        self,
        model: BlockDiffusionDenoiser,
        *,
        num_blocks: int,
        prompt_tokens: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate blocks sequentially by recomputing from the visible context."""
        if prompt_tokens is None:
            prompt_tokens = torch.empty(1, 0, dtype=torch.long, device=next(model.parameters()).device)
        total_len = prompt_tokens.shape[1] + num_blocks * self.config.block_size
        context = torch.empty(
            prompt_tokens.shape[0],
            total_len,
            dtype=prompt_tokens.dtype,
            device=prompt_tokens.device,
        )
        context_len = prompt_tokens.shape[1]
        if context_len > 0:
            context[:, :context_len].copy_(prompt_tokens)
        for block_idx in range(num_blocks):
            cropped_start = max(0, context_len - self.config.max_context_tokens)
            cropped = context[:, cropped_start:context_len]
            block = self.sample_block(
                model,
                context_tokens=cropped,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            block_len = block.shape[1]
            context[:, context_len : context_len + block_len].copy_(block)
            context_len += block_len
        return context[:, :context_len]

    def _initial_prefix_cache(self, model: BlockDiffusionDenoiser, context: torch.Tensor) -> PrefixCache:
        cropped_start = max(0, context.shape[1] - self.config.max_context_tokens)
        return model.prefill_prefix_cache(
            context[:, cropped_start:],
            position_offset=cropped_start,
            max_context_len=self.config.max_context_tokens,
        )

    def _allocate_generation_context(
        self,
        model: BlockDiffusionDenoiser,
        prompt_tokens: torch.Tensor | None,
        *,
        num_blocks: int,
    ) -> tuple[torch.Tensor, int]:
        if prompt_tokens is None:
            prompt_tokens = torch.empty(1, 0, dtype=torch.long, device=next(model.parameters()).device)
        total_len = prompt_tokens.shape[1] + num_blocks * self.config.block_size
        context = torch.empty(
            prompt_tokens.shape[0],
            total_len,
            dtype=prompt_tokens.dtype,
            device=prompt_tokens.device,
        )
        prompt_len = prompt_tokens.shape[1]
        if prompt_len > 0:
            context[:, :prompt_len].copy_(prompt_tokens)
        return context, prompt_len

    def _append_block_to_prefix_cache(
        self,
        model: BlockDiffusionDenoiser,
        *,
        prefix_cache: PrefixCache,
        context: torch.Tensor,
        block: torch.Tensor,
    ) -> PrefixCache:
        """Append a completed block to the native cache or rebuild when the window overflows."""
        if model.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            return self._initial_prefix_cache(model, context)
        if os.environ.get("BLOCK_DIFFUSION_REBUILD_PREFIX_CACHE_EACH_BLOCK", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return self._initial_prefix_cache(model, context)
        if prefix_cache.context_len + block.shape[1] <= self.config.max_context_tokens:
            return model.append_to_prefix_cache(prefix_cache, block)
        recurrent_overflow = os.environ.get("BLOCK_DIFFUSION_ALLOW_RECURRENT_CACHE_OVERFLOW", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        can_slide = model.config.position_encoding == "rope" and (
            all(layer_cache.mixer_kind == "attention" for layer_cache in prefix_cache.layers)
            or recurrent_overflow
        )
        if can_slide:
            return model.append_to_prefix_cache(
                prefix_cache,
                block,
                allow_sliding_window=True,
            )
        return self._initial_prefix_cache(model, context)

    @torch.no_grad()
    def sample_sequence_with_cache(
        self,
        model: BlockDiffusionDenoiser,
        *,
        num_blocks: int,
        prompt_tokens: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate blocks sequentially while maintaining the native BDLM prefix cache."""
        device = next(model.parameters()).device
        if device.type == "cuda" and os.environ.get("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return self.sample_sequence_with_cache_stable_cuda_graph(
                model,
                num_blocks=num_blocks,
                prompt_tokens=prompt_tokens,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
        context, context_len = self._allocate_generation_context(model, prompt_tokens, num_blocks=num_blocks)
        prefix_cache = self._initial_prefix_cache(model, context[:, :context_len])
        denoise_fn = None
        if os.environ.get("BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE", "0").lower() in {"1", "true", "yes", "on"}:
            compile_mode = os.environ.get("BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE_MODE", "reduce-overhead")

            def cached_denoise(cache, noisy_tokens: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
                return model.denoise_block_with_cache(cache, noisy_tokens, timesteps)

            denoise_fn = torch.compile(cached_denoise, mode=compile_mode, dynamic=False)
        use_block_cuda_graph = (
            os.environ.get("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH", "0").lower()
            in {"1", "true", "yes", "on"}
        )
        for block_idx in range(num_blocks):
            if use_block_cuda_graph and denoise_fn is None:
                block = self.sample_block_with_cache_cuda_graph(
                    model,
                    prefix_cache=prefix_cache,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
            else:
                block = self.sample_block_with_cache(
                    model,
                    prefix_cache=prefix_cache,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                    denoise_fn=denoise_fn,
                )
            block_len = block.shape[1]
            context[:, context_len : context_len + block_len].copy_(block)
            context_len += block_len
            if block_idx + 1 == num_blocks:
                break
            prefix_cache = self._append_block_to_prefix_cache(
                model,
                prefix_cache=prefix_cache,
                context=context[:, :context_len],
                block=block,
            )
        return context[:, :context_len]

    @torch.no_grad()
    def sample_sequence_with_fast_dllm(
        self,
        model: BlockDiffusionDenoiser,
        *,
        num_blocks: int,
        prompt_tokens: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        confidence_threshold: float = 0.9,
        use_prefix_cache: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        context, context_len = self._allocate_generation_context(model, prompt_tokens, num_blocks=num_blocks)
        aggregate = {
            "num_blocks": 0.0,
            "fast_dllm_active_steps": 0.0,
            "fast_dllm_avg_active_tokens": 0.0,
            "fast_dllm_final_frozen_tokens": 0.0,
        }
        prefix_cache = self._initial_prefix_cache(model, context[:, :context_len]) if use_prefix_cache else None
        for _ in range(num_blocks):
            cropped_start = max(0, context_len - self.config.max_context_tokens)
            cropped = context[:, cropped_start:context_len]
            if use_prefix_cache:
                if prefix_cache is None:
                    raise RuntimeError("missing prefix cache")
                block, block_stats = self.sample_block_with_fast_dllm_cache(
                    model,
                    prefix_cache=prefix_cache,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                    confidence_threshold=confidence_threshold,
                )
            else:
                block, block_stats = self.sample_block_with_fast_dllm(
                    model,
                    context_tokens=cropped,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                    confidence_threshold=confidence_threshold,
                )
            block_len = block.shape[1]
            context[:, context_len : context_len + block_len].copy_(block)
            context_len += block_len
            if use_prefix_cache:
                prefix_cache = self._append_block_to_prefix_cache(
                    model,
                    prefix_cache=prefix_cache,
                    context=context[:, :context_len],
                    block=block,
                )
            aggregate["num_blocks"] += 1.0
            aggregate["fast_dllm_active_steps"] += block_stats["fast_dllm_active_steps"]
            aggregate["fast_dllm_avg_active_tokens"] += block_stats["fast_dllm_avg_active_tokens"]
            aggregate["fast_dllm_final_frozen_tokens"] += block_stats["fast_dllm_final_frozen_tokens"]
        if aggregate["num_blocks"] > 0:
            aggregate["fast_dllm_active_steps"] /= aggregate["num_blocks"]
            aggregate["fast_dllm_avg_active_tokens"] /= aggregate["num_blocks"]
            aggregate["fast_dllm_final_frozen_tokens"] /= aggregate["num_blocks"]
        return context[:, :context_len], aggregate

    @torch.no_grad()
    def sample_sequence_with_active_set(
        self,
        model: BlockDiffusionDenoiser,
        *,
        num_blocks: int,
        prompt_tokens: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
        confidence_threshold: float = 0.9,
        halo: int = 8,
        freeze_rule: str = "confidence",
        persistence_steps: int = 2,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        context, context_len = self._allocate_generation_context(model, prompt_tokens, num_blocks=num_blocks)
        aggregate = {
            "num_blocks": 0.0,
            "avg_active_tokens": 0.0,
            "avg_active_span_width": 0.0,
            "active_steps": 0.0,
            "final_frozen_tokens": 0.0,
        }
        prefix_cache = self._initial_prefix_cache(model, context[:, :context_len])
        for _ in range(num_blocks):
            block, block_stats = self.sample_block_with_active_set(
                model,
                prefix_cache=prefix_cache,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
                confidence_threshold=confidence_threshold,
                halo=halo,
                freeze_rule=freeze_rule,
                persistence_steps=persistence_steps,
            )
            block_len = block.shape[1]
            context[:, context_len : context_len + block_len].copy_(block)
            context_len += block_len
            prefix_cache = self._append_block_to_prefix_cache(
                model,
                prefix_cache=prefix_cache,
                context=context[:, :context_len],
                block=block,
            )
            aggregate["num_blocks"] += 1.0
            aggregate["avg_active_tokens"] += block_stats["avg_active_tokens"]
            aggregate["avg_active_span_width"] += block_stats["avg_active_span_width"]
            aggregate["active_steps"] += block_stats["active_steps"]
            aggregate["final_frozen_tokens"] += block_stats["final_frozen_tokens"]
        if aggregate["num_blocks"] > 0:
            aggregate["avg_active_tokens"] /= aggregate["num_blocks"]
            aggregate["avg_active_span_width"] /= aggregate["num_blocks"]
            aggregate["active_steps"] /= aggregate["num_blocks"]
            aggregate["final_frozen_tokens"] /= aggregate["num_blocks"]
        return context[:, :context_len], aggregate
