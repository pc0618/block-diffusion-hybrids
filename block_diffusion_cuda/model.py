# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
try:
    from torch.nn.attention.flex_attention import create_block_mask
    FLEX_MASK_AVAILABLE = True
except ImportError:
    create_block_mask = None
    FLEX_MASK_AVAILABLE = False

from .config import ModelConfig

MODEL_DEBUG = os.environ.get("BDLM_MODEL_DEBUG") == "1"


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}

PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS = {
    "ddit_attention_prefix_cache_v0",
    "diffumamba_h_partial_bwd",
}
DDIT_ATTENTION_VARIANTS = {"ddit_attention", "ddit_attention_prefix_cache_v0"}
DDIT_RECIPE_VARIANTS = {
    *DDIT_ATTENTION_VARIANTS,
    "diffumamba",
    "diffumamba_h",
    "diffumamba_h_partial_bwd",
}
FULL_BIDIRECTIONAL_MAMBA_VARIANTS = {"diffumamba", "diffumamba_h"}
PARTIAL_BACKWARD_MAMBA_VARIANTS = {"diffumamba_h_partial_bwd"}
PAPER_HYBRID_VARIANTS = {"diffumamba_h", "diffumamba_h_partial_bwd"}

def model_debug(event: str, **payload):
    if not MODEL_DEBUG:
        return
    print({"event": event, **payload}, flush=True)

from .layers import (
    AdaLN,
    AttentionMixer,
    BidirectionalMambaMixer,
    FeedForward,
    fused_flex_attention,
    PartialBackwardMambaMixer,
    RMSNorm,
    TimestepEmbedding,
)


def build_attention_mask(*, context_len: int, block_len: int, device: torch.device) -> torch.Tensor | None:
    """Build the prefix-causal/current-block-full attention mask for one BDLM row."""
    total = context_len + block_len
    if context_len == 0:
        return None
    q_idx = torch.arange(total, device=device)[:, None]
    k_idx = torch.arange(total, device=device)[None, :]
    mask = torch.ones(total, total, dtype=torch.bool, device=device)
    context_rows = q_idx < context_len
    context_causal = k_idx <= q_idx
    mask = torch.where(context_rows, context_causal, mask)
    return mask.unsqueeze(0).unsqueeze(0)


def build_attention_mask_from_context_lengths(
    *,
    context_lengths: torch.Tensor,
    max_context_len: int,
    block_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Build per-example masks for a padded batch with variable prefix lengths."""
    total = max_context_len + block_len
    q_idx = torch.arange(total, device=device).view(1, total, 1)
    k_idx = torch.arange(total, device=device).view(1, 1, total)
    context_lengths = context_lengths.to(device=device).view(-1, 1, 1)

    valid_context_keys = k_idx < context_lengths
    block_keys = k_idx >= max_context_len
    valid_context_queries = q_idx < context_lengths
    padded_context_queries = (q_idx >= context_lengths) & (q_idx < max_context_len)
    block_queries = q_idx >= max_context_len

    context_causal = valid_context_keys & (k_idx <= q_idx)
    padded_self = k_idx == q_idx
    block_full = valid_context_keys | block_keys

    mask = torch.where(
        valid_context_queries,
        context_causal,
        torch.where(padded_context_queries, padded_self, block_full),
    )
    mask = torch.where(block_queries, block_full, mask)
    return mask.unsqueeze(1)


def build_flex_attention_mask_from_context_lengths(
    *,
    context_lengths: torch.Tensor,
    max_context_len: int,
    block_len: int,
) -> object | None:
    if not FLEX_MASK_AVAILABLE:
        return None

    context_lengths = context_lengths.to(dtype=torch.long)
    total = max_context_len + block_len

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
        del head_idx
        context_len = context_lengths[batch_idx]
        valid_context_q = q_idx < context_len
        padded_context_q = (q_idx >= context_len) & (q_idx < max_context_len)
        block_q = q_idx >= max_context_len
        valid_context_k = kv_idx < context_len
        block_k = kv_idx >= max_context_len

        context_causal = valid_context_q & valid_context_k & (kv_idx <= q_idx)
        padded_self = padded_context_q & (kv_idx == q_idx)
        block_full = block_q & (valid_context_k | block_k)
        return context_causal | padded_self | block_full

    return create_block_mask(mask_mod, B=int(context_lengths.numel()), H=None, Q_LEN=total, KV_LEN=total)


def block_diff_mask(batch_idx, head_idx, q_idx, kv_idx, *, block_size: int, n: int):
    del batch_idx, head_idx
    x0_flag_q = q_idx >= n
    x0_flag_kv = kv_idx >= n

    block_q = torch.where(x0_flag_q, (q_idx - n) // block_size, q_idx // block_size)
    block_kv = torch.where(x0_flag_kv, (kv_idx - n) // block_size, kv_idx // block_size)

    block_diagonal = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)
    offset_block_causal = (block_q > block_kv) & x0_flag_kv & (~x0_flag_q)
    block_causal = (block_q >= block_kv) & x0_flag_kv & x0_flag_q
    return block_diagonal | offset_block_causal | block_causal


class DDiTLayerNorm(nn.Module):
    """LayerNorm used by the MDLM/BD3LM DDiT attention baselines.

    Upstream normalizes in fp32, has a learned scale, and does not use a bias.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = F.layer_norm(x.float(), [self.dim])
        return out.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def hybrid_all_block_mask(batch_idx, head_idx, q_idx, kv_idx, *, block_size: int, n: int, q_offset: int = 0):
    del batch_idx, head_idx
    q_idx = q_idx + q_offset
    noisy_q = q_idx >= n
    noisy_kv = kv_idx >= n
    clean_q = ~noisy_q
    clean_kv = ~noisy_kv

    clean_causal = clean_q & clean_kv & (kv_idx <= q_idx)
    noisy_block_q = (q_idx - n) // block_size
    noisy_block_kv = (kv_idx - n) // block_size
    noisy_self_block = noisy_q & noisy_kv & (noisy_block_q == noisy_block_kv)
    noisy_to_clean_prefix = noisy_q & clean_kv & (kv_idx < noisy_block_q * block_size)
    return clean_causal | noisy_self_block | noisy_to_clean_prefix


def build_block_diff_attention_mask(
    *,
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> object:
    total = seq_len * 2
    if FLEX_MASK_AVAILABLE:
        return create_block_mask(
            partial(block_diff_mask, block_size=block_size, n=seq_len),
            B=None,
            H=None,
            Q_LEN=total,
            KV_LEN=total,
            device=device,
        )

    q_idx = torch.arange(total, device=device)[:, None]
    kv_idx = torch.arange(total, device=device)[None, :]
    return block_diff_mask(None, None, q_idx, kv_idx, block_size=block_size, n=seq_len).unsqueeze(0).unsqueeze(0)


def build_hybrid_all_block_attention_mask(
    *,
    seq_len: int,
    block_size: int,
    device: torch.device,
    use_flex: bool = True,
    q_len: int | None = None,
    q_offset: int = 0,
) -> object:
    total = seq_len * 2
    query_len = total if q_len is None else q_len
    if use_flex and FLEX_MASK_AVAILABLE:
        return create_block_mask(
            partial(hybrid_all_block_mask, block_size=block_size, n=seq_len, q_offset=q_offset),
            B=None,
            H=None,
            Q_LEN=query_len,
            KV_LEN=total,
            device=device,
        )

    q_idx = torch.arange(q_offset, q_offset + query_len, device=device)[:, None]
    kv_idx = torch.arange(total, device=device)[None, :]
    return hybrid_all_block_mask(None, None, q_idx, kv_idx, block_size=block_size, n=seq_len).unsqueeze(0).unsqueeze(0)



@dataclass
class PrefixActivationTrace:
    input_context: torch.Tensor
    layer_contexts: list[torch.Tensor]
    final_context: torch.Tensor


@dataclass
class PrefixLayerCache:
    mixer_kind: str
    attn_k: torch.Tensor | None = None
    attn_v: torch.Tensor | None = None
    mamba_cache: tuple[torch.Tensor, torch.Tensor, int] | None = None
    gdn_state: torch.Tensor | None = None


@dataclass
class PrefixCache:
    batch_size: int
    context_len: int
    layers: list[PrefixLayerCache]
    position_offset: int = 0


@dataclass
class PackedPrefixLayerCache:
    mixer_kind: str
    attn_k: torch.Tensor | None = None
    attn_v: torch.Tensor | None = None
    mamba_conv_state: torch.Tensor | None = None
    mamba_ssm_state: torch.Tensor | None = None


@dataclass
class PackedPrefixCache:
    batch_size: int
    context_lengths: torch.Tensor
    layers: list[PackedPrefixLayerCache]


class DenoiserLayer(nn.Module):
    """One AdaLN-conditioned denoising layer.

    Paper-facing variants use DDiT attention blocks, full bidirectional Mamba
    blocks, or the DiffuMamba-H hybrid schedule with attention at layers
    0, 6, 12, ... . The BDLM Mamba-H row keeps that hybrid schedule but uses a
    partial-backward Mamba mixer in non-attention layers so prefix states can be
    reused as generation cache entries.
    """

    def __init__(self, config: ModelConfig, *, layer_idx: int):
        super().__init__()
        self.variant = config.variant
        self.max_seq_len = config.max_seq_len
        norm_cls = DDiTLayerNorm if config.variant in DDIT_RECIPE_VARIANTS else RMSNorm
        self.norm1 = norm_cls(config.d_model)
        self.norm2 = norm_cls(config.d_model)
        self.ada_ln = AdaLN(config.d_model)
        self.adaln_shift_cap = float(config.adaln_shift_cap)
        self.adaln_scale_cap = float(config.adaln_scale_cap)
        self.adaln_gate_cap = float(config.adaln_gate_cap)
        self.dropout = nn.Dropout(config.dropout)
        self.ffn = FeedForward(config.d_model, config.effective_mlp_ratio(), config.dropout)
        if config.variant in PAPER_HYBRID_VARIANTS:
            self.use_attention = config.uses_paper_hybrid_schedule(layer_idx)
        else:
            self.use_attention = config.variant in DDIT_ATTENTION_VARIANTS
        if self.use_attention:
            self.mixer = AttentionMixer(
                config.d_model,
                config.n_heads,
                config.dropout,
                position_encoding=config.position_encoding,
                rope_theta=config.rope_theta,
                normalize_qk=config.variant not in DDIT_RECIPE_VARIANTS,
            )
        elif config.variant in FULL_BIDIRECTIONAL_MAMBA_VARIANTS:
            self.mixer = BidirectionalMambaMixer(
                config.d_model,
                d_state=config.mamba_d_state,
                d_conv=config.mamba_d_conv,
                expand=config.mamba_expand,
                chunk_size=config.mamba_chunk_size,
            )
        elif config.variant in PARTIAL_BACKWARD_MAMBA_VARIANTS:
            self.mixer = PartialBackwardMambaMixer(
                config.d_model,
                d_state=config.mamba_d_state,
                d_conv=config.mamba_d_conv,
                expand=config.mamba_expand,
                chunk_size=config.mamba_chunk_size,
            )
            self.mixer.set_layer_indices(forward_idx=2 * layer_idx, backward_idx=2 * layer_idx + 1)
        else:
            raise ValueError(f"unsupported denoiser variant {config.variant!r}")

    @staticmethod
    def _adaln_broadcast(params: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Broadcast AdaLN parameters over the sequence dimension when needed."""
        if params[0].dim() == 2:
            return tuple(param.unsqueeze(1) for param in params)
        if params[0].dim() == 3:
            return params
        raise ValueError(f"AdaLN conditioning must have shape [B, D] or [B, S, D], got {tuple(params[0].shape)}")

    def _adaln_params(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return optional-capped AdaLN shift, scale, and gate parameters."""
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond)
        if self.adaln_shift_cap > 0.0:
            shift1 = self.adaln_shift_cap * torch.tanh(shift1)
            shift2 = self.adaln_shift_cap * torch.tanh(shift2)
        if self.adaln_scale_cap > 0.0:
            scale1 = self.adaln_scale_cap * torch.tanh(scale1)
            scale2 = self.adaln_scale_cap * torch.tanh(scale2)
        if self.adaln_gate_cap > 0.0:
            gate1 = self.adaln_gate_cap * torch.tanh(gate1)
            gate2 = self.adaln_gate_cap * torch.tanh(gate2)
        return shift1, scale1, gate1, shift2, scale2, gate2

    def forward(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None,
        context_len: int,
        write_scale: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the layer to prefix-plus-current-block activations."""
        if self.variant == "diffumamba_h_partial_bwd":
            # Keep the reusable prefix path timestep-invariant by construction:
            # the clean prefix is scanned without AdaLN modulation and only the
            # active block receives timestep conditioning.
            return self._forward_prefix_cache_v0(
                x,
                cond=cond,
                attn_mask=attn_mask,
                context_len=context_len,
                write_scale=write_scale,
                positions=positions,
            )
        shift1, scale1, gate1, shift2, scale2, gate2 = self._adaln_broadcast(self._adaln_params(cond))
        h = self.norm1(x)
        h = h * (1.0 + scale1) + shift1
        h = h.contiguous()
        if self.use_attention:
            model_debug("layer_prefix_cache_before_mixer", mixer="attention", total_len=h.shape[1])
            mixed = self.mixer(h, attn_mask=attn_mask, positions=positions)
            model_debug("layer_prefix_cache_after_mixer", mixer="attention", total_len=h.shape[1])
        else:
            model_debug("layer_prefix_cache_before_mixer", mixer="seq", total_len=h.shape[1])
            mixed = self.mixer(h, context_len=context_len, write_scale=write_scale)
            model_debug("layer_prefix_cache_after_mixer", mixer="seq", total_len=h.shape[1])
        x = x + self.dropout(gate1 * mixed)
        h = self.norm2(x)
        h = h * (1.0 + scale2) + shift2
        x = x + self.dropout(gate2 * self.ffn(h))
        return x

    def _forward_prefix_cache_v0(
        self,
        x: torch.Tensor,
        *,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None,
        context_len: int,
        write_scale: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run cache-aligned BDLM Mamba-H with AdaLN only on active-block tokens."""
        model_debug("layer_prefix_cache_enter", context_len=context_len, total_len=x.shape[1], use_attention=self.use_attention)
        shift1, scale1, gate1, shift2, scale2, gate2 = self._adaln_params(cond)
        context_x = x[:, :context_len]
        block_x = x[:, context_len:]

        context_h = self.norm1(context_x)
        block_h = self.norm1(block_x)
        if block_h.shape[1] > 0:
            block_h = block_h * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        h = torch.cat([context_h, block_h], dim=1).contiguous()
        if self.use_attention:
            mixed = self.mixer(h, attn_mask=attn_mask, positions=positions)
        else:
            mixed = self.mixer(h, context_len=context_len, write_scale=write_scale)
        mixed_context = mixed[:, :context_len]
        mixed_block = mixed[:, context_len:]
        context_x = context_x + self.dropout(mixed_context)
        if mixed_block.shape[1] > 0:
            context_gate1 = gate1.unsqueeze(1)
            block_x = block_x + self.dropout(context_gate1 * mixed_block)

        context_h = self.norm2(context_x)
        block_h = self.norm2(block_x)
        context_ffn = self.ffn(context_h)
        model_debug("layer_prefix_cache_before_context_ffn", context_len=context_len)
        context_x = context_x + self.dropout(context_ffn)
        model_debug("layer_prefix_cache_after_context_ffn", context_len=context_len)
        if block_h.shape[1] > 0:
            context_gate2 = gate2.unsqueeze(1)
            block_h = block_h * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
            model_debug("layer_prefix_cache_before_block_ffn", block_len=block_h.shape[1])
            block_ffn = self.ffn(block_h)
            block_x = block_x + self.dropout(context_gate2 * block_ffn)
            model_debug("layer_prefix_cache_after_block_ffn", block_len=block_h.shape[1])
        return torch.cat([context_x, block_x], dim=1)

    def prefill_context(
        self,
        context_x: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        detach_cache: bool = True,
        mamba_prefill_chunk_tokens: int | None = None,
        max_context_len: int | None = None,
    ) -> tuple[torch.Tensor, PrefixLayerCache]:
        """Materialize an inference cache from clean prefix activations."""
        if self.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError("prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd")
        if self.use_attention:
            context_h = self.norm1(context_x)
            mixed_context, attn_k, attn_v = self.mixer.prefill_context(
                context_h,
                positions=positions,
                detach_cache=detach_cache,
                max_context_len=max_context_len,
            )
            context_x = context_x + self.dropout(mixed_context)
            context_x = context_x + self.dropout(self.ffn(self.norm2(context_x)))
            return context_x, PrefixLayerCache(mixer_kind="attention", attn_k=attn_k, attn_v=attn_v)

        context_h = self.norm1(context_x)
        mixed_context, mamba_cache = self.mixer.prefill_context(
            context_h,
            max_seqlen=self.max_seq_len,
            detach_cache=detach_cache,
            prefill_chunk_tokens=mamba_prefill_chunk_tokens,
        )
        context_x = context_x + self.dropout(mixed_context)
        context_x = context_x + self.dropout(self.ffn(self.norm2(context_x)))
        return context_x, PrefixLayerCache(mixer_kind="mamba", mamba_cache=mamba_cache)

    def prefill_clean_context_for_all_blocks(
        self,
        context_x: torch.Tensor,
        *,
        block_size: int,
        positions: torch.Tensor | None = None,
        detach_cache: bool = False,
    ) -> tuple[torch.Tensor, PackedPrefixLayerCache]:
        """Update the clean stream once and expose caches for every block boundary."""
        if self.use_attention:
            context_h = self.norm1(context_x)
            mixed_context, attn_k, attn_v = self.mixer.prefill_context(
                context_h,
                positions=positions,
                detach_cache=detach_cache,
            )
            context_x = context_x + self.dropout(mixed_context)
            context_x = context_x + self.dropout(self.ffn(self.norm2(context_x)))
            return context_x, PackedPrefixLayerCache(mixer_kind="attention", attn_k=attn_k, attn_v=attn_v)

        context_h = self.norm1(context_x)
        mixed_context, conv_states, ssm_states = self.mixer.prefill_context_with_boundary_states(
            context_h,
            max_seqlen=self.max_seq_len,
            block_size=block_size,
            detach_cache=detach_cache,
        )
        context_x = context_x + self.dropout(mixed_context)
        context_x = context_x + self.dropout(self.ffn(self.norm2(context_x)))
        return context_x, PackedPrefixLayerCache(
            mixer_kind="mamba",
            mamba_conv_state=conv_states,
            mamba_ssm_state=ssm_states,
        )

    def forward_attention_all_blocks_packed(
        self,
        clean_x: torch.Tensor,
        block_x: torch.Tensor,
        *,
        cond: torch.Tensor,
        block_size: int,
        attn_mask: object,
        clean_positions: torch.Tensor,
        block_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run all active attention-block rows with clean and noisy streams packed together."""
        if not self.use_attention:
            raise RuntimeError("packed all-block attention path called on a non-attention layer")
        batch_size, seq_len, width = clean_x.shape
        total_examples = block_x.shape[0]
        if seq_len % block_size != 0 or total_examples % batch_size != 0:
            raise ValueError("packed all-block attention received inconsistent clean/block shapes")
        num_blocks = seq_len // block_size
        if total_examples != batch_size * num_blocks:
            raise ValueError(
                f"expected {batch_size * num_blocks} block examples, got {total_examples}"
            )

        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond)
        clean_h = self.norm1(clean_x)
        block_h = self.norm1(block_x)
        block_h = block_h * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)

        block_h_seq = (
            block_h.view(num_blocks, batch_size, block_size, width)
            .transpose(0, 1)
            .contiguous()
            .view(batch_size, seq_len, width)
        )
        block_positions_seq = (
            block_positions.view(num_blocks, batch_size, block_size)
            .transpose(0, 1)
            .contiguous()
            .view(batch_size, seq_len)
        )
        packed_h = torch.cat([clean_h, block_h_seq], dim=1).contiguous()
        packed_positions = torch.cat([clean_positions, block_positions_seq], dim=1)
        chunk_tokens = int(os.environ.get("BLOCK_DIFFUSION_HYBRID_ATTENTION_QUERY_CHUNK_TOKENS", "0") or "0")
        if chunk_tokens > 0 and FLEX_MASK_AVAILABLE and fused_flex_attention is not None:
            q, k, v = self.mixer.project_qkv(packed_h, positions=packed_positions)
            mixed_chunks: list[torch.Tensor] = []
            total_len = packed_h.shape[1]
            for q_start in range(0, total_len, chunk_tokens):
                q_end = min(total_len, q_start + chunk_tokens)
                chunk_mask = build_hybrid_all_block_attention_mask(
                    seq_len=seq_len,
                    block_size=block_size,
                    device=packed_h.device,
                    use_flex=True,
                    q_len=q_end - q_start,
                    q_offset=q_start,
                )
                mixed_q = fused_flex_attention(q[:, :, q_start:q_end], k, v, block_mask=chunk_mask)
                mixed_chunks.append(mixed_q.transpose(1, 2).reshape(batch_size, q_end - q_start, width))
            mixed = self.mixer.out(torch.cat(mixed_chunks, dim=1))
        else:
            mixed = self.mixer(packed_h, attn_mask=attn_mask, positions=packed_positions)
        mixed_clean = mixed[:, :seq_len]
        mixed_block = (
            mixed[:, seq_len:]
            .view(batch_size, num_blocks, block_size, width)
            .transpose(0, 1)
            .contiguous()
            .view(total_examples, block_size, width)
        )

        clean_x = clean_x + self.dropout(mixed_clean)
        block_x = block_x + self.dropout(gate1.unsqueeze(1) * mixed_block)
        clean_x = clean_x + self.dropout(self.ffn(self.norm2(clean_x)))
        block_h2 = self.norm2(block_x)
        block_h2 = block_h2 * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        block_x = block_x + self.dropout(gate2.unsqueeze(1) * self.ffn(block_h2))
        return clean_x, block_x

    def append_context_block_to_cache(
        self,
        context_block_x: torch.Tensor,
        *,
        layer_cache: PrefixLayerCache,
        context_len: int | None = None,
        max_context_len: int | None = None,
        positions: torch.Tensor | None = None,
        detach_cache: bool = True,
    ) -> tuple[torch.Tensor, PrefixLayerCache]:
        """Extend an existing layer cache with one newly completed context block."""
        if self.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError("context-cache extension is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd")
        if context_block_x.shape[1] == 0:
            return context_block_x, layer_cache

        context_h = self.norm1(context_block_x)
        if layer_cache.mixer_kind == "attention":
            if layer_cache.attn_k is None or layer_cache.attn_v is None:
                raise RuntimeError("missing attention prefix cache")
            mixed_context, attn_k, attn_v = self.mixer.append_context_block_from_cache(
                context_h,
                context_k=layer_cache.attn_k,
                context_v=layer_cache.attn_v,
                context_len=context_len,
                max_context_len=max_context_len,
                positions=positions,
                detach_cache=detach_cache,
            )
            context_block_x = context_block_x + self.dropout(mixed_context)
            context_block_x = context_block_x + self.dropout(self.ffn(self.norm2(context_block_x)))
            return context_block_x, PrefixLayerCache(mixer_kind="attention", attn_k=attn_k, attn_v=attn_v)

        if layer_cache.mixer_kind == "mamba":
            if layer_cache.mamba_cache is None:
                raise RuntimeError("missing Mamba prefix cache")
            mixed_context, mamba_cache = self.mixer.append_context_block_from_cache(
                context_h,
                cache=layer_cache.mamba_cache,
                max_seqlen=self.max_seq_len,
                detach_cache=detach_cache,
            )
            context_block_x = context_block_x + self.dropout(mixed_context)
            context_block_x = context_block_x + self.dropout(self.ffn(self.norm2(context_block_x)))
            return context_block_x, PrefixLayerCache(mixer_kind="mamba", mamba_cache=mamba_cache)

        raise RuntimeError(f"context-cache extension is unsupported for mixer kind {layer_cache.mixer_kind!r}")

    def forward_block_with_cache(
        self,
        block_x: torch.Tensor,
        *,
        cond: torch.Tensor,
        layer_cache: PrefixLayerCache,
        max_seqlen: int,
        write_scale: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Denoise an active block using a layer-level prefix cache."""
        if self.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError("prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd")
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond)
        gate1 = gate1.unsqueeze(1)
        gate2 = gate2.unsqueeze(1)
        block_h = self.norm1(block_x)
        block_h = block_h * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        if layer_cache.mixer_kind == "attention":
            context_len = max(0, max_seqlen - block_x.shape[1])
            context_k = None if layer_cache.attn_k is None else layer_cache.attn_k[:, :, :context_len]
            context_v = None if layer_cache.attn_v is None else layer_cache.attn_v[:, :, :context_len]
            mixed_block = self.mixer.forward_block_from_cache(
                block_h,
                context_k=context_k,
                context_v=context_v,
                positions=positions,
            )
        elif layer_cache.mixer_kind == "mamba":
            if layer_cache.mamba_cache is None:
                raise RuntimeError("missing Mamba prefix cache")
            mixed_block = self.mixer.forward_block_from_cache(
                block_h,
                cache=layer_cache.mamba_cache,
                max_seqlen=max_seqlen,
            )
        else:
            raise RuntimeError(f"unsupported cache mixer kind {layer_cache.mixer_kind!r}")
        block_x = block_x + self.dropout(gate1 * mixed_block)
        block_h = self.norm2(block_x)
        block_h = block_h * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        block_x = block_x + self.dropout(gate2 * self.ffn(block_h))
        return block_x

    def forward_block_with_padded_cache(
        self,
        block_x: torch.Tensor,
        *,
        cond: torch.Tensor,
        layer_cache: PackedPrefixLayerCache,
        context_lengths: torch.Tensor,
        write_scale: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Denoise active blocks against packed per-boundary cache states."""
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond)
        gate1 = gate1.unsqueeze(1)
        gate2 = gate2.unsqueeze(1)
        block_h = self.norm1(block_x)
        block_h = block_h * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        if layer_cache.mixer_kind == "attention":
            if layer_cache.attn_k is None or layer_cache.attn_v is None:
                raise RuntimeError("missing padded attention prefix cache")
            mixed_block = self.mixer.forward_block_from_padded_cache(
                block_h,
                context_k=layer_cache.attn_k,
                context_v=layer_cache.attn_v,
                context_lengths=context_lengths,
                positions=positions,
            )
        elif layer_cache.mixer_kind == "mamba":
            if layer_cache.mamba_conv_state is None or layer_cache.mamba_ssm_state is None:
                raise RuntimeError("missing packed Mamba prefix cache")
            mixed_block = self.mixer.forward_block_from_packed_cache(
                block_h,
                conv_state=layer_cache.mamba_conv_state,
                ssm_state=layer_cache.mamba_ssm_state,
                context_lengths=context_lengths,
            )
        else:
            raise RuntimeError(f"unsupported packed cache mixer kind {layer_cache.mixer_kind!r}")
        block_x = block_x + self.dropout(gate1 * mixed_block)
        block_h = self.norm2(block_x)
        block_h = block_h * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        block_x = block_x + self.dropout(gate2 * self.ffn(block_h))
        return block_x

class BlockDiffusionDenoiser(nn.Module):
    """Transformer/Mamba denoiser used by full-sequence and block diffusion objectives."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self._layer_parallel_devices: list[torch.device] | None = None
        self._training_partial_cuda_graphs: dict[tuple[object, ...], object] = {}
        self._training_partial_cuda_graph_failures: set[tuple[object, ...]] = set()
        self.token_emb = nn.Embedding(config.mask_token_id + 1, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model) if config.position_encoding == "absolute" else None
        self.time_emb = TimestepEmbedding(config.d_model, config.timestep_embed_dim)
        self.layers = nn.ModuleList([DenoiserLayer(config, layer_idx=i) for i in range(config.n_layers)])
        final_norm_cls = DDiTLayerNorm if config.variant in DDIT_RECIPE_VARIANTS else RMSNorm
        self.final_norm = final_norm_cls(config.d_model)
        self.final_ada_ln = nn.Linear(config.d_model, 2 * config.d_model) if config.variant in DDIT_RECIPE_VARIANTS else None
        if self.final_ada_ln is not None:
            nn.init.zeros_(self.final_ada_ln.weight)
            nn.init.zeros_(self.final_ada_ln.bias)
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.variant in DDIT_RECIPE_VARIANTS:
            nn.init.zeros_(self.output_proj.weight)
        self.stability_head = None
        if _env_flag("BLOCK_DIFFUSION_USE_TRANSFORMER_ENGINE_LINEAR"):
            self._enable_transformer_engine_linears()

    def _time_conditioning(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Return timestep conditioning or the fixed no-timestep embedding."""
        if self.config.variant in DDIT_RECIPE_VARIANTS:
            effective_timesteps = timesteps if self.config.use_timestep_conditioning else torch.zeros_like(timesteps)
            return F.silu(self.time_emb(effective_timesteps))
        if self.config.use_timestep_conditioning:
            return self.time_emb(timesteps)
        return self.time_emb(timesteps) * 0.0

    def enable_layerwise_model_parallel(self, devices: list[torch.device | str]) -> None:
        """Shard denoiser layers across CUDA devices for inference memory tests.

        This is intentionally simple pipeline-style model parallelism: token/time
        embeddings and output/reuse heads remain on the first device, while
        contiguous layer ranges are moved across the provided devices. It is
        meant for random-init long-context throughput/OOM sweeps, not training.
        """
        resolved = [torch.device(device) for device in devices]
        if not resolved:
            raise ValueError("at least one model-parallel device is required")
        if any(device.type != "cuda" for device in resolved):
            raise ValueError(f"layerwise model parallel currently requires CUDA devices, got {resolved}")
        if len({device.index for device in resolved}) != len(resolved):
            raise ValueError(f"duplicate model-parallel devices are not allowed: {resolved}")
        self._layer_parallel_devices = resolved
        io_device = resolved[0]
        self.token_emb.to(io_device)
        if self.pos_emb is not None:
            self.pos_emb.to(io_device)
        self.time_emb.to(io_device)
        self.final_norm.to(io_device)
        if self.final_ada_ln is not None:
            self.final_ada_ln.to(io_device)
        self.output_proj.to(io_device)
        if self.stability_head is not None:
            self.stability_head.to(io_device)
        for layer_idx, layer in enumerate(self.layers):
            device = resolved[min(len(resolved) - 1, layer_idx * len(resolved) // max(1, len(self.layers)))]
            layer.to(device)

    def _module_device(self, module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return next(self.parameters()).device

    def _io_device(self) -> torch.device:
        return self.token_emb.weight.device

    def _layer_device(self, layer: nn.Module) -> torch.device:
        return self._module_device(layer)

    @staticmethod
    def _move_optional_tensor(tensor: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
        if tensor is None or tensor.device == device:
            return tensor
        return tensor.to(device=device, non_blocking=True)

    def _finalize_block_hidden(self, block_hidden: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        out_device = self._module_device(self.final_norm)
        if block_hidden.device != out_device:
            block_hidden = block_hidden.to(device=out_device, non_blocking=True)
        hidden = self.final_norm(block_hidden)
        if self.final_ada_ln is not None:
            if cond is None:
                raise RuntimeError("ddit_attention final layer requires conditioning")
            if cond.device != hidden.device:
                cond = cond.to(device=hidden.device, non_blocking=True)
            shift, scale = self.final_ada_ln(cond).chunk(2, dim=-1)
            if shift.dim() == 2:
                shift = shift.unsqueeze(1)
                scale = scale.unsqueeze(1)
            hidden = hidden * (1.0 + scale) + shift
        return hidden

    def _training_partial_cuda_graph_enabled(self, *args: torch.Tensor) -> bool:
        if not self.training or not _env_flag("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"):
            return False
        if not args or not all(isinstance(arg, torch.Tensor) for arg in args):
            return False
        return all(arg.is_cuda for arg in args)

    def _training_partial_cuda_graph_target_enabled(self, target: str) -> bool:
        targets = os.environ.get("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_TARGETS", "layers")
        requested = {part.strip().lower() for part in targets.replace(",", " ").split() if part.strip()}
        return target.lower() in requested or "all" in requested

    def _training_partial_cuda_graph_signature(
        self,
        key: tuple[object, ...],
        args: tuple[torch.Tensor, ...],
    ) -> tuple[object, ...]:
        tensor_signature = tuple(
            (tuple(arg.shape), str(arg.dtype), str(arg.device), bool(arg.requires_grad))
            for arg in args
        )
        return key + tensor_signature

    def _run_training_partial_cuda_graph(
        self,
        key: tuple[object, ...],
        fn,
        args: tuple[torch.Tensor, ...],
    ):
        if not self._training_partial_cuda_graph_enabled(*args):
            return fn(*args)
        target = str(key[0]).lower() if key else ""
        unsafe_targets = {
            part.strip().lower()
            for part in os.environ.get(
                "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_UNSAFE_TARGETS",
                "lm_head",
            ).replace(",", " ").split()
            if part.strip()
        }
        if target in unsafe_targets and not _env_flag("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_ALLOW_UNSAFE"):
            if target not in self._training_partial_cuda_graph_failures:
                self._training_partial_cuda_graph_failures.add(target)
                print(
                    {
                        "event": "partial_training_cuda_graph_skipped",
                        "key": key,
                        "reason": "target is marked unsafe on this PyTorch/CUDA stack",
                    },
                    flush=True,
                )
            return fn(*args)
        signature = self._training_partial_cuda_graph_signature(key, args)
        graphed = self._training_partial_cuda_graphs.get(signature)
        if graphed is None:
            if signature in self._training_partial_cuda_graph_failures:
                return fn(*args)
            try:
                device = args[0].device
                # make_graphed_callables captures backward on an internal stream.
                # cuBLAS/cuDNN handle initialization during that capture can create
                # an illegal dependency on the legacy stream, so initialize common
                # library handles before entering PyTorch's capture helper.
                probe = torch.ones((1, 1), device=device, dtype=torch.float32, requires_grad=True)
                (probe @ probe).sum().backward()
                torch.cuda.synchronize(device)
                warmup_iters = int(os.environ.get("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_WARMUP_ITERS", "1"))
                if _env_flag("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_DISABLE_AUTOCAST_DURING_CAPTURE", True):
                    capture_context = torch.autocast(device_type=device.type, enabled=False)
                else:
                    from contextlib import nullcontext

                    capture_context = nullcontext()
                with capture_context:
                    graphed = torch.cuda.make_graphed_callables(
                        fn,
                        args,
                        num_warmup_iters=max(0, warmup_iters),
                        allow_unused_input=True,
                    )
            except Exception as exc:
                self._training_partial_cuda_graph_failures.add(signature)
                if _env_flag("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_STRICT"):
                    raise
                print(
                    {
                        "event": "partial_training_cuda_graph_disabled",
                        "key": key,
                        "reason": repr(exc),
                    },
                    flush=True,
                )
                return fn(*args)
            self._training_partial_cuda_graphs[signature] = graphed
            print(
                {
                    "event": "partial_training_cuda_graph_captured",
                    "key": key,
                    "shapes": [list(arg.shape) for arg in args],
                },
                flush=True,
            )
        return graphed(*args)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocabulary logits."""
        output_device = self.output_proj.weight.device
        if hidden.device != output_device:
            hidden = hidden.to(device=output_device, non_blocking=True)
        if (
            self._training_partial_cuda_graph_target_enabled("lm_head")
            and self._training_partial_cuda_graph_enabled(hidden)
        ):
            return self._run_training_partial_cuda_graph(
                ("lm_head", self.config.variant),
                self.output_proj,
                (hidden,),
            )
        return self.output_proj(hidden)

    @staticmethod
    def _to_transformer_engine_linear(linear: nn.Linear) -> nn.Module:
        try:
            import transformer_engine.pytorch as te
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "BLOCK_DIFFUSION_USE_TRANSFORMER_ENGINE_LINEAR=1 requires a transformer-engine build "
                "compatible with the active CUDA/PyTorch runtime"
            ) from exc
        te_linear = te.Linear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            params_dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            te_linear.weight.copy_(linear.weight)
            if linear.bias is not None and getattr(te_linear, "bias", None) is not None:
                te_linear.bias.copy_(linear.bias)
        return te_linear

    @classmethod
    def _replace_linear_attr(cls, module: nn.Module, attr: str) -> None:
        child = getattr(module, attr, None)
        if isinstance(child, nn.Linear):
            setattr(module, attr, cls._to_transformer_engine_linear(child))

    @classmethod
    def _replace_linear_in_sequential(cls, module: nn.Module | None) -> None:
        if not isinstance(module, nn.Sequential):
            return
        for idx, child in enumerate(module):
            if isinstance(child, nn.Linear):
                module[idx] = cls._to_transformer_engine_linear(child)

    def _enable_transformer_engine_linears(self) -> None:
        """Use TE Linear on our dense projections without touching custom scan kernels."""
        self._replace_linear_in_sequential(self.time_emb.proj)
        self._replace_linear_attr(self, "final_ada_ln")
        self._replace_linear_attr(self, "output_proj")
        self._replace_linear_attr(self, "stability_head")

        for layer in self.layers:
            self._replace_linear_attr(layer.ada_ln, "proj")
            self._replace_linear_in_sequential(layer.ffn.net)
            mixer = layer.mixer
            if isinstance(mixer, AttentionMixer):
                self._replace_linear_attr(mixer, "qkv")
                self._replace_linear_attr(mixer, "out")

    def forward(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits for one clean-prefix/noisy-block denoising row."""
        logits, _ = self.forward_with_trace(context_tokens, noisy_tokens, timesteps, collect_prefix_states=False)
        return logits

    def _project_outputs(self, block_hidden: torch.Tensor, *, project_logits: bool = True) -> dict[str, torch.Tensor]:
        outputs = {}
        if project_logits:
            outputs["logits"] = self.project_logits(block_hidden)
        if self.stability_head is not None:
            outputs["stability_logits"] = self.stability_head(block_hidden).squeeze(-1)
        outputs["block_hidden"] = block_hidden
        return outputs

    def _position_ids(
        self,
        *,
        start: int,
        length: int,
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor:
        return torch.arange(start, start + length, device=device).unsqueeze(0).expand(batch_size, -1)

    def _embed_with_positions(self, tokens: torch.Tensor, *, positions: torch.Tensor) -> torch.Tensor:
        embed_device = self._io_device()
        if tokens.device != embed_device:
            tokens = tokens.to(device=embed_device, non_blocking=True)
        if positions.device != embed_device:
            positions = positions.to(device=embed_device, non_blocking=True)
        x = self.token_emb(tokens)
        if self.pos_emb is not None:
            x = x + self.pos_emb(positions)
        return x

    def _block_input_embeddings(self, *, context_len: int, noisy_tokens: torch.Tensor) -> torch.Tensor:
        block_len = noisy_tokens.shape[1]
        positions = self._position_ids(
            start=context_len,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        return self._embed_with_positions(noisy_tokens, positions=positions)

    def _block_input_embeddings_from_context_lengths(
        self,
        *,
        context_lengths: torch.Tensor,
        noisy_tokens: torch.Tensor,
    ) -> torch.Tensor:
        block_len = noisy_tokens.shape[1]
        base_positions = self._position_ids(
            start=0,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        positions = context_lengths.to(device=noisy_tokens.device, dtype=torch.long).unsqueeze(1) + base_positions
        return self._embed_with_positions(noisy_tokens, positions=positions)

    def _forward_block_hidden_with_trace(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        collect_prefix_states: bool = False,
    ) -> tuple[torch.Tensor, PrefixActivationTrace | None]:
        context_len = context_tokens.shape[1]
        block_len = noisy_tokens.shape[1]
        model_debug("model_forward_start", variant=self.config.variant, context_len=context_len, block_len=block_len, batch=context_tokens.shape[0])
        tokens = torch.cat([context_tokens, noisy_tokens], dim=1)
        if tokens.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {tokens.shape[1]} exceeds configured max_seq_len {self.config.max_seq_len}"
            )
        positions = self._position_ids(
            start=0,
            length=tokens.shape[1],
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        x = self._embed_with_positions(tokens, positions=positions)
        model_debug("model_after_embeddings", shape=list(x.shape), device=str(x.device))
        cond = self._time_conditioning(timesteps)
        model_debug("model_after_time_emb", shape=list(cond.shape))
        attn_mask = build_attention_mask(context_len=context_len, block_len=block_len, device=tokens.device)
        prefix_trace = None
        if collect_prefix_states:
            prefix_trace = PrefixActivationTrace(
                input_context=x[:, :context_len].detach().clone(),
                layer_contexts=[],
                final_context=x[:, :context_len].detach().clone(),
            )
        write_scale = None
        if self.config.noise_aware_writes:
            total_len = tokens.shape[1]
            write_scale = torch.ones(tokens.shape[0], total_len, device=tokens.device, dtype=x.dtype)
            if block_len > 0:
                max_t = max(self.config.diffusion_steps - 1, 1)
                block_scale = 1.0 - timesteps.to(x.dtype) / float(max_t)
                write_scale[:, context_len:] = block_scale.unsqueeze(-1)
        for layer_idx, layer in enumerate(self.layers):
            layer_device = self._layer_device(layer)
            if x.device != layer_device:
                x = x.to(device=layer_device, non_blocking=True)
            cond_layer = cond.to(device=layer_device, non_blocking=True) if cond.device != layer_device else cond
            positions_layer = (
                positions.to(device=layer_device, non_blocking=True)
                if positions.device != layer_device
                else positions
            )
            attn_mask_layer = self._move_optional_tensor(attn_mask, layer_device)
            write_scale_layer = self._move_optional_tensor(write_scale, layer_device)
            model_debug("model_before_layer", layer_idx=layer_idx)
            def layer_forward_graph(
                x_in: torch.Tensor,
                cond_in: torch.Tensor,
                *,
                layer=layer,
                attn_mask=attn_mask_layer,
                context_len=context_len,
                write_scale=write_scale_layer,
                positions=positions_layer,
            ) -> torch.Tensor:
                return layer(
                    x_in,
                    cond=cond_in,
                    attn_mask=attn_mask,
                    context_len=context_len,
                    write_scale=write_scale,
                    positions=positions,
                )

            if (
                prefix_trace is None
                and write_scale is None
                and self._training_partial_cuda_graph_target_enabled("layers")
                and self._training_partial_cuda_graph_enabled(x, cond_layer)
            ):
                x = self._run_training_partial_cuda_graph(
                    ("forward_trace_layer", self.config.variant, layer_idx, context_len, block_len),
                    layer_forward_graph,
                    (x, cond_layer),
                )
            elif (
                self.training
                and self.config.activation_checkpointing
                and self.config.activation_checkpoint_every > 0
                and prefix_trace is None
                and layer_idx % self.config.activation_checkpoint_every == 0
            ):
                def layer_forward(
                    x_in: torch.Tensor,
                    *,
                    layer=layer,
                    cond=cond_layer,
                    attn_mask=attn_mask_layer,
                    context_len=context_len,
                    write_scale=write_scale_layer,
                    positions=positions_layer,
                ) -> torch.Tensor:
                    return layer(
                        x_in,
                        cond=cond,
                        attn_mask=attn_mask,
                        context_len=context_len,
                        write_scale=write_scale,
                        positions=positions,
                    )
                x = checkpoint(layer_forward, x, use_reentrant=False)
            else:
                x = layer_forward_graph(x, cond_layer)
            model_debug("model_after_layer", layer_idx=layer_idx, shape=list(x.shape))
            if prefix_trace is not None:
                prefix_trace.layer_contexts.append(x[:, :context_len].detach().clone())
        if prefix_trace is not None:
            prefix_trace.final_context = x[:, :context_len].detach().clone()
        out = self._finalize_block_hidden(x[:, context_len:], cond=cond)
        model_debug("model_forward_end", out_shape=list(out.shape))
        return out, prefix_trace

    def _forward_block_hidden_with_padded_contexts(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.variant != "ddit_attention":
            raise RuntimeError("padded-context all-block forward is currently only implemented for DDiT attention")

        max_context_len = context_tokens.shape[1]
        block_len = noisy_tokens.shape[1]
        tokens = torch.cat([context_tokens, noisy_tokens], dim=1)
        if tokens.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {tokens.shape[1]} exceeds configured max_seq_len {self.config.max_seq_len}"
            )

        context_positions = self._position_ids(
            start=0,
            length=max_context_len,
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        valid_context = context_positions < context_lengths.unsqueeze(1)
        context_positions = torch.where(valid_context, context_positions, torch.zeros_like(context_positions))
        block_positions = context_lengths.unsqueeze(1) + self._position_ids(
            start=0,
            length=block_len,
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        positions = torch.cat([context_positions, block_positions], dim=1)

        x = self._embed_with_positions(tokens, positions=positions)
        cond = self._time_conditioning(timesteps)
        attn_mask = build_flex_attention_mask_from_context_lengths(
            context_lengths=context_lengths,
            max_context_len=max_context_len,
            block_len=block_len,
        )
        if attn_mask is None:
            attn_mask = build_attention_mask_from_context_lengths(
                context_lengths=context_lengths,
                max_context_len=max_context_len,
                block_len=block_len,
                device=tokens.device,
            )

        write_scale = None
        if self.config.noise_aware_writes:
            total_len = tokens.shape[1]
            write_scale = torch.ones(tokens.shape[0], total_len, device=tokens.device, dtype=x.dtype)
            max_t = max(self.config.diffusion_steps - 1, 1)
            block_scale = 1.0 - timesteps.to(x.dtype) / float(max_t)
            write_scale[:, max_context_len:] = block_scale.unsqueeze(-1)

        for layer_idx, layer in enumerate(self.layers):
            def layer_forward_graph(
                x_in: torch.Tensor,
                cond_in: torch.Tensor,
                *,
                layer=layer,
                attn_mask=attn_mask,
                context_len=max_context_len,
                positions=positions,
            ) -> torch.Tensor:
                return layer(
                    x_in,
                    cond=cond_in,
                    attn_mask=attn_mask,
                    context_len=context_len,
                    write_scale=None,
                    positions=positions,
                )

            if (
                self._training_partial_cuda_graph_target_enabled("layers")
                and self._training_partial_cuda_graph_enabled(x, cond)
            ):
                x = self._run_training_partial_cuda_graph(
                    (
                        "padded_context_layer",
                        self.config.variant,
                        layer_idx,
                        max_context_len,
                        block_len,
                    ),
                    layer_forward_graph,
                    (x, cond),
                )
            elif (
                self.training
                and self.config.activation_checkpointing
                and self.config.activation_checkpoint_every > 0
                and layer_idx % self.config.activation_checkpoint_every == 0
            ):
                def layer_forward(
                    x_in: torch.Tensor,
                    *,
                    layer=layer,
                    cond=cond,
                    attn_mask=attn_mask,
                    context_len=max_context_len,
                    write_scale=write_scale,
                    positions=positions,
                ) -> torch.Tensor:
                    return layer(
                        x_in,
                        cond=cond,
                        attn_mask=attn_mask,
                        context_len=context_len,
                        write_scale=write_scale,
                        positions=positions,
                    )

                x = checkpoint(layer_forward, x, use_reentrant=False)
            else:
                x = layer(
                    x,
                    cond=cond,
                    attn_mask=attn_mask,
                    context_len=max_context_len,
                    write_scale=write_scale,
                    positions=positions,
                )

        return self._finalize_block_hidden(x[:, max_context_len:], cond=cond)

    def _forward_hybrid_layer_with_padded_contexts_remat(
        self,
        layer: DenoiserLayer,
        x: torch.Tensor,
        *,
        cond: torch.Tensor,
        context_lengths: torch.Tensor,
        grouped_context_slices: list[tuple[int, int, int]],
        max_context_len: int,
        block_len: int,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        context_x = x[:, :max_context_len]
        block_x = x[:, max_context_len:]
        next_context = context_x.clone()
        next_block = torch.empty_like(block_x)
        inner_chunk_size = self.config.hybrid_all_block_chunk_size
        if inner_chunk_size > 0:
            inner_chunk_size = max(1, inner_chunk_size // 2)
        prefix_scan_chunk_tokens = None
        prefix_scan_chunk_blocks = self.config.hybrid_all_block_prefix_scan_chunk_blocks
        if prefix_scan_chunk_blocks > 0:
            prefix_scan_chunk_tokens = max(1, prefix_scan_chunk_blocks) * block_len
        supports_native_cache = (
            not layer.use_attention
            and self.config.variant != "diffumamba_h"
            and hasattr(layer.mixer, "backend")
            and getattr(layer.mixer, "backend") == "mamba_ssm"
        )
        supports_attention_cache = layer.use_attention

        for start, end, context_len in grouped_context_slices:
            group_step = end - start if inner_chunk_size <= 0 else min(inner_chunk_size, end - start)
            for inner_start in range(start, end, group_step):
                inner_end = min(end, inner_start + group_step)
                if supports_attention_cache:
                    context_chunk = context_x[inner_start:inner_end, :context_len]
                    context_positions = positions[inner_start:inner_end, :context_len]
                    block_positions = positions[inner_start:inner_end, max_context_len:]
                    updated_context, layer_cache = layer.prefill_context(
                        context_chunk,
                        positions=context_positions,
                        detach_cache=False,
                    )
                    updated_block = layer.forward_block_with_cache(
                        block_x[inner_start:inner_end],
                        cond=cond[inner_start:inner_end],
                        layer_cache=layer_cache,
                        max_seqlen=context_len + block_len,
                        write_scale=None,
                        positions=block_positions,
                    )
                elif supports_native_cache:
                    context_chunk = context_x[inner_start:inner_end, :context_len]
                    context_positions = positions[inner_start:inner_end, :context_len]
                    block_positions = positions[inner_start:inner_end, max_context_len:]
                    updated_context, layer_cache = layer.prefill_context(
                        context_chunk,
                        positions=context_positions,
                        detach_cache=False,
                        mamba_prefill_chunk_tokens=prefix_scan_chunk_tokens,
                    )
                    updated_block = layer.forward_block_with_cache(
                        block_x[inner_start:inner_end],
                        cond=cond[inner_start:inner_end],
                        layer_cache=layer_cache,
                        max_seqlen=context_len + block_len,
                        write_scale=None,
                        positions=block_positions,
                    )
                else:
                    chunk_x = torch.cat(
                        [context_x[inner_start:inner_end, :context_len], block_x[inner_start:inner_end]],
                        dim=1,
                    )
                    chunk_positions = torch.cat(
                        [
                            positions[inner_start:inner_end, :context_len],
                            positions[inner_start:inner_end, max_context_len:],
                        ],
                        dim=1,
                    )
                    updated_chunk = layer(
                        chunk_x,
                        cond=cond[inner_start:inner_end],
                        attn_mask=None,
                        context_len=context_len,
                        write_scale=None,
                        positions=chunk_positions,
                    )
                    updated_context = updated_chunk[:, :context_len]
                    updated_block = updated_chunk[:, context_len:]
                if context_len > 0:
                    next_context[inner_start:inner_end, :context_len] = updated_context
                next_block[inner_start:inner_end] = updated_block

        return torch.cat([next_context, next_block], dim=1)

    def _forward_block_hidden_with_exact_hybrid_all_blocks(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed_boundary_variants = {"diffumamba_h_partial_bwd"}
        if (
            self.config.variant in packed_boundary_variants
            and target_tokens is not None
            and os.environ.get("BLOCK_DIFFUSION_DISABLE_PACKED_BOUNDARY_MAMBA_ALL_BLOCK") != "1"
        ):
            return self._forward_block_hidden_with_packed_boundary_hybrid_all_blocks(
                target_tokens=target_tokens,
                context_tokens=context_tokens,
                noisy_tokens=noisy_tokens,
                timesteps=timesteps,
                context_lengths=context_lengths,
            )
        chunk_size = self.config.hybrid_all_block_chunk_size
        if chunk_size <= 0 and self.config.variant == "diffumamba_h":
            # Full-bidirectional BDLM cannot use the packed boundary-cache path:
            # later block tokens influence prefix states through reverse Mamba,
            # and those prefix states feed later layers. Keep exact semantics by
            # evaluating padded all-block examples. Chunk by contiguous block
            # groups so each chunk contains the full local batch for a small
            # block range and only carries that group's max prefix length.
            batch_size, num_blocks = self._infer_all_block_layout(
                context_lengths.to(dtype=torch.long),
                total_examples=context_tokens.shape[0],
            )
            chunk_blocks = int(os.environ.get("BLOCK_DIFFUSION_FULL_BIDIR_ALL_BLOCK_CHUNK_BLOCKS", "0") or "0")
            if chunk_blocks <= 0:
                chunk_size_env = int(os.environ.get("BLOCK_DIFFUSION_FULL_BIDIR_ALL_BLOCK_CHUNK_SIZE", "0") or "0")
                chunk_blocks = max(1, chunk_size_env // max(1, batch_size)) if chunk_size_env > 0 else 2
            chunk_blocks = max(1, min(chunk_blocks, num_blocks))
            outputs: list[torch.Tensor] = []
            for block_start in range(0, num_blocks, chunk_blocks):
                block_end = min(num_blocks, block_start + chunk_blocks)
                start = block_start * batch_size
                end = block_end * batch_size
                chunk_context_lengths = context_lengths[start:end]
                max_context_len = int(chunk_context_lengths.max().item()) if chunk_context_lengths.numel() else 0
                outputs.append(
                    self._forward_block_hidden_with_exact_hybrid_all_blocks_chunk(
                        context_tokens[start:end, :max_context_len],
                        noisy_tokens[start:end],
                        timesteps[start:end],
                        context_lengths=chunk_context_lengths,
                    )
                )
            return torch.cat(outputs, dim=0)
        if chunk_size <= 0 or context_tokens.shape[0] <= chunk_size:
            max_context_len = int(context_lengths.max().item()) if context_lengths.numel() else 0
            return self._forward_block_hidden_with_exact_hybrid_all_blocks_chunk(
                context_tokens[:, :max_context_len],
                noisy_tokens,
                timesteps,
                context_lengths=context_lengths,
            )

        outputs: list[torch.Tensor] = []
        total = context_tokens.shape[0]
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            chunk_context_lengths = context_lengths[start:end]
            max_context_len = int(chunk_context_lengths.max().item()) if chunk_context_lengths.numel() else 0
            outputs.append(
                self._forward_block_hidden_with_exact_hybrid_all_blocks_chunk(
                    context_tokens[start:end, :max_context_len],
                    noisy_tokens[start:end],
                    timesteps[start:end],
                    context_lengths=chunk_context_lengths,
                )
            )
        return torch.cat(outputs, dim=0)

    def _infer_all_block_layout(self, context_lengths: torch.Tensor, *, total_examples: int) -> tuple[int, int]:
        if total_examples == 0:
            raise ValueError("all-block batch must contain at least one example")
        block_size = self.config.block_size
        max_context_len = int(context_lengths.max().item()) if context_lengths.numel() else 0
        if max_context_len % block_size != 0:
            raise ValueError(f"max context length {max_context_len} is not divisible by block_size {block_size}")
        num_blocks = max_context_len // block_size + 1
        if total_examples % num_blocks != 0:
            raise ValueError(
                f"all-block batch has {total_examples} examples, not divisible by inferred num_blocks={num_blocks}"
            )
        batch_size = total_examples // num_blocks
        expected = torch.arange(
            num_blocks,
            device=context_lengths.device,
            dtype=context_lengths.dtype,
        ).repeat_interleave(batch_size) * block_size
        if context_lengths.shape != expected.shape or not torch.equal(context_lengths, expected):
            raise ValueError("packed boundary all-block path expects block-major contiguous context lengths")
        return batch_size, num_blocks

    def _forward_block_hidden_with_packed_boundary_hybrid_all_blocks(
        self,
        *,
        target_tokens: torch.Tensor | None,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.variant != "diffumamba_h_partial_bwd":
            raise RuntimeError(
                "packed boundary all-block forward is currently only implemented for "
                "diffumamba_h_partial_bwd"
            )
        total_examples, block_len = noisy_tokens.shape
        if block_len != self.config.block_size:
            raise ValueError(f"expected block_len={self.config.block_size}, got {block_len}")
        batch_size, num_blocks = self._infer_all_block_layout(
            context_lengths.to(dtype=torch.long),
            total_examples=total_examples,
        )
        seq_len = num_blocks * block_len
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds configured max_seq_len {self.config.max_seq_len}")

        if target_tokens is None:
            # The legacy caller does not provide clean target blocks. Reconstructing
            # the full clean stream is only exact when target blocks are supplied.
            raise RuntimeError("packed boundary all-block path requires target_tokens")
        clean_tokens = (
            target_tokens.view(num_blocks, batch_size, block_len)
            .transpose(0, 1)
            .contiguous()
            .view(batch_size, seq_len)
        )
        clean_positions = self._position_ids(
            start=0,
            length=seq_len,
            device=noisy_tokens.device,
            batch_size=batch_size,
        )
        block_offsets = self._position_ids(
            start=0,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=total_examples,
        )
        block_positions = context_lengths.to(device=noisy_tokens.device, dtype=torch.long).unsqueeze(1) + block_offsets

        clean_x = self._embed_with_positions(clean_tokens, positions=clean_positions)
        block_x = self._embed_with_positions(noisy_tokens, positions=block_positions)
        cond = self._time_conditioning(timesteps)
        head_dim = self.config.d_model // self.config.n_heads
        flex_head_dim_supported = head_dim > 0 and (head_dim & (head_dim - 1)) == 0
        attention_chunk_tokens = int(
            os.environ.get("BLOCK_DIFFUSION_HYBRID_ATTENTION_QUERY_CHUNK_TOKENS", "0") or "0"
        )
        hybrid_attn_mask = None
        if attention_chunk_tokens <= 0:
            hybrid_attn_mask = build_hybrid_all_block_attention_mask(
                seq_len=seq_len,
                block_size=block_len,
                device=noisy_tokens.device,
                use_flex=flex_head_dim_supported,
            )

        def expand_attention_cache(cache_tensor: torch.Tensor) -> torch.Tensor:
            return (
                cache_tensor.unsqueeze(0)
                .expand(num_blocks, -1, -1, -1, -1)
                .reshape(total_examples, cache_tensor.shape[1], cache_tensor.shape[2], cache_tensor.shape[3])
            )

        def flatten_boundary_cache(cache_tensor: torch.Tensor, *, repack_conv_state: bool = False) -> torch.Tensor:
            # Boundary caches are [batch, num_blocks, ...]; training rows are
            # block-major [block0 batch..., block1 batch..., ...].
            flat = cache_tensor.transpose(0, 1).contiguous().view(total_examples, *cache_tensor.shape[2:])
            if repack_conv_state and flat.ndim == 3:
                flat = flat.transpose(1, 2).contiguous().transpose(1, 2)
            return flat

        detach_clean_prefix_cache = False

        for layer_idx, layer in enumerate(self.layers):
            def layer_forward(clean_in: torch.Tensor, block_in: torch.Tensor, cond_in: torch.Tensor, *, layer=layer):
                if layer.use_attention:
                    return layer.forward_attention_all_blocks_packed(
                        clean_in,
                        block_in,
                        cond=cond_in,
                        block_size=block_len,
                        attn_mask=hybrid_attn_mask,
                        clean_positions=clean_positions,
                        block_positions=block_positions,
                    )
                if detach_clean_prefix_cache:
                    with torch.no_grad():
                        clean_out, layer_cache = layer.prefill_clean_context_for_all_blocks(
                            clean_in.detach(),
                            block_size=block_len,
                            positions=clean_positions,
                            detach_cache=True,
                        )
                else:
                    clean_out, layer_cache = layer.prefill_clean_context_for_all_blocks(
                        clean_in,
                        block_size=block_len,
                        positions=clean_positions,
                        detach_cache=False,
                    )
                if layer_cache.mixer_kind == "attention":
                    if layer_cache.attn_k is None or layer_cache.attn_v is None:
                        raise RuntimeError("missing attention cache for packed all-block path")
                    packed_cache = PackedPrefixLayerCache(
                        mixer_kind="attention",
                        attn_k=expand_attention_cache(layer_cache.attn_k),
                        attn_v=expand_attention_cache(layer_cache.attn_v),
                    )
                elif layer_cache.mixer_kind == "mamba":
                    if layer_cache.mamba_conv_state is None or layer_cache.mamba_ssm_state is None:
                        raise RuntimeError("missing Mamba boundary cache for packed all-block path")
                    packed_cache = PackedPrefixLayerCache(
                        mixer_kind="mamba",
                        mamba_conv_state=flatten_boundary_cache(
                            layer_cache.mamba_conv_state,
                            repack_conv_state=True,
                        ),
                        mamba_ssm_state=flatten_boundary_cache(layer_cache.mamba_ssm_state),
                    )
                else:
                    raise RuntimeError(f"unsupported packed all-block cache kind {layer_cache.mixer_kind!r}")
                block_out = layer.forward_block_with_padded_cache(
                    block_in,
                    cond=cond_in,
                    layer_cache=packed_cache,
                    context_lengths=context_lengths,
                    write_scale=None,
                    positions=block_positions,
                )
                return clean_out, block_out

            if (
                self._training_partial_cuda_graph_target_enabled("layers")
                and self._training_partial_cuda_graph_enabled(clean_x, block_x, cond)
            ):
                clean_x, block_x = self._run_training_partial_cuda_graph(
                    ("packed_boundary_hybrid_layer", self.config.variant, layer_idx, block_len, num_blocks),
                    layer_forward,
                    (clean_x, block_x, cond),
                )
            elif self.training and self.config.activation_checkpointing:
                clean_x, block_x = checkpoint(layer_forward, clean_x, block_x, cond, use_reentrant=False)
            else:
                clean_x, block_x = layer_forward(clean_x, block_x, cond)

        return self._finalize_block_hidden(block_x, cond=cond)

    def _forward_block_hidden_with_exact_hybrid_all_blocks_chunk(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.variant not in {"diffumamba_h", "diffumamba_h_partial_bwd"}:
            raise RuntimeError(
                "exact hybrid padded all-block forward is currently only implemented for "
                "diffumamba_h and diffumamba_h_partial_bwd"
            )

        max_context_len = context_tokens.shape[1]
        block_len = noisy_tokens.shape[1]
        tokens = torch.cat([context_tokens, noisy_tokens], dim=1)
        if tokens.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {tokens.shape[1]} exceeds configured max_seq_len {self.config.max_seq_len}"
            )

        context_positions = self._position_ids(
            start=0,
            length=max_context_len,
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        valid_context = context_positions < context_lengths.unsqueeze(1)
        context_positions = torch.where(valid_context, context_positions, torch.zeros_like(context_positions))
        block_positions = context_lengths.unsqueeze(1) + self._position_ids(
            start=0,
            length=block_len,
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        positions = torch.cat([context_positions, block_positions], dim=1)
        x = self._embed_with_positions(tokens, positions=positions)
        cond = self._time_conditioning(timesteps)

        attn_mask = build_flex_attention_mask_from_context_lengths(
            context_lengths=context_lengths,
            max_context_len=max_context_len,
            block_len=block_len,
        )
        if attn_mask is None:
            attn_mask = build_attention_mask_from_context_lengths(
                context_lengths=context_lengths,
                max_context_len=max_context_len,
                block_len=block_len,
                device=tokens.device,
            )

        unique_lengths, counts = torch.unique_consecutive(context_lengths.to(dtype=torch.long), return_counts=True)
        grouped_context_slices: list[tuple[int, int, int]] = []
        offset = 0
        for context_len, count in zip(unique_lengths.tolist(), counts.tolist(), strict=True):
            grouped_context_slices.append((offset, offset + count, int(context_len)))
            offset += count

        for layer_idx, layer in enumerate(self.layers):
            if layer.use_attention and not isinstance(attn_mask, torch.Tensor):
                def layer_forward_attention(
                    x_in: torch.Tensor,
                    *,
                    layer=layer,
                    cond=cond,
                    attn_mask=attn_mask,
                    positions=positions,
                ) -> torch.Tensor:
                    return layer(
                        x_in,
                        cond=cond,
                        attn_mask=attn_mask,
                        context_len=max_context_len,
                        write_scale=None,
                        positions=positions,
                    )

                layer_forward = layer_forward_attention
            else:
                def layer_forward_remat(
                    x_in: torch.Tensor,
                    *,
                    layer=layer,
                    cond=cond,
                    context_lengths=context_lengths,
                    grouped_context_slices=grouped_context_slices,
                    max_context_len=max_context_len,
                    block_len=block_len,
                    positions=positions,
                ) -> torch.Tensor:
                    return self._forward_hybrid_layer_with_padded_contexts_remat(
                        layer,
                        x_in,
                        cond=cond,
                        context_lengths=context_lengths,
                        grouped_context_slices=grouped_context_slices,
                        max_context_len=max_context_len,
                        block_len=block_len,
                        positions=positions,
                    )

                layer_forward = layer_forward_remat

            if self.training and self.config.activation_checkpointing:
                x = checkpoint(layer_forward, x, use_reentrant=False)
            else:
                x = layer_forward(x)

        return self._finalize_block_hidden(x[:, max_context_len:], cond=cond)

    def _forward_block_hidden_with_block_diffusion_mask(
        self,
        noisy_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.config.variant != "ddit_attention":
            raise RuntimeError("block-diffusion full-sequence forward is currently only implemented for DDiT attention")

        seq_len = noisy_tokens.shape[1]
        tokens = torch.cat([noisy_tokens, target_tokens], dim=1)
        if tokens.shape[1] > self.config.max_seq_len * 2:
            raise ValueError(
                f"sequence length {tokens.shape[1]} exceeds supported block-diff length {self.config.max_seq_len * 2}"
            )

        base_positions = self._position_ids(
            start=0,
            length=seq_len,
            device=tokens.device,
            batch_size=tokens.shape[0],
        )
        positions = torch.cat([base_positions, base_positions], dim=1)
        x = self._embed_with_positions(tokens, positions=positions)
        zero_timesteps = torch.zeros(tokens.shape[0], device=tokens.device, dtype=torch.long)
        if timesteps is None:
            cond = self._time_conditioning(zero_timesteps)
        else:
            if timesteps.shape != noisy_tokens.shape:
                raise ValueError(
                    "attention all-block timestep conditioning expects token-level "
                    f"timesteps with shape {tuple(noisy_tokens.shape)}, got {tuple(timesteps.shape)}"
                )
            noisy_cond = self._time_conditioning(timesteps.reshape(-1)).view(
                tokens.shape[0],
                seq_len,
                self.config.d_model,
            )
            clean_cond = self._time_conditioning(torch.zeros_like(timesteps).reshape(-1)).view(
                tokens.shape[0],
                seq_len,
                self.config.d_model,
            )
            cond = torch.cat([noisy_cond, clean_cond], dim=1)
        attn_mask = build_block_diff_attention_mask(
            seq_len=seq_len,
            block_size=self.config.block_size,
            device=tokens.device,
        )

        for layer_idx, layer in enumerate(self.layers):
            if (
                self.training
                and self.config.activation_checkpointing
                and self.config.activation_checkpoint_every > 0
                and layer_idx % self.config.activation_checkpoint_every == 0
            ):
                def layer_forward(
                    x_in: torch.Tensor,
                    *,
                    layer=layer,
                    cond=cond,
                    attn_mask=attn_mask,
                    context_len=seq_len,
                    positions=positions,
                ) -> torch.Tensor:
                    return layer(
                        x_in,
                        cond=cond,
                        attn_mask=attn_mask,
                        context_len=context_len,
                        write_scale=None,
                        positions=positions,
                    )

                x = checkpoint(layer_forward, x, use_reentrant=False)
            else:
                x = layer(
                    x,
                    cond=cond,
                    attn_mask=attn_mask,
                    context_len=seq_len,
                    write_scale=None,
                    positions=positions,
                )

        # In the BDLM training formulation we predict x0 from the noised xt half.
        # The clean x0 half is auxiliary context under the block-diffusion mask.
        final_cond = cond[:, :seq_len] if cond.dim() == 3 else cond
        return self._finalize_block_hidden(x[:, :seq_len], cond=final_cond)

    def forward_with_trace(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        collect_prefix_states: bool = False,
    ) -> tuple[torch.Tensor, PrefixActivationTrace | None]:
        block_hidden, prefix_trace = self._forward_block_hidden_with_trace(
            context_tokens,
            noisy_tokens,
            timesteps,
            collect_prefix_states=collect_prefix_states,
        )
        return self.project_logits(block_hidden), prefix_trace

    def forward_outputs(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        collect_prefix_states: bool = False,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return denoising logits plus intermediate block-hidden tensors."""
        block_hidden, prefix_trace = self._forward_block_hidden_with_trace(
            context_tokens,
            noisy_tokens,
            timesteps,
            collect_prefix_states=collect_prefix_states,
        )
        outputs = self._project_outputs(block_hidden, project_logits=project_logits)
        if prefix_trace is not None:
            outputs["prefix_trace"] = prefix_trace
        return outputs

    def forward_padded_contexts(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        block_hidden = self._forward_block_hidden_with_padded_contexts(
            context_tokens,
            noisy_tokens,
            timesteps,
            context_lengths=context_lengths,
        )
        return self.project_logits(block_hidden)

    def forward_outputs_padded_contexts(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        block_hidden = self._forward_block_hidden_with_padded_contexts(
            context_tokens,
            noisy_tokens,
            timesteps,
            context_lengths=context_lengths,
        )
        return self._project_outputs(block_hidden, project_logits=project_logits)

    def forward_outputs_padded_contexts_exact_hybrid(
        self,
        context_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        context_lengths: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        block_hidden = self._forward_block_hidden_with_exact_hybrid_all_blocks(
            context_tokens,
            noisy_tokens,
            timesteps,
            context_lengths=context_lengths,
            target_tokens=target_tokens,
        )
        return self._project_outputs(block_hidden, project_logits=project_logits)

    def forward_block_diffusion_baseline(
        self,
        noisy_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        block_hidden = self._forward_block_hidden_with_block_diffusion_mask(
            noisy_tokens,
            target_tokens,
            timesteps,
        )
        return self.project_logits(block_hidden)

    def forward_block_diffusion_baseline_outputs(
        self,
        noisy_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        block_hidden = self._forward_block_hidden_with_block_diffusion_mask(
            noisy_tokens,
            target_tokens,
            timesteps,
        )
        return self._project_outputs(block_hidden, project_logits=project_logits)

    def prefill_prefix_cache(
        self,
        context_tokens: torch.Tensor,
        *,
        detach_cache: bool = True,
        position_offset: int = 0,
        mamba_prefill_chunk_tokens: int | None = None,
        max_context_len: int | None = None,
    ) -> PrefixCache:
        """Scan clean prefix tokens and materialize per-layer cache entries."""
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        if context_tokens.shape[1] > self.config.max_context_tokens:
            raise ValueError(
                f"context length {context_tokens.shape[1]} exceeds configured max_context_tokens {self.config.max_context_tokens}"
            )
        positions = self._position_ids(
            start=position_offset,
            length=context_tokens.shape[1],
            device=context_tokens.device,
            batch_size=context_tokens.shape[0],
        )
        if mamba_prefill_chunk_tokens is None:
            env_chunk = int(os.environ.get("BLOCK_DIFFUSION_MAMBA_PREFILL_CHUNK_TOKENS", "0") or "0")
            if env_chunk > 0:
                mamba_prefill_chunk_tokens = env_chunk
        context_x = self._embed_with_positions(context_tokens, positions=positions)
        caches: list[PrefixLayerCache] = []
        for layer in self.layers:
            layer_device = self._layer_device(layer)
            if context_x.device != layer_device:
                context_x = context_x.to(device=layer_device, non_blocking=True)
            layer_positions = (
                positions.to(device=layer_device, non_blocking=True)
                if positions.device != layer_device
                else positions
            )
            context_x, layer_cache = layer.prefill_context(
                context_x,
                positions=layer_positions,
                detach_cache=detach_cache,
                mamba_prefill_chunk_tokens=mamba_prefill_chunk_tokens,
                max_context_len=max_context_len,
            )
            caches.append(layer_cache)
        return PrefixCache(
            batch_size=context_tokens.shape[0],
            context_len=context_tokens.shape[1],
            layers=caches,
            position_offset=position_offset,
        )

    def append_to_prefix_cache(
        self,
        prefix_cache: PrefixCache,
        context_block_tokens: torch.Tensor,
        *,
        detach_cache: bool = True,
        allow_sliding_window: bool = False,
    ) -> PrefixCache:
        """Append a completed context block to an existing prefix cache."""
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        if context_block_tokens.shape[1] == 0:
            return prefix_cache
        new_context_len = prefix_cache.context_len + context_block_tokens.shape[1]
        overflow = max(0, new_context_len - self.config.max_context_tokens)
        can_slide_attention_cache = (
            allow_sliding_window
            and overflow > 0
            and self.config.position_encoding == "rope"
            and all(layer_cache.mixer_kind in {"attention", "mamba"} for layer_cache in prefix_cache.layers)
        )
        if new_context_len > self.config.max_context_tokens and not can_slide_attention_cache:
            raise ValueError(
                f"appended context length {new_context_len} exceeds configured max_context_tokens "
                f"{self.config.max_context_tokens}"
            )
        positions = self._position_ids(
            start=prefix_cache.position_offset + prefix_cache.context_len,
            length=context_block_tokens.shape[1],
            device=context_block_tokens.device,
            batch_size=context_block_tokens.shape[0],
        )
        context_x = self._embed_with_positions(context_block_tokens, positions=positions)
        old_layers = prefix_cache.layers
        caches: list[PrefixLayerCache] = list(old_layers)
        mutable_release = (
            detach_cache
            and not self.training
            and os.environ.get("BLOCK_DIFFUSION_ATTENTION_MUTABLE_APPEND_CACHE", "1").lower()
            in {"1", "true", "yes", "on"}
        )
        for layer_idx, (layer, layer_cache) in enumerate(zip(self.layers, old_layers, strict=True)):
            layer_device = self._layer_device(layer)
            if context_x.device != layer_device:
                context_x = context_x.to(device=layer_device, non_blocking=True)
            layer_positions = (
                positions.to(device=layer_device, non_blocking=True)
                if positions.device != layer_device
                else positions
            )
            context_x, next_cache = layer.append_context_block_to_cache(
                context_x,
                layer_cache=layer_cache,
                context_len=prefix_cache.context_len,
                max_context_len=self.config.max_context_tokens,
                positions=layer_positions,
                detach_cache=detach_cache,
            )
            if can_slide_attention_cache and next_cache.mixer_kind == "attention":
                if next_cache.attn_k is None or next_cache.attn_v is None:
                    raise RuntimeError("missing attention cache after sliding append")
                next_cache = PrefixLayerCache(
                    mixer_kind="attention",
                    attn_k=next_cache.attn_k[:, :, overflow:].contiguous(),
                    attn_v=next_cache.attn_v[:, :, overflow:].contiguous(),
                )
            caches[layer_idx] = next_cache
            if mutable_release:
                # In inference the input cache is consumed exactly once. Replacing
                # per-layer entries as soon as their append completes keeps peak
                # memory to roughly one old layer plus one new layer instead of
                # holding old and new full-depth K/V caches simultaneously.
                old_layers[layer_idx] = next_cache
        return PrefixCache(
            batch_size=context_block_tokens.shape[0],
            context_len=min(new_context_len, self.config.max_context_tokens),
            layers=caches,
            position_offset=prefix_cache.position_offset + overflow,
        )

    def build_all_block_prefix_caches_v0(self, tokens: torch.Tensor, *, detach_cache: bool = True) -> list[PrefixCache]:
        # This constructs boundary caches for all target blocks in one left-to-right
        # pass. When `detach_cache=True`, the prefix-building pass is treated as a
        # frozen approximation during training; when `False`, gradients are allowed
        # to flow through the cached prefix construction.
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "shared all-block prefix caches are currently only implemented for "
                "ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        if tokens.shape[1] % self.config.block_size != 0:
            raise ValueError(f"sequence length {tokens.shape[1]} is not divisible by block_size {self.config.block_size}")
        block_size = self.config.block_size
        num_blocks = tokens.shape[1] // block_size
        empty_prefix = self.prefill_prefix_cache(tokens[:, :0], detach_cache=detach_cache)
        caches = [empty_prefix]
        running_layers = empty_prefix.layers
        for block_index in range(num_blocks - 1):
            start = block_index * block_size
            end = start + block_size
            positions = self._position_ids(
                start=start,
                length=block_size,
                device=tokens.device,
                batch_size=tokens.shape[0],
            )
            block_x = self._embed_with_positions(tokens[:, start:end], positions=positions)
            next_layers: list[PrefixLayerCache] = []
            for layer, layer_cache in zip(self.layers, running_layers, strict=True):
                block_x, next_layer_cache = layer.append_context_block_to_cache(
                    block_x,
                    layer_cache=layer_cache,
                    positions=positions,
                    detach_cache=detach_cache,
                )
                next_layers.append(next_layer_cache)
            caches.append(PrefixCache(batch_size=tokens.shape[0], context_len=end, layers=next_layers))
            running_layers = next_layers
        return caches

    def build_packed_all_block_prefix_cache_v0(self, tokens: torch.Tensor, *, detach_cache: bool = True) -> PackedPrefixCache:
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "direct packed all-block prefix construction is currently implemented for paper-facing BDLM variants"
            )
        return self.pack_all_block_prefix_caches_v0(
            self.build_all_block_prefix_caches_v0(tokens, detach_cache=detach_cache)
        )

    def pack_all_block_prefix_caches_v0(self, prefix_caches: list[PrefixCache]) -> PackedPrefixCache:
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "packed all-block prefix caches are currently only implemented for "
                "ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        if not prefix_caches:
            raise RuntimeError("cannot pack an empty prefix-cache list")
        context_lengths = torch.cat(
            [
                torch.full(
                    (cache.batch_size,),
                    cache.context_len,
                    dtype=torch.long,
                    device=prefix_caches[0].layers[0].attn_k.device if prefix_caches[0].layers[0].attn_k is not None else next(self.parameters()).device,
                )
                for cache in prefix_caches
            ],
            dim=0,
        )
        packed_layers: list[PackedPrefixLayerCache] = []
        for layer_idx in range(len(prefix_caches[0].layers)):
            mixer_kind = prefix_caches[0].layers[layer_idx].mixer_kind
            if mixer_kind == "attention":
                max_context_len = max(cache.layers[layer_idx].attn_k.shape[2] for cache in prefix_caches)
                packed_k = torch.cat(
                    [
                        F.pad(cache.layers[layer_idx].attn_k, (0, 0, 0, max_context_len - cache.layers[layer_idx].attn_k.shape[2]))
                        for cache in prefix_caches
                    ],
                    dim=0,
                )
                packed_v = torch.cat(
                    [
                        F.pad(cache.layers[layer_idx].attn_v, (0, 0, 0, max_context_len - cache.layers[layer_idx].attn_v.shape[2]))
                        for cache in prefix_caches
                    ],
                    dim=0,
                )
                packed_layers.append(PackedPrefixLayerCache(mixer_kind="attention", attn_k=packed_k, attn_v=packed_v))
            elif mixer_kind == "mamba":
                conv_states = [cache.layers[layer_idx].mamba_cache[0] for cache in prefix_caches]
                target_conv_len = min(state.shape[-1] for state in conv_states)
                packed_conv_state = torch.cat(
                    [state[..., -target_conv_len:] for state in conv_states],
                    dim=0,
                )
                packed_conv_state = packed_conv_state.transpose(1, 2).contiguous().transpose(1, 2)
                packed_ssm_state = torch.cat(
                    [cache.layers[layer_idx].mamba_cache[1] for cache in prefix_caches],
                    dim=0,
                )
                packed_layers.append(
                    PackedPrefixLayerCache(
                        mixer_kind="mamba",
                        mamba_conv_state=packed_conv_state,
                        mamba_ssm_state=packed_ssm_state,
                    )
                )
            else:
                raise RuntimeError(f"packed all-block prefix caches are unsupported for mixer kind {mixer_kind!r}")
        return PackedPrefixCache(
            batch_size=int(context_lengths.numel()),
            context_lengths=context_lengths,
            layers=packed_layers,
        )

    def denoise_block_with_cache(
        self,
        prefix_cache: PrefixCache,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        context_len = prefix_cache.context_len
        block_len = noisy_tokens.shape[1]
        block_positions = self._position_ids(
            start=prefix_cache.position_offset + context_len,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        block_x = self._embed_with_positions(noisy_tokens, positions=block_positions)
        cond = self._time_conditioning(timesteps)
        for layer, layer_cache in zip(self.layers, prefix_cache.layers, strict=True):
            layer_device = self._layer_device(layer)
            if block_x.device != layer_device:
                block_x = block_x.to(device=layer_device, non_blocking=True)
            cond_layer = cond.to(device=layer_device, non_blocking=True) if cond.device != layer_device else cond
            positions_layer = (
                block_positions.to(device=layer_device, non_blocking=True)
                if block_positions.device != layer_device
                else block_positions
            )
            block_x = layer.forward_block_with_cache(
                block_x,
                cond=cond_layer,
                layer_cache=layer_cache,
                max_seqlen=context_len + block_len,
                write_scale=None,
                positions=positions_layer,
            )
        return self.project_logits(self._finalize_block_hidden(block_x, cond=cond))

    def denoise_block_outputs_with_cache(
        self,
        prefix_cache: PrefixCache,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Denoise a current block against a per-example prefix cache."""
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        context_len = prefix_cache.context_len
        block_len = noisy_tokens.shape[1]
        block_positions = self._position_ids(
            start=prefix_cache.position_offset + context_len,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        block_x = self._embed_with_positions(noisy_tokens, positions=block_positions)
        cond = self._time_conditioning(timesteps)
        for layer, layer_cache in zip(self.layers, prefix_cache.layers, strict=True):
            layer_device = self._layer_device(layer)
            if block_x.device != layer_device:
                block_x = block_x.to(device=layer_device, non_blocking=True)
            cond_layer = cond.to(device=layer_device, non_blocking=True) if cond.device != layer_device else cond
            positions_layer = (
                block_positions.to(device=layer_device, non_blocking=True)
                if block_positions.device != layer_device
                else block_positions
            )
            block_x = layer.forward_block_with_cache(
                block_x,
                cond=cond_layer,
                layer_cache=layer_cache,
                max_seqlen=context_len + block_len,
                write_scale=None,
                positions=positions_layer,
            )
        return self._project_outputs(self._finalize_block_hidden(block_x, cond=cond), project_logits=project_logits)

    def denoise_block_outputs_with_packed_cache(
        self,
        packed_cache: PackedPrefixCache,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        project_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Denoise stacked all-block rows against a packed prefix cache."""
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "packed all-block cached denoising is currently only implemented for "
                "ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        context_lengths = packed_cache.context_lengths.to(device=noisy_tokens.device, dtype=torch.long)
        block_len = noisy_tokens.shape[1]
        block_x = self._block_input_embeddings_from_context_lengths(
            context_lengths=context_lengths,
            noisy_tokens=noisy_tokens,
        )
        block_positions = context_lengths.unsqueeze(1) + self._position_ids(
            start=0,
            length=block_len,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        cond = self._time_conditioning(timesteps)
        for layer, layer_cache in zip(self.layers, packed_cache.layers, strict=True):
            layer_device = self._layer_device(layer)
            if block_x.device != layer_device:
                block_x = block_x.to(device=layer_device, non_blocking=True)
            cond_layer = cond.to(device=layer_device, non_blocking=True) if cond.device != layer_device else cond
            context_lengths_layer = (
                context_lengths.to(device=layer_device, non_blocking=True)
                if context_lengths.device != layer_device
                else context_lengths
            )
            positions_layer = (
                block_positions.to(device=layer_device, non_blocking=True)
                if block_positions.device != layer_device
                else block_positions
            )
            block_x = layer.forward_block_with_padded_cache(
                block_x,
                cond=cond_layer,
                layer_cache=layer_cache,
                context_lengths=context_lengths_layer,
                write_scale=None,
                positions=positions_layer,
            )
        return self._project_outputs(self._finalize_block_hidden(block_x, cond=cond), project_logits=project_logits)

    def packed_prefix_training_grad_anchor(self) -> torch.Tensor:
        # The streamed exact-prefix training path touches some frozen
        # context-mixer parameters and leaves explicit zero gradients on them.
        # The packed path skips those modules entirely, so we attach a zero
        # anchor to preserve equivalent optimizer behavior (notably weight
        # decay handling for parameters that should see a zero grad, not None).
        anchor = torch.zeros((), device=next(self.parameters()).device)
        if os.environ.get("BLOCK_DIFFUSION_ANCHOR_ALL_TRAINABLE_PARAMS", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            for param in self.parameters():
                if param.requires_grad:
                    anchor = anchor + param.sum() * 0.0
            return anchor
        for layer in self.layers:
            if getattr(layer, "use_attention", False):
                continue
            context_mixer = getattr(layer.mixer, "context_mixer", None)
            if context_mixer is None:
                continue
            for param in context_mixer.parameters():
                if param.requires_grad:
                    anchor = anchor + param.sum() * 0.0
        return anchor

    def denoise_block_span_with_cache(
        self,
        prefix_cache: PrefixCache,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        span_start: int,
        span_end: int,
    ) -> torch.Tensor:
        """Denoise only a contiguous block span against a cached prefix.

        This is an approximate inference path used for active-set experiments.
        Tokens outside ``[span_start, span_end)`` are treated as frozen and are
        not recomputed in the current denoising step.
        """
        if self.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
            raise RuntimeError(
                "prefix caching is only implemented for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
            )
        block_len = noisy_tokens.shape[1]
        if not (0 <= span_start <= span_end <= block_len):
            raise ValueError(f"invalid span [{span_start}, {span_end}) for block length {block_len}")
        if span_start == 0 and span_end == block_len:
            return self.denoise_block_with_cache(prefix_cache, noisy_tokens, timesteps)
        if span_start == span_end:
            empty_hidden = noisy_tokens.new_zeros(
                noisy_tokens.shape[0],
                0,
                self.config.d_model,
                dtype=self.token_emb.weight.dtype,
            )
            cond = self._time_conditioning(timesteps)
            return self.project_logits(self._finalize_block_hidden(empty_hidden, cond=cond))

        context_len = prefix_cache.context_len
        span_tokens = noisy_tokens[:, span_start:span_end]
        positions = self._position_ids(
            start=prefix_cache.position_offset + context_len + span_start,
            length=span_end - span_start,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        block_x = self._embed_with_positions(span_tokens, positions=positions)
        cond = self._time_conditioning(timesteps)
        for layer, layer_cache in zip(self.layers, prefix_cache.layers, strict=True):
            block_x = layer.forward_block_with_cache(
                block_x,
                cond=cond,
                layer_cache=layer_cache,
                max_seqlen=context_len + block_len,
                write_scale=None,
                positions=positions,
            )
        return self.project_logits(self._finalize_block_hidden(block_x, cond=cond))

    def denoise_block_span_outputs_with_cache(
        self,
        prefix_cache: PrefixCache,
        noisy_tokens: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        span_start: int,
        span_end: int,
    ) -> dict[str, torch.Tensor]:
        if span_start == 0 and span_end == noisy_tokens.shape[1]:
            return self.denoise_block_outputs_with_cache(prefix_cache, noisy_tokens, timesteps)
        context_len = prefix_cache.context_len
        block_len = noisy_tokens.shape[1]
        positions = self._position_ids(
            start=prefix_cache.position_offset + context_len + span_start,
            length=span_end - span_start,
            device=noisy_tokens.device,
            batch_size=noisy_tokens.shape[0],
        )
        span_tokens = noisy_tokens[:, span_start:span_end]
        block_x = self._embed_with_positions(span_tokens, positions=positions)
        cond = self._time_conditioning(timesteps)
        for layer, layer_cache in zip(self.layers, prefix_cache.layers, strict=True):
            block_x = layer.forward_block_with_cache(
                block_x,
                cond=cond,
                layer_cache=layer_cache,
                max_seqlen=context_len + block_len,
                write_scale=None,
                positions=positions,
            )
        return self._project_outputs(self._finalize_block_hidden(block_x, cond=cond))
