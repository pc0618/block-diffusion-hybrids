# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
_torch_compile = torch.compile
if os.environ.get("BLOCK_DIFFUSION_DISABLE_FLA_COMPILE") == "1":
    torch.compile = lambda fn=None, *args, **kwargs: (lambda wrapped: wrapped) if fn is None else fn

try:
    from torch.nn.attention.flex_attention import flex_attention
    FLEX_ATTN_AVAILABLE = True
except ImportError:
    flex_attention = None
    FLEX_ATTN_AVAILABLE = False

if FLEX_ATTN_AVAILABLE:
    _compiled_flex_attention = None
    if os.environ.get("BLOCK_DIFFUSION_DISABLE_COMPILED_FLEX_ATTENTION") != "1":
        try:
            _compiled_flex_attention = _torch_compile(flex_attention)
        except Exception:
            _compiled_flex_attention = None

    def fused_flex_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_mask=None,
    ) -> torch.Tensor:
        fn = _compiled_flex_attention if _compiled_flex_attention is not None else flex_attention
        return fn(q, k, v, block_mask=block_mask)
else:
    fused_flex_attention = None

flash_attn_with_kvcache = None
flash_attn_varlen_qkvpacked_func = None
flash_attn_func = None
if os.environ.get("BLOCK_DIFFUSION_DISABLE_FLASH_ATTN_IMPORT") != "1":
    try:
        from flash_attn import flash_attn_with_kvcache
    except ImportError:
        flash_attn_with_kvcache = None
    try:
        from flash_attn.flash_attn_interface import flash_attn_func, flash_attn_varlen_qkvpacked_func
    except ImportError:
        try:
            from flash_attn import flash_attn_func, flash_attn_varlen_qkvpacked_func
        except ImportError:
            flash_attn_func = None
            flash_attn_varlen_qkvpacked_func = None


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


torch.compile = _torch_compile
NativeMamba2 = None
NativeMamba3 = None
InferenceParams = None
Mamba2Config = None
Mamba2Mixer = None
causal_conv1d_fn = None
mamba_chunk_scan_combined = None
mamba3_siso_combined = None
_MAMBA_IMPORTS_READY = False


class _MambaChunkScanWithStatesFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        boundary_chunk_indices=None,
        D=None,
        z=None,
        dt_bias=None,
        initial_states=None,
        dt_softplus=False,
        dt_limit=(0.0, float("inf")),
    ):
        from mamba_ssm.ops.triton import ssd_combined as ssd

        out, out_x, dt_out, dA_cumsum, states, final_states, *rest = ssd._mamba_chunk_scan_combined_fwd(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            z=z,
            dt_bias=dt_bias,
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
        )
        del dt_out, dA_cumsum, rest
        boundary_states = states if boundary_chunk_indices is None else states.index_select(1, boundary_chunk_indices)
        ctx.save_for_backward(
            out if z is None else out_x,
            x,
            dt,
            A,
            B,
            C,
            D,
            z,
            dt_bias,
            initial_states,
            boundary_chunk_indices,
        )
        ctx.dt_softplus = dt_softplus
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        return out, final_states, boundary_states

    @staticmethod
    def backward(ctx, dout, dfinal_states, dstates_external):
        from mamba_ssm.ops.triton import ssd_combined as ssd

        out, x, dt, A, B, C, D, z, dt_bias, initial_states, boundary_chunk_indices = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        batch, seqlen, nheads, headdim = x.shape
        _, _, ngroups, dstate = B.shape
        dB_given = torch.empty_like(B)
        dC_given = torch.empty_like(C)
        ddt_given = torch.empty_like(dt)

        dt_in = dt.clone()
        dA_cumsum, dt = ssd._chunk_cumsum_fwd(
            dt_in,
            A,
            ctx.chunk_size,
            dt_bias=dt_bias,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
        )
        CB = ssd._bmm_chunk_fwd(C, B, ctx.chunk_size, output_dtype=torch.float32)
        states = ssd._chunk_state_fwd(B, x, dt, dA_cumsum, states_in_fp32=True)
        states, _ = ssd._state_passing_fwd(
            ssd.rearrange(states, "... p n -> ... (p n)"),
            dA_cumsum[:, :, :, -1],
            initial_states=ssd.rearrange(initial_states, "... p n -> ... (p n)")
            if initial_states is not None
            else None,
            chunk_size=ctx.chunk_size,
        )
        states = ssd.rearrange(states, "... (p n) -> ... p n", n=dstate)

        if z is not None:
            dz, dout, dD, *rest = ssd._chunk_scan_bwd_dz(
                x,
                z,
                out,
                dout,
                chunk_size=ctx.chunk_size,
                has_ddAcs=False,
                D=D,
                recompute_output=False,
            )
            del rest
        else:
            dz = None

        dstates = ssd._chunk_scan_bwd_dstates(C, dA_cumsum, dout, dtype=states.dtype)
        if dstates_external is not None:
            dstates_external = dstates_external.to(dstates.dtype)
            if boundary_chunk_indices is None:
                dstates = dstates + dstates_external
            else:
                # Only boundary states are returned to the all-block caller. Do not
                # materialize a full [batch, chunks, heads, ...] gradient buffer
                # just to scatter those selected gradients back into the scan.
                dstates.index_add_(1, boundary_chunk_indices, dstates_external)
        dstates, ddA_chunk_cumsum, dinitial_states, states = ssd._state_passing_bwd(
            ssd.rearrange(states, "... p n -> ... (p n)"),
            dA_cumsum[:, :, :, -1],
            ssd.rearrange(dstates, "... p n -> ... (p n)"),
            dfinal_states=ssd.rearrange(dfinal_states, "... p n -> ... (p n)")
            if dfinal_states is not None
            else None,
            has_initial_states=initial_states is not None,
            dstates_dtype=x.dtype,
            states_dtype=x.dtype,
            chunk_size=ctx.chunk_size,
        )
        states = ssd.rearrange(states, "... (p n) -> ... p n", n=dstate)
        dstates = ssd.rearrange(dstates, "... (p n) -> ... p n", n=dstate)
        dinitial_states = (
            ssd.rearrange(dinitial_states, "... (p n) -> ... p n", n=dstate)
            if dinitial_states is not None
            else None
        )

        dx, ddt, dD_from_x = ssd._chunk_scan_chunk_state_bwd_dx(
            x,
            dt,
            dA_cumsum,
            B,
            CB,
            dout,
            dstates,
            D=D,
        )
        dB, ddA_next = ssd._chunk_state_bwd_db(x, dt, dA_cumsum, dstates, B=B, ngroups=ngroups)
        dC, ddA_cumsum_prev = ssd._chunk_scan_bwd_dC(states.to(x.dtype), dA_cumsum, dout, C=C, ngroups=ngroups)
        dCB = ssd._chunk_scan_bwd_dcb(x, dt, dA_cumsum, dout, ngroups=ngroups).to(CB.dtype)
        ssd._bmm_chunk_bwd(C, dCB, residual=dB, out=dB_given)
        ssd._bmm_chunk_bwd(B, ssd.rearrange(dCB, "... l s -> ... s l"), residual=dC, out=dC_given)
        if z is None:
            dD = dD_from_x

        ddA_cumsum_prev[..., -1] += ddA_chunk_cumsum
        ddA_prev = ddA_cumsum_prev.flip([-1]).cumsum(dim=-1).flip([-1])
        ddA = ssd._chunk_scan_bwd_ddAcs_stable(x, dt, dA_cumsum, dout, CB)
        ddA += ddA_next + ddA_prev
        ddt_given, dA, ddt_bias = ssd._chunk_cumsum_bwd(
            ddA,
            ddt,
            dt_in,
            A,
            dt_bias=dt_bias,
            dt_softplus=ctx.dt_softplus,
            dt_limit=ctx.dt_limit,
            ddt=ddt_given,
        )
        return (
            dx,
            ddt_given,
            dA,
            dB_given,
            dC_given,
            None,
            None,
            dD,
            dz,
            ddt_bias,
            dinitial_states,
            None,
            None,
        )


def _mamba_chunk_scan_combined_with_states(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    chunk_size: int,
    boundary_chunk_indices: torch.Tensor | None,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _MambaChunkScanWithStatesFn.apply(
        x,
        dt,
        A,
        B,
        C,
        chunk_size,
        boundary_chunk_indices,
        D,
        z,
        dt_bias,
        initial_states,
        dt_softplus,
        dt_limit,
    )


def _ensure_mamba_imports() -> None:
    global NativeMamba2
    global NativeMamba3
    global InferenceParams
    global Mamba2Config
    global Mamba2Mixer
    global causal_conv1d_fn
    global mamba_chunk_scan_combined
    global mamba3_siso_combined
    global _MAMBA_IMPORTS_READY
    if _MAMBA_IMPORTS_READY:
        return
    _MAMBA_IMPORTS_READY = True
    if os.environ.get("BLOCK_DIFFUSION_DISABLE_MAMBA_IMPORT") == "1":
        return
    if os.environ.get("BLOCK_DIFFUSION_DISABLE_NATIVE_MAMBA_IMPORT") != "1":
        try:
            from mamba_ssm import Mamba2 as NativeMamba2
        except ImportError:
            NativeMamba2 = None
        try:
            from mamba_ssm import Mamba3 as NativeMamba3
        except ImportError:
            NativeMamba3 = None
        try:
            from mamba_ssm.utils.generation import InferenceParams
        except ImportError:
            InferenceParams = None
        try:
            from causal_conv1d import causal_conv1d_fn
        except ImportError:
            causal_conv1d_fn = None
        try:
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
        except ImportError:
            mamba_chunk_scan_combined = None
        try:
            from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
        except ImportError:
            mamba3_siso_combined = None
    try:
        from transformers import Mamba2Config
        from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer
    except ImportError:
        Mamba2Config = None
        Mamba2Mixer = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class TimestepEmbedding(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.hidden_dim // 2
        device = timesteps.device
        freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1))
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if emb.shape[-1] < self.hidden_dim:
            emb = F.pad(emb, (0, self.hidden_dim - emb.shape[-1]))
        emb = emb.to(self.proj[0].weight.dtype)
        return self.proj(emb)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float, dropout: float):
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdaLN(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.proj(cond).chunk(6, dim=-1)
        return shift1, scale1, gate1, shift2, scale2, gate2


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    even = x[..., ::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(start_dim=-2)


def apply_rotary_embeddings(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    positions: torch.Tensor | None,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if positions is None:
        return q, k
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"RoPE expects an even head dimension, got {q.shape[-1]}")
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    if positions.dim() != 2:
        raise ValueError(f"RoPE positions must have shape [batch, seq], got {tuple(positions.shape)}")
    if positions.shape[-1] != q.shape[2]:
        raise ValueError(
            f"RoPE positions length {positions.shape[-1]} does not match attention sequence length {q.shape[2]}"
        )
    half_dim = q.shape[-1] // 2
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(half_dim, device=q.device, dtype=torch.float32)
            / max(half_dim, 1)
        )
    )
    angles = positions.to(device=q.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=-1).to(dtype=q.dtype).unsqueeze(1)
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=-1).to(dtype=q.dtype).unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class AttentionMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        position_encoding: str = "absolute",
        rope_theta: float = 10_000.0,
        normalize_qk: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.position_encoding = position_encoding
        self.rope_theta = rope_theta
        self.normalize_qk = normalize_qk
        if self.position_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE attention requires an even head dimension, got {self.head_dim}")

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, width = x.shape
        q, k, v = self.project_qkv(x, positions=positions)
        if FLEX_ATTN_AVAILABLE and attn_mask is not None and not isinstance(attn_mask, torch.Tensor):
            y = fused_flex_attention(q, k, v, block_mask=attn_mask)
        elif self._use_flash_qkvpacked(attn_mask=attn_mask):
            y = self._flash_qkvpacked_attention(q, k, v, causal=False)
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        y = y.transpose(1, 2).reshape(batch, seq_len, width)
        return self.out(y)

    def project_qkv(
        self,
        x: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.position_encoding == "rope":
            q, k = apply_rotary_embeddings(q, k, positions=positions, theta=self.rope_theta)
        if self.normalize_qk:
            q = F.normalize(q.float(), dim=-1).to(v.dtype)
            k = F.normalize(k.float(), dim=-1).to(v.dtype)
        return q, k, v

    def _use_flash_qkvpacked(self, *, attn_mask: torch.Tensor | None) -> bool:
        return (
            flash_attn_varlen_qkvpacked_func is not None
            and attn_mask is None
            and (not self.training or self.dropout == 0.0)
            and _env_flag("BLOCK_DIFFUSION_ATTENTION_FLASH_QKVPACKED", default=True)
        )

    def _use_flash_denoise(self) -> bool:
        return (
            flash_attn_func is not None
            and (not self.training or self.dropout == 0.0)
            and _env_flag("BLOCK_DIFFUSION_ATTENTION_FLASH_DENOISE", default=True)
        )

    def _flash_qkvpacked_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        if flash_attn_varlen_qkvpacked_func is None:
            raise RuntimeError("flash_attn_varlen_qkvpacked_func is unavailable")
        batch, heads, seq_len, head_dim = q.shape
        qkv = torch.stack((q, k, v), dim=2)
        qkv = qkv.permute(0, 3, 2, 1, 4).reshape(batch * seq_len, 3, heads, head_dim).contiguous()
        cu_seqlens = torch.arange(
            0,
            (batch + 1) * seq_len,
            step=seq_len,
            dtype=torch.int32,
            device=q.device,
        )
        y = flash_attn_varlen_qkvpacked_func(
            qkv,
            cu_seqlens,
            seq_len,
            0.0,
            causal=causal,
        )
        return y.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)

    def _flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        if flash_attn_func is None:
            raise RuntimeError("flash_attn_func is unavailable")
        y = flash_attn_func(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            dropout_p=0.0,
            causal=causal,
        )
        return y.transpose(1, 2)

    def _append_attention_key_tiled(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        valid_context_len: int,
        block_len: int,
        tile_tokens: int,
    ) -> torch.Tensor:
        """Exact append attention with online softmax over key tiles.

        Flash SDPA can fail at 128k cache lengths on the small append query
        (Q=block size). This keeps the same causal-prefix semantics while
        bounding the largest QK tile and avoiding a single huge SDPA launch.
        """
        if self.training and self.dropout > 0:
            raise RuntimeError("key-tiled append attention does not implement dropout")
        batch, heads, query_len, head_dim = q.shape
        total_keys = k.shape[2]
        if query_len != block_len:
            raise ValueError(f"expected query_len={block_len}, got {query_len}")
        tile_tokens = max(1, int(tile_tokens))
        q_f = q.float()
        scale = 1.0 / math.sqrt(float(head_dim))
        row_max = torch.full(
            (batch, heads, query_len, 1),
            -torch.inf,
            dtype=torch.float32,
            device=q.device,
        )
        row_sum = torch.zeros((batch, heads, query_len, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((batch, heads, query_len, head_dim), dtype=torch.float32, device=q.device)
        query_positions = torch.arange(query_len, device=q.device).view(1, 1, query_len, 1)

        for start in range(0, total_keys, tile_tokens):
            end = min(start + tile_tokens, total_keys)
            key_positions = torch.arange(start, end, device=q.device).view(1, 1, 1, end - start)
            k_tile = k[:, :, start:end].float()
            v_tile = v[:, :, start:end].float()
            scores = torch.matmul(q_f, k_tile.transpose(-2, -1)) * scale
            if end > valid_context_len:
                valid = (key_positions < valid_context_len) | (
                    (key_positions - valid_context_len) <= query_positions
                )
                scores = scores.masked_fill(~valid, -torch.inf)

            tile_max = scores.max(dim=-1, keepdim=True).values
            next_max = torch.maximum(row_max, tile_max)
            prev_scale = torch.where(torch.isfinite(row_max), torch.exp(row_max - next_max), 0.0)
            scores.sub_(next_max).exp_()
            probs = scores
            acc = acc * prev_scale + torch.matmul(probs, v_tile)
            row_sum = row_sum * prev_scale + probs.sum(dim=-1, keepdim=True)
            row_max = next_max

        return (acc / row_sum.clamp_min(1e-20)).to(q.dtype)

    def _append_attention_key_tiled_split(
        self,
        q: torch.Tensor,
        context_k: torch.Tensor,
        context_v: torch.Tensor,
        block_k: torch.Tensor,
        block_v: torch.Tensor,
        *,
        valid_context_len: int,
        block_len: int,
        tile_tokens: int,
    ) -> torch.Tensor:
        """Exact append attention without materializing context+block K/V."""
        if self.training and self.dropout > 0:
            raise RuntimeError("key-tiled append attention does not implement dropout")
        batch, heads, query_len, head_dim = q.shape
        if query_len != block_len:
            raise ValueError(f"expected query_len={block_len}, got {query_len}")
        context_k = context_k[:, :, :valid_context_len]
        context_v = context_v[:, :, :valid_context_len]
        total_keys = valid_context_len + block_len
        tile_tokens = max(1, int(tile_tokens))
        q_f = q.float()
        scale = 1.0 / math.sqrt(float(head_dim))
        row_max = torch.full(
            (batch, heads, query_len, 1),
            -torch.inf,
            dtype=torch.float32,
            device=q.device,
        )
        row_sum = torch.zeros((batch, heads, query_len, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((batch, heads, query_len, head_dim), dtype=torch.float32, device=q.device)
        query_positions = torch.arange(query_len, device=q.device).view(1, 1, query_len, 1)

        for start in range(0, total_keys, tile_tokens):
            end = min(start + tile_tokens, total_keys)
            if end <= valid_context_len:
                k_tile = context_k[:, :, start:end].float()
                v_tile = context_v[:, :, start:end].float()
                key_positions = None
            elif start >= valid_context_len:
                block_start = start - valid_context_len
                block_end = end - valid_context_len
                k_tile = block_k[:, :, block_start:block_end].float()
                v_tile = block_v[:, :, block_start:block_end].float()
                key_positions = torch.arange(start, end, device=q.device).view(1, 1, 1, end - start)
            else:
                context_part_k = context_k[:, :, start:valid_context_len]
                context_part_v = context_v[:, :, start:valid_context_len]
                block_end = end - valid_context_len
                k_tile = torch.cat([context_part_k, block_k[:, :, :block_end]], dim=2).float()
                v_tile = torch.cat([context_part_v, block_v[:, :, :block_end]], dim=2).float()
                key_positions = torch.arange(start, end, device=q.device).view(1, 1, 1, end - start)
            scores = torch.matmul(q_f, k_tile.transpose(-2, -1)) * scale
            if key_positions is not None:
                valid = (key_positions < valid_context_len) | (
                    (key_positions - valid_context_len) <= query_positions
                )
                scores = scores.masked_fill(~valid, -torch.inf)

            tile_max = scores.max(dim=-1, keepdim=True).values
            next_max = torch.maximum(row_max, tile_max)
            prev_scale = torch.where(torch.isfinite(row_max), torch.exp(row_max - next_max), 0.0)
            scores.sub_(next_max).exp_()
            probs = scores
            acc = acc * prev_scale + torch.matmul(probs, v_tile)
            row_sum = row_sum * prev_scale + probs.sum(dim=-1, keepdim=True)
            row_max = next_max

        return (acc / row_sum.clamp_min(1e-20)).to(q.dtype)

    def _denoise_attention_key_tiled_split(
        self,
        q: torch.Tensor,
        context_k: torch.Tensor,
        context_v: torch.Tensor,
        block_k: torch.Tensor,
        block_v: torch.Tensor,
        *,
        tile_tokens: int,
    ) -> torch.Tensor:
        """Exact block-denoising attention without materializing context+block K/V.

        Unlike append/prefix-update attention, active-block denoising can see the
        full noisy current block. The split path therefore applies no causal mask;
        it only streams over the same keys that the concatenated SDPA path would
        have consumed.
        """
        if self.training and self.dropout > 0:
            raise RuntimeError("key-tiled denoise attention does not implement dropout")
        batch, heads, query_len, head_dim = q.shape
        total_keys = context_k.shape[2] + block_k.shape[2]
        tile_tokens = max(1, int(tile_tokens))
        q_f = q.float()
        scale = 1.0 / math.sqrt(float(head_dim))
        row_max = torch.full(
            (batch, heads, query_len, 1),
            -torch.inf,
            dtype=torch.float32,
            device=q.device,
        )
        row_sum = torch.zeros((batch, heads, query_len, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((batch, heads, query_len, head_dim), dtype=torch.float32, device=q.device)

        def consume(k_source: torch.Tensor, v_source: torch.Tensor) -> None:
            nonlocal row_max, row_sum, acc
            key_count = k_source.shape[2]
            for start in range(0, key_count, tile_tokens):
                end = min(start + tile_tokens, key_count)
                k_tile = k_source[:, :, start:end].float()
                v_tile = v_source[:, :, start:end].float()
                scores = torch.matmul(q_f, k_tile.transpose(-2, -1)) * scale
                tile_max = scores.max(dim=-1, keepdim=True).values
                next_max = torch.maximum(row_max, tile_max)
                prev_scale = torch.where(torch.isfinite(row_max), torch.exp(row_max - next_max), 0.0)
                scores.sub_(next_max).exp_()
                acc = acc * prev_scale + torch.matmul(scores, v_tile)
                row_sum = row_sum * prev_scale + scores.sum(dim=-1, keepdim=True)
                row_max = next_max

        if context_k.shape[2] > 0:
            consume(context_k, context_v)
        consume(block_k, block_v)
        if total_keys == 0:
            return torch.zeros_like(q)
        return (acc / row_sum.clamp_min(1e-20)).to(q.dtype)

    def _append_attention_flash_kvcache(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_k: torch.Tensor,
        block_v: torch.Tensor,
        *,
        valid_context_len: int,
    ) -> torch.Tensor:
        """Append a clean block to an attention prefix cache with FlashAttention.

        The persistent cache contains only clean prefix K/V. FlashAttention appends
        the new clean block K/V in-place at ``valid_context_len`` and computes
        causal attention for the appended block, matching the existing
        prefix-plus-causal-current-block append semantics.
        """
        if flash_attn_with_kvcache is None:
            raise RuntimeError("flash_attn_with_kvcache is unavailable")
        if self.training and self.dropout > 0:
            raise RuntimeError("flash_attn_with_kvcache append path does not implement dropout")
        batch, heads, query_len, head_dim = q.shape
        if k_cache.shape != v_cache.shape:
            raise ValueError("attention K/V cache shapes must match")
        if k_cache.shape[0] != batch or k_cache.shape[1] != heads or k_cache.shape[3] != head_dim:
            raise ValueError(
                "attention K/V cache must have shape [batch, heads, capacity, head_dim], "
                f"got {tuple(k_cache.shape)} for q={tuple(q.shape)}"
            )
        if k_cache.shape[2] < valid_context_len + query_len:
            raise ValueError("attention K/V cache capacity is too small for FlashAttention append")
        q_flash = q.transpose(1, 2)
        k_cache_flash = k_cache.transpose(1, 2)
        v_cache_flash = v_cache.transpose(1, 2)
        block_k_flash = block_k.transpose(1, 2)
        block_v_flash = block_v.transpose(1, 2)
        cache_seqlens = torch.full(
            (batch,),
            int(valid_context_len),
            dtype=torch.int32,
            device=q.device,
        )
        y = flash_attn_with_kvcache(
            q_flash,
            k_cache_flash,
            v_cache_flash,
            block_k_flash,
            block_v_flash,
            cache_seqlens=cache_seqlens,
            causal=True,
        )
        return y.transpose(1, 2)

    def prefill_context(
        self,
        context_x: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        detach_cache: bool = True,
        max_context_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_prealloc_initial = (
            detach_cache
            and not self.training
            and max_context_len is not None
            and int(max_context_len) >= context_x.shape[1]
            and os.environ.get("BLOCK_DIFFUSION_ATTENTION_PREALLOC_INITIAL_CACHE", "1").lower()
            in {"1", "true", "yes", "on"}
        )
        if context_x.shape[1] == 0:
            capacity = int(max_context_len) if use_prealloc_initial else 0
            cache_dtype = context_x.dtype
            if context_x.device.type == "cuda" and torch.is_autocast_enabled():
                cache_dtype = torch.get_autocast_gpu_dtype()
            empty = torch.empty(
                context_x.shape[0],
                self.n_heads,
                capacity,
                self.head_dim,
                device=context_x.device,
                dtype=cache_dtype,
            )
            return context_x, empty, empty
        seq_len = context_x.shape[1]
        q, k, v = self.project_qkv(context_x, positions=positions)
        if self._use_flash_qkvpacked(attn_mask=None):
            y = self._flash_qkvpacked_attention(q, k, v, causal=True)
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        y = y.transpose(1, 2).reshape(context_x.shape[0], seq_len, context_x.shape[-1])
        if detach_cache:
            if not self.training and not torch.is_grad_enabled():
                k = k.detach()
                v = v.detach()
            else:
                k = k.detach().clone()
                v = v.detach().clone()
        elif self.training or torch.is_grad_enabled():
            k = k.clone()
            v = v.clone()
        if use_prealloc_initial and k.shape[2] < int(max_context_len):
            capacity = int(max_context_len)
            k_cache = k.new_empty(k.shape[0], k.shape[1], capacity, k.shape[3])
            v_cache = v.new_empty(v.shape[0], v.shape[1], capacity, v.shape[3])
            k_cache[:, :, :seq_len].copy_(k)
            v_cache[:, :, :seq_len].copy_(v)
            k = k_cache
            v = v_cache
        return self.out(y), k, v

    def forward_block_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        context_k: torch.Tensor,
        context_v: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if block_x.shape[1] == 0:
            return block_x
        batch, block_len, width = block_x.shape
        q, block_k, block_v = self.project_qkv(block_x, positions=positions)
        denoise_tile_threshold = int(
            os.environ.get("BLOCK_DIFFUSION_ATTENTION_DENOISE_KEY_TILE_THRESHOLD", "0") or "0"
        )
        denoise_tile_tokens = int(
            os.environ.get("BLOCK_DIFFUSION_ATTENTION_DENOISE_KEY_TILE_TOKENS", "4096") or "0"
        )
        use_key_tiled_denoise = (
            not self.training
            and denoise_tile_tokens > 0
            and denoise_tile_threshold > 0
            and context_k.shape[2] + block_len >= denoise_tile_threshold
        )
        if use_key_tiled_denoise:
            y = self._denoise_attention_key_tiled_split(
                q,
                context_k,
                context_v,
                block_k,
                block_v,
                tile_tokens=denoise_tile_tokens,
            )
        elif context_k.shape[2] == 0:
            k = block_k
            v = block_v
            if self._use_flash_qkvpacked(attn_mask=None):
                y = self._flash_qkvpacked_attention(q, k, v, causal=False)
            else:
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
        else:
            k = torch.cat([context_k, block_k], dim=2)
            v = torch.cat([context_v, block_v], dim=2)
            if self._use_flash_denoise():
                y = self._flash_attention(q, k, v, causal=False)
            else:
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
        y = y.transpose(1, 2).reshape(batch, block_len, width)
        return self.out(y)

    def forward_block_from_padded_cache(
        self,
        block_x: torch.Tensor,
        *,
        context_k: torch.Tensor,
        context_v: torch.Tensor,
        context_lengths: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if block_x.shape[1] == 0:
            return block_x
        batch, block_len, width = block_x.shape
        q, block_k, block_v = self.project_qkv(block_x, positions=positions)
        max_context_len = context_k.shape[2]
        batch_chunk = int(os.environ.get("BLOCK_DIFFUSION_HYBRID_ATTENTION_PACKED_BATCH_CHUNK", "0") or "0")
        if batch_chunk <= 0 or batch <= batch_chunk:
            batch_chunk = batch

        outputs: list[torch.Tensor] = []
        context_range = torch.arange(max_context_len, device=block_x.device).unsqueeze(0)
        for start in range(0, batch, batch_chunk):
            end = min(start + batch_chunk, batch)
            q_chunk = q[start:end]
            k_chunk = torch.cat([context_k[start:end], block_k[start:end]], dim=2)
            v_chunk = torch.cat([context_v[start:end], block_v[start:end]], dim=2)
            lengths = context_lengths[start:end].to(device=block_x.device, dtype=torch.long)
            valid_context = context_range[:, :max_context_len].lt(lengths.unsqueeze(1))
            context_mask = valid_context[:, None, None, :].expand(-1, 1, block_len, -1)
            block_mask = torch.ones(
                end - start,
                1,
                block_len,
                block_len,
                dtype=torch.bool,
                device=block_x.device,
            )
            attn_mask = torch.cat([context_mask, block_mask], dim=-1)
            outputs.append(
                F.scaled_dot_product_attention(
                    q_chunk,
                    k_chunk,
                    v_chunk,
                    attn_mask=attn_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            )
        y = torch.cat(outputs, dim=0)
        y = y.transpose(1, 2).reshape(batch, block_len, width)
        return self.out(y)

    def append_context_block_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        context_k: torch.Tensor,
        context_v: torch.Tensor,
        context_len: int | None = None,
        max_context_len: int | None = None,
        positions: torch.Tensor | None = None,
        detach_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if block_x.shape[1] == 0:
            return block_x, context_k, context_v
        batch, block_len, width = block_x.shape
        q, block_k, block_v = self.project_qkv(block_x, positions=positions)
        valid_context_len = context_k.shape[2] if context_len is None else int(context_len)
        use_prealloc_append = (
            detach_cache
            and not self.training
            and max_context_len is not None
            and int(max_context_len) >= valid_context_len + block_len
            and os.environ.get("BLOCK_DIFFUSION_ATTENTION_PREALLOC_APPEND_CACHE", "1").lower()
            in {"1", "true", "yes", "on"}
        )
        total_keys = valid_context_len + block_len
        tile_threshold = int(os.environ.get("BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD", "65536") or "0")
        tile_tokens = int(os.environ.get("BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_TOKENS", "4096") or "0")
        use_key_tiled_append = (
            not self.training
            and tile_tokens > 0
            and tile_threshold > 0
            and total_keys >= tile_threshold
        )
        use_flash_kvcache_append = (
            use_prealloc_append
            and not self.training
            and flash_attn_with_kvcache is not None
            and _env_flag("BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND", default=True)
        )
        if use_prealloc_append:
            capacity = int(max_context_len)
            if context_k.shape[2] < capacity:
                k_cache = context_k.new_empty(batch, self.n_heads, capacity, self.head_dim)
                v_cache = context_v.new_empty(batch, self.n_heads, capacity, self.head_dim)
                if valid_context_len > 0:
                    k_cache[:, :, :valid_context_len].copy_(context_k[:, :, :valid_context_len])
                    v_cache[:, :, :valid_context_len].copy_(context_v[:, :, :valid_context_len])
            else:
                k_cache = context_k
                v_cache = context_v
            new_context_len = valid_context_len + block_len
            if not use_flash_kvcache_append:
                k_cache[:, :, valid_context_len:new_context_len].copy_(block_k)
                v_cache[:, :, valid_context_len:new_context_len].copy_(block_v)
            k = k_cache[:, :, :new_context_len]
            v = v_cache[:, :, :new_context_len]
        else:
            context_k = context_k[:, :, :valid_context_len]
            context_v = context_v[:, :, :valid_context_len]
            if use_key_tiled_append:
                k = None
                v = None
            else:
                k = torch.cat([context_k, block_k], dim=2)
                v = torch.cat([context_v, block_v], dim=2)
        if use_flash_kvcache_append:
            y = self._append_attention_flash_kvcache(
                q,
                k_cache,
                v_cache,
                block_k,
                block_v,
                valid_context_len=valid_context_len,
            )
        elif use_key_tiled_append:
            if use_prealloc_append:
                y = self._append_attention_key_tiled(
                    q,
                    k,
                    v,
                    valid_context_len=valid_context_len,
                    block_len=block_len,
                    tile_tokens=tile_tokens,
                )
            else:
                y = self._append_attention_key_tiled_split(
                    q,
                    context_k,
                    context_v,
                    block_k,
                    block_v,
                    valid_context_len=valid_context_len,
                    block_len=block_len,
                    tile_tokens=tile_tokens,
                )
                k = torch.cat([context_k, block_k], dim=2)
                v = torch.cat([context_v, block_v], dim=2)
        else:
            causal_block = torch.tril(torch.ones(block_len, block_len, dtype=torch.bool, device=block_x.device))
            attn_mask = torch.ones(block_len, total_keys, dtype=torch.bool, device=block_x.device)
            attn_mask[:, valid_context_len:] = causal_block
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        y = y.transpose(1, 2).reshape(batch, block_len, width)
        if use_prealloc_append:
            k = k_cache
            v = v_cache
        elif detach_cache:
            if self.training:
                k = k.detach().clone()
                v = v.detach().clone()
            else:
                k = k.detach()
                v = v.detach()
        else:
            k = k.clone()
            v = v.clone()
        return self.out(y), k, v


class BlockAttentionMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        position_encoding: str = "absolute",
        rope_theta: float = 10_000.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.position_encoding = position_encoding
        self.rope_theta = rope_theta
        if self.position_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE attention requires an even head dimension, got {self.head_dim}")

    def forward(
        self,
        x: torch.Tensor,
        *,
        context_len: int,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        block = x[:, context_len:]
        batch, total_len, width = x.shape
        block_len = block.shape[1]
        q = self.q_proj(block).view(batch, block_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, total_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, total_len, self.n_heads, self.head_dim).transpose(1, 2)
        if self.position_encoding == "rope":
            if positions is None:
                raise ValueError("RoPE block attention requires positions")
            q, _ = apply_rotary_embeddings(
                q,
                q,
                positions=positions[:, context_len:],
                theta=self.rope_theta,
            )
            k, _ = apply_rotary_embeddings(
                k,
                k,
                positions=positions,
                theta=self.rope_theta,
            )
        q = F.normalize(q.float(), dim=-1).to(v.dtype)
        k = F.normalize(k.float(), dim=-1).to(v.dtype)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).reshape(batch, block_len, width)
        return self.out(y)


class LocalBlockAttentionMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        position_encoding: str = "absolute",
        rope_theta: float = 10_000.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.position_encoding = position_encoding
        self.rope_theta = rope_theta
        if self.position_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE attention requires an even head dimension, got {self.head_dim}")

    def forward(self, x: torch.Tensor, *, positions: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, width = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.position_encoding == "rope":
            q, k = apply_rotary_embeddings(q, k, positions=positions, theta=self.rope_theta)
        q = F.normalize(q.float(), dim=-1).to(v.dtype)
        k = F.normalize(k.float(), dim=-1).to(v.dtype)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).reshape(batch, seq_len, width)
        return self.out(y)


class BidirectionalMambaMixer(nn.Module):
    """DiffuMamba-style bidirectional Mamba with additive fusion."""

    def __init__(self, d_model: int, *, d_state: int, d_conv: int, expand: int, chunk_size: int):
        super().__init__()
        self.forward_mixer, self.backward_mixer, self.backend = _build_mamba_pair(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            chunk_size=chunk_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        context_len: int,
        write_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del context_len, write_scale
        x = x.contiguous()
        forward_y = _mamba_mixer_forward(self.forward_mixer, x, backend=self.backend)
        # Native mamba_ssm kernels reject the non-contiguous stride pattern from torch.flip.
        backward_x = torch.flip(x, dims=(1,)).contiguous()
        backward_raw = _mamba_mixer_forward(self.backward_mixer, backward_x, backend=self.backend)
        backward_y = torch.flip(backward_raw, dims=(1,))
        return forward_y + backward_y


def _build_mamba_pair(
    *,
    d_model: int,
    d_state: int,
    d_conv: int,
    expand: int,
    chunk_size: int,
) -> tuple[nn.Module, nn.Module, str]:
    _ensure_mamba_imports()
    prefer_transformers = os.environ.get("BLOCK_DIFFUSION_FORCE_TRANSFORMERS_MAMBA") == "1"
    require_native = os.environ.get("BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA") == "1"
    log_backend = os.environ.get("BLOCK_DIFFUSION_LOG_MAMBA_BACKEND") == "1"
    requested_backend = os.environ.get("BLOCK_DIFFUSION_MAMBA_BACKEND", "mamba2").lower()
    if requested_backend in {"3", "mamba3", "mamba-3"}:
        if NativeMamba3 is None:
            raise RuntimeError("BLOCK_DIFFUSION_MAMBA_BACKEND=mamba3 but mamba_ssm.Mamba3 is unavailable")
        headdim = int(os.environ.get("BLOCK_DIFFUSION_MAMBA3_HEADDIM", "64") or "64")
        is_mimo = os.environ.get("BLOCK_DIFFUSION_MAMBA3_MIMO", "0").lower() in {"1", "true", "yes", "on"}
        mimo_rank = int(os.environ.get("BLOCK_DIFFUSION_MAMBA3_MIMO_RANK", "4") or "4")
        is_outproj_norm = os.environ.get("BLOCK_DIFFUSION_MAMBA3_OUTPROJ_NORM", "0").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if log_backend:
            print("block_diffusion mamba backend: mamba3", flush=True)
        kwargs = {
            "d_model": d_model,
            "d_state": d_state,
            "expand": expand,
            "headdim": headdim,
            "is_mimo": is_mimo,
            "mimo_rank": mimo_rank,
            "chunk_size": chunk_size,
            "is_outproj_norm": is_outproj_norm,
        }
        return NativeMamba3(**kwargs), NativeMamba3(**kwargs), "mamba3"
    use_native = NativeMamba2 is not None and not prefer_transformers and torch.cuda.is_available()
    if use_native:
        if log_backend:
            print("block_diffusion mamba backend: mamba_ssm", flush=True)
        return (
            NativeMamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                chunk_size=chunk_size,
            ),
            NativeMamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                chunk_size=chunk_size,
            ),
            "mamba_ssm",
        )
    if require_native:
        raise RuntimeError(
            "BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA=1 but native mamba_ssm is unavailable. "
            f"NativeMamba2={NativeMamba2 is not None}, "
            f"NativeMamba3={NativeMamba3 is not None}, "
            f"prefer_transformers={prefer_transformers}, cuda_available={torch.cuda.is_available()}."
        )
    if Mamba2Config is None or Mamba2Mixer is None:
        raise ImportError("DiffuMamba variants require either `mamba-ssm` or transformers with Mamba2 support.")
    expanded_width = d_model * expand
    if expanded_width % 64 != 0:
        raise ValueError(f"DiffuMamba currently expects d_model * expand divisible by 64, got {d_model} * {expand}")
    config = Mamba2Config(
        hidden_size=d_model,
        num_heads=expanded_width // 64,
        head_dim=64,
        state_size=d_state,
        n_groups=1,
        conv_kernel=d_conv,
        expand=expand,
        chunk_size=chunk_size,
        use_cache=False,
    )
    forward_mixer = Mamba2Mixer(config, layer_idx=0)
    backward_mixer = Mamba2Mixer(config, layer_idx=1)
    if os.environ.get("BLOCK_DIFFUSION_DISABLE_TRANSFORMERS_MAMBA_FASTPATH") == "1":
        try:
            import transformers.models.mamba2.modeling_mamba2 as hf_mamba2

            hf_mamba2.is_fast_path_available = False
        except Exception:
            pass
    if log_backend:
        print("block_diffusion mamba backend: transformers", flush=True)
    return forward_mixer, backward_mixer, "transformers"


def _repack_mamba_ssm_input(x: torch.Tensor) -> torch.Tensor:
    """Materialize a native-Mamba-compatible [B, L, D] layout."""
    return x.transpose(1, 2).contiguous().transpose(1, 2)


def _native_mamba_forward(mixer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run native Mamba on arbitrary sequence lengths, then crop any padding.

    The causal-conv1d channel-last kernel requires both the batch stride and
    channel stride to be multiples of 8. Repacking through [B, D, L] gives a
    channel stride of L, so evaluation sequences with arbitrary lengths need
    right-padding to the next multiple of 8. Causality makes this padding
    invisible to real-token outputs.
    """
    seq_len = x.shape[1]
    pad_len = (-seq_len) % 8
    if pad_len:
        x = F.pad(x, (0, 0, 0, pad_len))
    y = mixer(_repack_mamba_ssm_input(x))
    return y[:, :seq_len].contiguous() if pad_len else y


def _mamba_mixer_forward(mixer: nn.Module, x: torch.Tensor, *, backend: str) -> torch.Tensor:
    if backend == "mamba_ssm":
        return _native_mamba_forward(mixer, x)
    if backend == "mamba3":
        return mixer(x.contiguous())
    return mixer(x)


class PartialBackwardMambaMixer(nn.Module):
    """Forward Mamba over the full sequence with reverse Mamba only on the active block."""

    def __init__(self, d_model: int, *, d_state: int, d_conv: int, expand: int, chunk_size: int):
        super().__init__()
        self.forward_mixer, self.backward_mixer, self.backend = _build_mamba_pair(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            chunk_size=chunk_size,
        )
        self.cache_chunk_size = max(1, chunk_size)
        self._compiled_forward_block_from_packed_cache = None
        if os.environ.get("BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION") == "1":
            compile_mode = os.environ.get("BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_MODE", "reduce-overhead")
            compile_options = None
            if os.environ.get("BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS", "0") != "1":
                compile_options = {"triton.cudagraphs": False}
            compile_kwargs = {"dynamic": False}
            if compile_options is None:
                compile_kwargs["mode"] = compile_mode
            else:
                compile_kwargs["options"] = compile_options
            self._compiled_forward_block_from_packed_cache = torch.compile(
                self._forward_block_from_packed_cache_impl,
                **compile_kwargs,
            )

    @staticmethod
    def _maybe_clone_cache_state(state: torch.Tensor) -> torch.Tensor:
        if os.environ.get("BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY", "0").lower() in {"1", "true", "yes", "on"}:
            return state
        return state.clone()

    @staticmethod
    def _maybe_detach_or_clone_cache_state(state: torch.Tensor, *, detach_cache: bool) -> torch.Tensor:
        if (
            detach_cache
            and not torch.is_grad_enabled()
            and os.environ.get("BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY", "0").lower()
            in {"1", "true", "yes", "on"}
        ):
            return state.detach()
        if detach_cache:
            return state.detach().clone()
        return state.clone()

    @staticmethod
    def _repack_cache_input(x: torch.Tensor) -> torch.Tensor:
        """Materialize a channel-last-compatible [B, L, D] layout for native mamba_ssm cache paths.

        The causal-conv1d kernel used by native Mamba cache inference rejects the plain contiguous
        [B, L, D] stride pattern because the last-dimension stride is 1. Repacking through
        [B, D, L].contiguous().transpose(1, 2) preserves the logical shape while making
        x.stride(2) equal to the sequence length, which is compatible with the kernel when the
        sequence chunk is a multiple of 8.
        """
        return _repack_mamba_ssm_input(x)

    @staticmethod
    def _causal_conv1d_with_stride_retry(
        conv_input: torch.Tensor,
        conv_weight: torch.Tensor,
        *,
        bias: torch.Tensor | None,
        initial_states: torch.Tensor,
        activation: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run native causal-conv1d, retrying with channel-first storage if needed.

        The fast Mamba cache path normally passes a channel-last strided
        [B, D, L] view. Some validation prompts produce strides rejected by
        causal-conv1d's channel-last kernel. Retrying with contiguous
        channel-first storage keeps the same logical sequence and cache state
        without padding artificial tokens into the prefix.
        """
        try:
            return causal_conv1d_fn(
                conv_input,
                conv_weight,
                bias=bias,
                initial_states=initial_states,
                return_final_states=True,
                activation=activation,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "causal_conv1d with channel last layout requires strides" not in message:
                raise
            return causal_conv1d_fn(
                conv_input.contiguous(),
                conv_weight,
                bias=bias,
                initial_states=initial_states,
                return_final_states=True,
                activation=activation,
            )

    def _empty_mamba3_cache(
        self,
        *,
        batch_size: int,
        max_seqlen: int,
        dtype: torch.dtype,
        device: torch.device,
        context_len: int = 0,
        detach_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        del max_seqlen
        angle_state, ssm_state, k_state, v_state = self.forward_mixer.allocate_inference_cache(
            batch_size=batch_size,
            max_seqlen=None,
            dtype=dtype,
        )
        states = tuple(
            self._maybe_detach_or_clone_cache_state(state.to(device=device), detach_cache=detach_cache)
            for state in (angle_state, ssm_state, k_state, v_state)
        )
        return (*states, context_len)

    def _mamba3_prefill_context(
        self,
        context_x: torch.Tensor,
        *,
        max_seqlen: int,
        target_dtype: torch.dtype,
        detach_cache: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        if InferenceParams is None:
            raise RuntimeError("Mamba3 prefix-cache inference requires mamba_ssm InferenceParams")
        cache = self._empty_mamba3_cache(
            batch_size=context_x.shape[0],
            max_seqlen=max_seqlen,
            dtype=target_dtype,
            device=context_x.device,
            detach_cache=False,
        )
        if context_x.shape[1] == 0:
            states = tuple(
                self._maybe_detach_or_clone_cache_state(state, detach_cache=detach_cache) for state in cache[:4]
            )
            return context_x, (*states, 0)
        layer_idx = getattr(self.forward_mixer, "layer_idx", 0) or 0
        inference_params = InferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=context_x.shape[0],
            seqlen_offset=0,
            key_value_memory_dict={layer_idx: cache[:4]},
        )
        context_y = self.forward_mixer(context_x.to(target_dtype).contiguous(), inference_params=inference_params)
        next_states = inference_params.key_value_memory_dict[layer_idx]
        next_states = tuple(
            self._maybe_detach_or_clone_cache_state(state, detach_cache=detach_cache) for state in next_states
        )
        return context_y, (*next_states, context_x.shape[1])

    def _mamba3_step_sequence_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
        detach_cache: bool = True,
        return_cache: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None]:
        if block_x.shape[1] == 0:
            return block_x, cache if return_cache else None
        target_dtype = block_x.dtype
        if block_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        angle_state, ssm_state, k_state, v_state, context_len = cache
        angle_state = self._maybe_clone_cache_state(angle_state).to(dtype=target_dtype)
        ssm_state = self._maybe_clone_cache_state(ssm_state).to(dtype=target_dtype)
        k_state = self._maybe_clone_cache_state(k_state).to(dtype=target_dtype)
        v_state = self._maybe_clone_cache_state(v_state).to(dtype=target_dtype)
        outputs: list[torch.Tensor] = []
        for token_idx in range(block_x.shape[1]):
            token = block_x[:, token_idx, :].to(target_dtype).contiguous()
            y, angle_state, ssm_state, k_state, v_state = self.forward_mixer.step(
                token,
                angle_state,
                ssm_state,
                k_state,
                v_state,
            )
            outputs.append(y.unsqueeze(1))
        output = torch.cat(outputs, dim=1)
        if not return_cache:
            return output, None
        next_states = (angle_state, ssm_state, k_state, v_state)
        next_states = tuple(
            self._maybe_detach_or_clone_cache_state(state, detach_cache=detach_cache) for state in next_states
        )
        return output, (*next_states, context_len + block_x.shape[1])

    def _mamba3_chunk_scan_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
        detach_cache: bool = True,
        return_cache: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None]:
        if mamba3_siso_combined is None:
            raise RuntimeError("Mamba3 SISO chunk kernel is unavailable")
        if block_x.shape[1] == 0:
            return block_x, cache if return_cache else None
        mixer = self.forward_mixer
        if getattr(mixer, "is_mimo", False):
            raise RuntimeError("Mamba3 cached chunk continuation is currently implemented for SISO only")

        target_dtype = block_x.dtype
        if block_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        angle_state, ssm_state, k_state, v_state, context_len = cache
        hidden = block_x.to(target_dtype).contiguous()
        zxBCdtAtrap = mixer.in_proj(hidden)
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
            zxBCdtAtrap,
            [
                mixer.d_inner,
                mixer.d_inner,
                mixer.d_state * mixer.num_bc_heads * mixer.mimo_rank,
                mixer.d_state * mixer.num_bc_heads * mixer.mimo_rank,
                mixer.nheads,
                mixer.nheads,
                mixer.nheads,
                mixer.num_rope_angles,
            ],
            dim=-1,
        )
        batch, seq_len, _ = hidden.shape
        z = z.reshape(batch, seq_len, mixer.nheads, mixer.headdim)
        x = x.reshape(batch, seq_len, mixer.nheads, mixer.headdim)
        B = B.reshape(batch, seq_len, mixer.mimo_rank, mixer.num_bc_heads, mixer.d_state)
        C = C.reshape(batch, seq_len, mixer.mimo_rank, mixer.num_bc_heads, mixer.d_state)
        trap = trap.transpose(1, 2).contiguous()
        neg_a = -F.softplus(dd_A.to(torch.float32))
        neg_a = torch.clamp(neg_a, max=-mixer.A_floor)
        dt = F.softplus(dd_dt + mixer.dt_bias)
        adt = (neg_a * dt).transpose(1, 2).contiguous()
        dt = dt.transpose(1, 2).contiguous()
        angles = angles.unsqueeze(-2).expand(-1, -1, mixer.nheads, -1).to(torch.float32)
        B = mixer.B_norm(B)
        C = mixer.C_norm(C)

        y = mamba3_siso_combined(
            Q=C.squeeze(2),
            K=B.squeeze(2),
            V=x,
            ADT=adt,
            DT=dt,
            Trap=trap,
            Q_bias=mixer.C_bias.squeeze(1),
            K_bias=mixer.B_bias.squeeze(1),
            Angles=angles,
            D=mixer.D,
            Z=z if not mixer.is_outproj_norm else None,
            Input_States=(
                self._maybe_clone_cache_state(angle_state),
                self._maybe_clone_cache_state(ssm_state),
                self._maybe_clone_cache_state(k_state).squeeze(1),
                self._maybe_clone_cache_state(v_state),
            ),
            chunk_size=self.cache_chunk_size,
            return_final_states=return_cache,
        )
        if return_cache:
            y, next_angle_state, next_ssm_state, next_k_state, next_v_state, *rest = y
        y = y.reshape(batch, seq_len, mixer.d_inner)
        if mixer.is_outproj_norm:
            z_flat = z.reshape(batch, seq_len, mixer.d_inner)
            y = mixer.norm(y, z_flat)
        output = mixer.out_proj(y.to(x.dtype))
        if not return_cache:
            return output, None
        next_states = (
            next_angle_state,
            next_ssm_state,
            next_k_state.unsqueeze(1),
            next_v_state,
        )
        next_states = tuple(
            self._maybe_detach_or_clone_cache_state(state, detach_cache=detach_cache) for state in next_states
        )
        return output, (*next_states, context_len + block_x.shape[1])

    def _backward_block_cache_forward(self, backward_x: torch.Tensor) -> torch.Tensor:
        if os.environ.get("BLOCK_DIFFUSION_MAMBA_REPACK_BACKWARD_BLOCK", "0").lower() in {"1", "true", "yes", "on"}:
            return _native_mamba_forward(self.backward_mixer, backward_x)
        return _mamba_mixer_forward(self.backward_mixer, backward_x, backend=self.backend)

    def _native_chunk_scan_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        target_dtype: torch.dtype,
        scan_chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if causal_conv1d_fn is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("chunked native mamba cache decode requires causal_conv1d and mamba_chunk_scan_combined")
        scan_chunk_size = self.cache_chunk_size if scan_chunk_size is None else max(1, int(scan_chunk_size))
        mixer = self.forward_mixer
        hidden = block_x.to(target_dtype)
        zxbcdt = mixer.in_proj(hidden)
        d_mlp = (zxbcdt.shape[-1] - 2 * mixer.d_ssm - 2 * mixer.ngroups * mixer.d_state - mixer.nheads) // 2
        z0, x0, z, xBC, dt = torch.split(
            zxbcdt,
            [d_mlp, d_mlp, mixer.d_ssm, mixer.d_ssm + 2 * mixer.ngroups * mixer.d_state, mixer.nheads],
            dim=-1,
        )
        z = z.contiguous()
        xBC = xBC.contiguous()
        dt = dt.contiguous()

        conv_weight = mixer.conv1d.weight.view(mixer.conv1d.weight.shape[0], mixer.conv1d.weight.shape[-1])
        conv_input = xBC.transpose(1, 2)
        conv_initial = conv_state.to(target_dtype)[..., -(conv_weight.shape[-1] - 1) :]
        xBC_conv, final_conv_state = self._causal_conv1d_with_stride_retry(
            conv_input,
            conv_weight,
            bias=mixer.conv1d.bias,
            initial_states=conv_initial,
            activation=mixer.activation,
        )
        xBC_conv = xBC_conv.transpose(1, 2)

        x, B, C = torch.split(
            xBC_conv,
            [mixer.d_ssm, mixer.ngroups * mixer.d_state, mixer.ngroups * mixer.d_state],
            dim=-1,
        )
        x = x.reshape(block_x.shape[0], block_x.shape[1], mixer.nheads, mixer.headdim)
        B = B.reshape(block_x.shape[0], block_x.shape[1], mixer.ngroups, mixer.d_state)
        C = C.reshape(block_x.shape[0], block_x.shape[1], mixer.ngroups, mixer.d_state)

        A = -torch.exp(mixer.A_log.float())
        D = mixer.D.view(mixer.nheads, mixer.headdim) if mixer.D_has_hdim else mixer.D
        z_for_scan = None if mixer.rmsnorm else z.reshape(block_x.shape[0], block_x.shape[1], mixer.nheads, mixer.headdim)
        y, final_ssm_state = mamba_chunk_scan_combined(
            x,
            dt,
            A,
            B,
            C,
            chunk_size=scan_chunk_size,
            D=D,
            z=z_for_scan,
            dt_bias=mixer.dt_bias,
            initial_states=ssm_state.to(target_dtype),
            dt_softplus=True,
            dt_limit=mixer.dt_limit,
            return_final_states=True,
        )
        y = y.reshape(block_x.shape[0], block_x.shape[1], mixer.d_ssm)
        if mixer.rmsnorm:
            y = mixer.norm(y, z)
        if d_mlp > 0:
            y = torch.cat([F.silu(z0) * x0, y], dim=-1)
        return mixer.out_proj(y), final_conv_state, final_ssm_state

    def _block_boundary_scan_chunk_size(self, block_size: int) -> int:
        """Choose a Mamba-2 scan chunk size compatible with diffusion boundaries.

        The model config may use a larger Mamba chunk size than the diffusion block
        size. Boundary-state all-block training needs scan chunks that land exactly
        on block boundaries, so use the largest configured-or-smaller divisor of the
        diffusion block size unless explicitly overridden.
        """
        override = int(os.environ.get("BLOCK_DIFFUSION_MAMBA_BOUNDARY_SCAN_CHUNK_SIZE", "0") or "0")
        if override > 0:
            if block_size % override != 0:
                raise ValueError(
                    f"BLOCK_DIFFUSION_MAMBA_BOUNDARY_SCAN_CHUNK_SIZE={override} must divide block_size={block_size}"
                )
            return override
        if block_size % self.cache_chunk_size == 0:
            return self.cache_chunk_size
        for candidate in range(min(self.cache_chunk_size, block_size), 0, -1):
            if block_size % candidate == 0:
                return candidate
        return 1

    def _native_full_scan_with_boundary_states(
        self,
        context_x: torch.Tensor,
        *,
        max_seqlen: int,
        block_size: int,
        target_dtype: torch.dtype,
        initial_conv_state: torch.Tensor | None = None,
        initial_ssm_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if causal_conv1d_fn is None or mamba_chunk_scan_combined is None:
            raise RuntimeError("chunked native mamba cache decode requires causal_conv1d and mamba_chunk_scan_combined")
        scan_chunk_size = self._block_boundary_scan_chunk_size(block_size)
        if block_size % scan_chunk_size != 0:
            raise ValueError(
                f"block_size {block_size} must be divisible by boundary scan chunk size {scan_chunk_size} "
                "for exact full-scan boundary extraction"
            )
        mixer = self.forward_mixer
        batch_size, seq_len, _ = context_x.shape
        num_blocks = seq_len // block_size
        hidden = context_x.to(target_dtype)
        zxbcdt = mixer.in_proj(hidden)
        d_mlp = (zxbcdt.shape[-1] - 2 * mixer.d_ssm - 2 * mixer.ngroups * mixer.d_state - mixer.nheads) // 2
        z0, x0, z, xBC, dt = torch.split(
            zxbcdt,
            [d_mlp, d_mlp, mixer.d_ssm, mixer.d_ssm + 2 * mixer.ngroups * mixer.d_state, mixer.nheads],
            dim=-1,
        )
        z = z.contiguous()
        xBC = xBC.contiguous()
        dt = dt.contiguous()

        conv_weight = mixer.conv1d.weight.view(mixer.conv1d.weight.shape[0], mixer.conv1d.weight.shape[-1])
        conv_input = xBC.transpose(1, 2)
        conv_cache_width = max(1, conv_weight.shape[-1] - 1)
        if initial_conv_state is None or initial_ssm_state is None:
            alloc_conv_state, alloc_ssm_state = mixer.allocate_inference_cache(
                batch_size=batch_size,
                max_seqlen=max_seqlen,
                dtype=target_dtype,
            )
            if initial_conv_state is None:
                initial_conv_state = alloc_conv_state
            if initial_ssm_state is None:
                initial_ssm_state = alloc_ssm_state
        conv_initial = initial_conv_state.to(target_dtype)[..., -conv_cache_width:]
        padded_conv_input = torch.cat([conv_initial, conv_input], dim=-1)
        boundary_conv_states = (
            padded_conv_input.unfold(dimension=-1, size=conv_cache_width, step=block_size)
            .transpose(1, 2)
            .contiguous()
        )
        boundary_conv_states = boundary_conv_states[:, :num_blocks]
        xBC_conv, final_conv_state = self._causal_conv1d_with_stride_retry(
            conv_input,
            conv_weight,
            bias=mixer.conv1d.bias,
            initial_states=conv_initial,
            activation=mixer.activation,
        )
        xBC_conv = xBC_conv.transpose(1, 2)

        x, B, C = torch.split(
            xBC_conv,
            [mixer.d_ssm, mixer.ngroups * mixer.d_state, mixer.ngroups * mixer.d_state],
            dim=-1,
        )
        x = x.reshape(batch_size, seq_len, mixer.nheads, mixer.headdim)
        B = B.reshape(batch_size, seq_len, mixer.ngroups, mixer.d_state)
        C = C.reshape(batch_size, seq_len, mixer.ngroups, mixer.d_state)

        A = -torch.exp(mixer.A_log.float())
        D = mixer.D.view(mixer.nheads, mixer.headdim) if mixer.D_has_hdim else mixer.D
        z_for_scan = None if mixer.rmsnorm else z.reshape(batch_size, seq_len, mixer.nheads, mixer.headdim)
        chunks_per_block = block_size // scan_chunk_size
        boundary_chunk_indices = None
        if chunks_per_block > 1:
            boundary_chunk_indices = torch.arange(
                0,
                math.ceil(seq_len / scan_chunk_size),
                chunks_per_block,
                device=context_x.device,
                dtype=torch.long,
            )
        y, _final_ssm_state, chunk_states = _mamba_chunk_scan_combined_with_states(
            x,
            dt,
            A,
            B,
            C,
            chunk_size=scan_chunk_size,
            boundary_chunk_indices=boundary_chunk_indices,
            D=D,
            z=z_for_scan,
            dt_bias=mixer.dt_bias,
            initial_states=initial_ssm_state.to(target_dtype),
            dt_softplus=True,
            dt_limit=mixer.dt_limit,
        )
        boundary_ssm_states = chunk_states.contiguous()
        if boundary_ssm_states.shape[1] != num_blocks:
            boundary_ssm_states = boundary_ssm_states[:, :num_blocks].contiguous()
        y = y.reshape(batch_size, seq_len, mixer.d_ssm)
        if mixer.rmsnorm:
            y = mixer.norm(y, z)
        if d_mlp > 0:
            y = torch.cat([F.silu(z0) * x0, y], dim=-1)
        return mixer.out_proj(y), boundary_conv_states, boundary_ssm_states, final_conv_state, _final_ssm_state

    def forward(
        self,
        x: torch.Tensor,
        *,
        context_len: int,
        write_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del write_scale
        x = x.contiguous()
        y = _mamba_mixer_forward(self.forward_mixer, x, backend=self.backend)
        if context_len >= x.shape[1]:
            return y
        block = x[:, context_len:].contiguous()
        # Ensure the reversed active block has a kernel-compatible layout for causal_conv1d.
        backward_x = torch.flip(block, dims=(1,)).contiguous()
        backward_y = _mamba_mixer_forward(self.backward_mixer, backward_x, backend=self.backend)
        backward_block = torch.flip(backward_y, dims=(1,))
        return torch.cat([y[:, :context_len], y[:, context_len:] + backward_block], dim=1)

    def set_layer_indices(self, *, forward_idx: int, backward_idx: int) -> None:
        if hasattr(self.forward_mixer, "layer_idx"):
            self.forward_mixer.layer_idx = forward_idx
        if hasattr(self.backward_mixer, "layer_idx"):
            self.backward_mixer.layer_idx = backward_idx

    def prefill_context(
        self,
        context_x: torch.Tensor,
        *,
        max_seqlen: int,
        detach_cache: bool = True,
        prefill_chunk_tokens: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        if self.backend == "mamba3":
            target_dtype = context_x.dtype
            if context_x.device.type == "cuda" and torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            return self._mamba3_prefill_context(
                context_x,
                max_seqlen=max_seqlen,
                target_dtype=target_dtype,
                detach_cache=detach_cache,
            )
        if self.backend != "mamba_ssm" or InferenceParams is None:
            raise RuntimeError("prefix-cache inference currently requires native mamba_ssm")
        if context_x.shape[1] == 0:
            conv_state, ssm_state = self.forward_mixer.allocate_inference_cache(
                batch_size=context_x.shape[0],
                max_seqlen=max_seqlen,
                dtype=context_x.dtype,
            )
            conv_state = self._maybe_detach_or_clone_cache_state(conv_state, detach_cache=detach_cache)
            ssm_state = self._maybe_detach_or_clone_cache_state(ssm_state, detach_cache=detach_cache)
            return context_x, (conv_state, ssm_state, 0)
        target_dtype = context_x.dtype
        if context_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        conv_state, ssm_state = self.forward_mixer.allocate_inference_cache(
            batch_size=context_x.shape[0],
            max_seqlen=max_seqlen,
            dtype=target_dtype,
        )
        if prefill_chunk_tokens is not None and prefill_chunk_tokens > 0:
            prefill_chunk_tokens = max(1, prefill_chunk_tokens)
        else:
            prefill_chunk_tokens = context_x.shape[1]

        outputs: list[torch.Tensor] = []
        next_conv_state = conv_state
        next_ssm_state = ssm_state
        for start in range(0, context_x.shape[1], prefill_chunk_tokens):
            chunk = context_x[:, start : start + prefill_chunk_tokens].contiguous()
            chunk_y, next_conv_state, next_ssm_state = self._native_chunk_scan_from_cache(
                chunk,
                conv_state=next_conv_state,
                ssm_state=next_ssm_state,
                target_dtype=target_dtype,
            )
            outputs.append(chunk_y)
        context_y = torch.cat(outputs, dim=1)
        next_conv_state = self._maybe_detach_or_clone_cache_state(next_conv_state, detach_cache=detach_cache)
        next_ssm_state = self._maybe_detach_or_clone_cache_state(next_ssm_state, detach_cache=detach_cache)
        return (context_y, (next_conv_state, next_ssm_state, context_x.shape[1]))

    def prefill_context_with_boundary_states(
        self,
        context_x: torch.Tensor,
        *,
        max_seqlen: int,
        block_size: int,
        detach_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scan a clean prefix once and return cache states at block boundaries.

        Boundary state ``k`` is the forward Mamba cache after consuming the first
        ``k`` diffusion blocks, so it can initialize denoising block ``k``.
        """
        if self.backend == "mamba3":
            raise RuntimeError("packed boundary-state prefix caching is not implemented for Mamba3")
        if self.backend != "mamba_ssm" or InferenceParams is None:
            raise RuntimeError("boundary-state all-block training requires native mamba_ssm")
        if context_x.shape[1] % block_size != 0:
            raise ValueError(
                f"context length {context_x.shape[1]} must be divisible by block_size {block_size}"
            )
        target_dtype = context_x.dtype
        if context_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        conv_state, ssm_state = self.forward_mixer.allocate_inference_cache(
            batch_size=context_x.shape[0],
            max_seqlen=max_seqlen,
            dtype=target_dtype,
        )
        boundary_conv_states: list[torch.Tensor] = []
        boundary_ssm_states: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        next_conv_state = conv_state
        next_ssm_state = ssm_state
        conv_cache_width = max(1, self.forward_mixer.conv1d.weight.shape[-1] - 1)

        if os.environ.get("BLOCK_DIFFUSION_DISABLE_FULL_SCAN_MAMBA_BOUNDARY_STATES") != "1":
            group_blocks = int(os.environ.get("BLOCK_DIFFUSION_FULL_SCAN_MAMBA_BOUNDARY_GROUP_BLOCKS", "64") or "64")
            group_blocks = max(1, min(group_blocks, context_x.shape[1] // block_size))
            group_tokens = group_blocks * block_size
            group_outputs: list[torch.Tensor] = []
            group_conv_states: list[torch.Tensor] = []
            group_ssm_states: list[torch.Tensor] = []
            for start in range(0, context_x.shape[1], group_tokens):
                chunk = context_x[:, start : start + group_tokens].contiguous()
                chunk_y, chunk_conv_states, chunk_ssm_states, next_conv_state, next_ssm_state = (
                    self._native_full_scan_with_boundary_states(
                        chunk,
                        max_seqlen=max_seqlen,
                        block_size=block_size,
                        target_dtype=target_dtype,
                        initial_conv_state=next_conv_state,
                        initial_ssm_state=next_ssm_state,
                    )
                )
                group_outputs.append(chunk_y)
                group_conv_states.append(chunk_conv_states)
                group_ssm_states.append(chunk_ssm_states)
            context_y = torch.cat(group_outputs, dim=1)
            conv_states = torch.cat(group_conv_states, dim=1)
            ssm_states = torch.cat(group_ssm_states, dim=1)
            if detach_cache:
                conv_states = conv_states.detach().clone()
                ssm_states = ssm_states.detach().clone()
            return context_y, conv_states, ssm_states

        def save_boundary_state() -> None:
            conv_boundary = next_conv_state[..., -conv_cache_width:]
            boundary_conv_states.append(
                self._maybe_detach_or_clone_cache_state(conv_boundary, detach_cache=detach_cache)
            )
            boundary_ssm_states.append(
                self._maybe_detach_or_clone_cache_state(next_ssm_state, detach_cache=detach_cache)
            )

        for start in range(0, context_x.shape[1], block_size):
            save_boundary_state()
            chunk = context_x[:, start : start + block_size].contiguous()
            chunk_y, next_conv_state, next_ssm_state = self._native_chunk_scan_from_cache(
                chunk,
                conv_state=next_conv_state,
                ssm_state=next_ssm_state,
                target_dtype=target_dtype,
            )
            outputs.append(chunk_y)
        if context_x.shape[1] == 0:
            save_boundary_state()
            context_y = context_x
        else:
            context_y = torch.cat(outputs, dim=1)
        return context_y, torch.stack(boundary_conv_states, dim=1), torch.stack(boundary_ssm_states, dim=1)

    def forward_block_from_cache(
        self,
        block_x: torch.Tensor,
        *,
        cache: tuple[torch.Tensor, torch.Tensor, int],
        max_seqlen: int,
    ) -> torch.Tensor:
        if self.backend == "mamba3":
            forward_block, _ = self._mamba3_chunk_scan_from_cache(
                block_x.contiguous(),
                cache=cache,
                return_cache=False,
            )
            backward_x = torch.flip(block_x, dims=(1,)).contiguous()
            backward_y = self._backward_block_cache_forward(backward_x)
            backward_block = torch.flip(backward_y, dims=(1,))
            return forward_block + backward_block
        if self.backend != "mamba_ssm" or InferenceParams is None:
            raise RuntimeError("prefix-cache inference currently requires native mamba_ssm")
        if block_x.shape[1] == 0:
            return block_x
        block_x = block_x.contiguous()
        target_dtype = block_x.dtype
        if block_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        conv_state, ssm_state, context_len = cache
        if self.backend == "mamba_ssm":
            forward_block, _, _ = self._native_chunk_scan_from_cache(
                block_x,
                conv_state=self._maybe_clone_cache_state(conv_state),
                ssm_state=self._maybe_clone_cache_state(ssm_state),
                target_dtype=target_dtype,
                scan_chunk_size=self._block_boundary_scan_chunk_size(block_x.shape[1]),
            )
            backward_x = torch.flip(block_x, dims=(1,)).contiguous()
            backward_y = self._backward_block_cache_forward(backward_x)
            backward_block = torch.flip(backward_y, dims=(1,))
            return forward_block + backward_block
        inference_params = InferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=block_x.shape[0],
            seqlen_offset=context_len,
            key_value_memory_dict={
                self.forward_mixer.layer_idx: (
                    conv_state.clone().to(target_dtype),
                    ssm_state.clone().to(target_dtype),
                )
            },
        )
        outputs = []
        chunk_size = 1 if self.backend == "mamba_ssm" else self.cache_chunk_size
        for index in range(0, block_x.shape[1], chunk_size):
            token_chunk = self._repack_cache_input(
                block_x[:, index : index + chunk_size, :].to(target_dtype)
            )
            outputs.append(self.forward_mixer(token_chunk, inference_params=inference_params))
            inference_params.seqlen_offset += token_chunk.shape[1]
        forward_block = torch.cat(outputs, dim=1)
        backward_x = torch.flip(block_x, dims=(1,)).contiguous()
        backward_y = self._backward_block_cache_forward(backward_x)
        backward_block = torch.flip(backward_y, dims=(1,))
        return forward_block + backward_block

    def append_context_block_from_cache(
        self,
        context_block_x: torch.Tensor,
        *,
        cache: tuple[torch.Tensor, torch.Tensor, int],
        max_seqlen: int,
        detach_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        if self.backend == "mamba3":
            return self._mamba3_chunk_scan_from_cache(
                context_block_x.contiguous(),
                cache=cache,
                detach_cache=detach_cache,
                return_cache=True,
            )
        if self.backend != "mamba_ssm" or InferenceParams is None:
            raise RuntimeError("prefix-cache inference currently requires native mamba_ssm")
        if context_block_x.shape[1] == 0:
            return context_block_x, cache
        context_block_x = context_block_x.contiguous()
        target_dtype = context_block_x.dtype
        if context_block_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        conv_state, ssm_state, context_len = cache
        if self.backend == "mamba_ssm":
            context_y, next_conv_state, next_ssm_state = self._native_chunk_scan_from_cache(
                context_block_x,
                conv_state=self._maybe_clone_cache_state(conv_state),
                ssm_state=self._maybe_clone_cache_state(ssm_state),
                target_dtype=target_dtype,
            )
            next_conv_state = self._maybe_detach_or_clone_cache_state(next_conv_state, detach_cache=detach_cache)
            next_ssm_state = self._maybe_detach_or_clone_cache_state(next_ssm_state, detach_cache=detach_cache)
            next_cache = (
                next_conv_state,
                next_ssm_state,
                context_len + context_block_x.shape[1],
            )
            return context_y, next_cache
        inference_params = InferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=context_block_x.shape[0],
            seqlen_offset=context_len,
            key_value_memory_dict={
                self.forward_mixer.layer_idx: (
                    conv_state.clone().to(target_dtype),
                    ssm_state.clone().to(target_dtype),
                )
            },
        )
        outputs = []
        for index in range(0, context_block_x.shape[1], self.cache_chunk_size):
            token_chunk = self._repack_cache_input(
                context_block_x[:, index : index + self.cache_chunk_size, :].to(target_dtype)
            )
            outputs.append(self.forward_mixer(token_chunk, inference_params=inference_params))
            inference_params.seqlen_offset += token_chunk.shape[1]
        next_conv_state, next_ssm_state = inference_params.key_value_memory_dict[self.forward_mixer.layer_idx]
        if detach_cache:
            next_conv_state = next_conv_state.detach().clone()
            next_ssm_state = next_ssm_state.detach().clone()
        else:
            next_conv_state = next_conv_state.clone()
            next_ssm_state = next_ssm_state.clone()
        next_cache = (
            next_conv_state,
            next_ssm_state,
            context_len + context_block_x.shape[1],
        )
        return torch.cat(outputs, dim=1), next_cache

    def _forward_block_from_packed_cache_impl(
        self,
        block_x: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.backend != "mamba_ssm" or InferenceParams is None:
            raise RuntimeError("packed Mamba prefix-cache inference currently requires native mamba_ssm")
        del context_lengths
        if block_x.shape[1] == 0:
            return block_x
        block_x = block_x.contiguous()
        target_dtype = block_x.dtype
        if block_x.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        forward_block, _, _ = self._native_chunk_scan_from_cache(
            block_x,
            conv_state=conv_state,
            ssm_state=ssm_state,
            target_dtype=target_dtype,
            scan_chunk_size=self._block_boundary_scan_chunk_size(block_x.shape[1]),
        )
        backward_x = torch.flip(block_x, dims=(1,)).contiguous()
        backward_block = torch.flip(_mamba_mixer_forward(self.backward_mixer, backward_x, backend=self.backend), dims=(1,))
        return forward_block + backward_block

    def forward_block_from_packed_cache(
        self,
        block_x: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        context_lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch_chunk = int(os.environ.get("BLOCK_DIFFUSION_MAMBA_PACKED_BATCH_CHUNK", "0") or "0")
        if batch_chunk > 0 and block_x.shape[0] > batch_chunk:
            outputs = []
            for start in range(0, block_x.shape[0], batch_chunk):
                end = min(start + batch_chunk, block_x.shape[0])
                outputs.append(
                    self._forward_block_from_packed_cache_impl(
                        block_x[start:end],
                        conv_state=conv_state[start:end],
                        ssm_state=ssm_state[start:end],
                        context_lengths=context_lengths[start:end],
                    )
                )
            return torch.cat(outputs, dim=0)
        if self._compiled_forward_block_from_packed_cache is not None:
            return self._compiled_forward_block_from_packed_cache(
                block_x,
                conv_state=conv_state,
                ssm_state=ssm_state,
                context_lengths=context_lengths,
            )
        return self._forward_block_from_packed_cache_impl(
            block_x,
            conv_state=conv_state,
            ssm_state=ssm_state,
            context_lengths=context_lengths,
        )

