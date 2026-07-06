# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn.functional as F

import block_diffusion_cuda.layers as layers
from block_diffusion_cuda.layers import AttentionMixer


def _fake_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cache_seqlens: torch.Tensor,
    causal: bool,
    **kwargs,
) -> torch.Tensor:
    del kwargs
    batch, query_len, heads, head_dim = q.shape
    outputs = []
    for row in range(batch):
        start = int(cache_seqlens[row].item())
        k_cache[row, start : start + query_len].copy_(k[row])
        v_cache[row, start : start + query_len].copy_(v[row])
        total = start + query_len
        q_row = q[row : row + 1].transpose(1, 2)
        k_row = k_cache[row : row + 1, :total].transpose(1, 2)
        v_row = v_cache[row : row + 1, :total].transpose(1, 2)
        if causal:
            prefix = torch.ones(query_len, start, dtype=torch.bool, device=q.device)
            block = torch.tril(torch.ones(query_len, query_len, dtype=torch.bool, device=q.device))
            mask = torch.cat([prefix, block], dim=-1).view(1, 1, query_len, total)
        else:
            mask = None
        outputs.append(F.scaled_dot_product_attention(q_row, k_row, v_row, attn_mask=mask, is_causal=False))
    return torch.cat(outputs, dim=0).transpose(1, 2)


def test_flash_kvcache_append_matches_standard_path(monkeypatch):
    torch.manual_seed(7)
    monkeypatch.setattr(layers, "flash_attn_with_kvcache", _fake_flash_attn_with_kvcache)
    monkeypatch.setenv("BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND", "1")
    monkeypatch.delenv("BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD", raising=False)

    mixer = AttentionMixer(d_model=16, n_heads=4, dropout=0.0, position_encoding="rope")
    mixer.eval()
    context = torch.randn(2, 5, 16)
    block = torch.randn(2, 3, 16)
    context_positions = torch.arange(context.shape[1]).unsqueeze(0).expand(context.shape[0], -1)
    block_positions = torch.arange(context.shape[1], context.shape[1] + block.shape[1]).unsqueeze(0).expand(
        block.shape[0], -1
    )

    with torch.no_grad():
        _, ref_k, ref_v = mixer.prefill_context(
            context,
            positions=context_positions,
            detach_cache=True,
            max_context_len=context.shape[1] + block.shape[1],
        )
        ref_y, ref_k, ref_v = mixer.append_context_block_from_cache(
            block,
            context_k=ref_k,
            context_v=ref_v,
            context_len=context.shape[1],
            max_context_len=context.shape[1] + block.shape[1],
            positions=block_positions,
            detach_cache=True,
        )

    monkeypatch.setenv("BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND", "0")
    with torch.no_grad():
        _, base_k, base_v = mixer.prefill_context(
            context,
            positions=context_positions,
            detach_cache=True,
            max_context_len=context.shape[1] + block.shape[1],
        )
        base_y, base_k, base_v = mixer.append_context_block_from_cache(
            block,
            context_k=base_k,
            context_v=base_v,
            context_len=context.shape[1],
            max_context_len=context.shape[1] + block.shape[1],
            positions=block_positions,
            detach_cache=True,
        )

    assert torch.allclose(ref_y, base_y, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_k[:, :, : context.shape[1] + block.shape[1]], base_k, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_v[:, :, : context.shape[1] + block.shape[1]], base_v, atol=1e-5, rtol=1e-5)


def test_flash_kvcache_append_is_default_when_available(monkeypatch):
    torch.manual_seed(11)
    calls = {"count": 0}

    def fake_flash(*args, **kwargs):
        calls["count"] += 1
        return _fake_flash_attn_with_kvcache(*args, **kwargs)

    monkeypatch.setattr(layers, "flash_attn_with_kvcache", fake_flash)
    monkeypatch.delenv("BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND", raising=False)
    monkeypatch.delenv("BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD", raising=False)

    mixer = AttentionMixer(d_model=16, n_heads=4, dropout=0.0, position_encoding="rope")
    mixer.eval()
    context = torch.randn(1, 4, 16)
    block = torch.randn(1, 2, 16)
    context_positions = torch.arange(context.shape[1]).unsqueeze(0)
    block_positions = torch.arange(context.shape[1], context.shape[1] + block.shape[1]).unsqueeze(0)

    with torch.no_grad():
        _, context_k, context_v = mixer.prefill_context(
            context,
            positions=context_positions,
            detach_cache=True,
            max_context_len=context.shape[1] + block.shape[1],
        )
        mixer.append_context_block_from_cache(
            block,
            context_k=context_k,
            context_v=context_v,
            context_len=context.shape[1],
            max_context_len=context.shape[1] + block.shape[1],
            positions=block_positions,
            detach_cache=True,
        )

    assert calls["count"] == 1
