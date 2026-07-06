# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_classifier_weight(hidden: torch.Tensor, lm_head: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return classifier weight as [V, D] and whether the input was transposed."""
    if hidden.shape[-1] == lm_head.shape[-1]:
        return lm_head, False
    if hidden.shape[-1] == lm_head.shape[0]:
        return lm_head.transpose(0, 1), True
    raise ValueError(
        f"cannot infer LM-head layout for hidden dim {hidden.shape[-1]} and weight shape {tuple(lm_head.shape)}"
    )


class _TiledLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        token_block_size: int,
        vocab_block_size: int,
        reduction_id: int,
        ignore_index: int,
        compute_dtype_id: int,
    ) -> torch.Tensor:
        if hidden.ndim != 2:
            raise ValueError(f"hidden must be [N, D], got {tuple(hidden.shape)}")
        if weight.ndim != 2:
            raise ValueError(f"weight must be [V, D], got {tuple(weight.shape)}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be [N], got {tuple(labels.shape)}")
        if hidden.shape[0] != labels.shape[0]:
            raise ValueError("hidden and labels must have the same row count")
        if hidden.shape[1] != weight.shape[1]:
            raise ValueError("hidden dim must match classifier weight dim")

        compute_dtype = torch.float32 if compute_dtype_id == 0 else hidden.dtype
        token_block_size = max(1, int(token_block_size))
        vocab_block_size = max(1, int(vocab_block_size))
        n_tokens = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])
        device = hidden.device
        labels = labels.to(device=device, dtype=torch.long)
        valid = labels.ne(ignore_index)

        losses = torch.zeros(n_tokens, device=device, dtype=torch.float32)
        lse = torch.zeros(n_tokens, device=device, dtype=torch.float32)
        true_logits = torch.zeros(n_tokens, device=device, dtype=torch.float32)

        for token_start in range(0, n_tokens, token_block_size):
            token_end = min(n_tokens, token_start + token_block_size)
            h = hidden[token_start:token_end].to(dtype=compute_dtype)
            y = labels[token_start:token_end]
            m = torch.full((token_end - token_start,), -torch.inf, device=device, dtype=torch.float32)
            s = torch.zeros((token_end - token_start,), device=device, dtype=torch.float32)
            true = torch.zeros((token_end - token_start,), device=device, dtype=torch.float32)
            for vocab_start in range(0, vocab_size, vocab_block_size):
                vocab_end = min(vocab_size, vocab_start + vocab_block_size)
                w = weight[vocab_start:vocab_end].to(device=device, dtype=compute_dtype)
                logits = (h @ w.transpose(0, 1)).to(dtype=torch.float32)
                block_max = logits.max(dim=-1).values
                new_m = torch.maximum(m, block_max)
                s = torch.exp(m - new_m) * s + torch.exp(logits - new_m[:, None]).sum(dim=-1)
                m = new_m
                in_block = y.ge(vocab_start) & y.lt(vocab_end)
                if bool(in_block.any()):
                    row_idx = in_block.nonzero(as_tuple=False).flatten()
                    true[row_idx] = logits[row_idx, y[row_idx] - vocab_start]
            block_lse = m + torch.log(s)
            block_valid = valid[token_start:token_end]
            block_losses = torch.where(block_valid, block_lse - true, torch.zeros_like(block_lse))
            lse[token_start:token_end] = block_lse
            true_logits[token_start:token_end] = true
            losses[token_start:token_end] = block_losses

        valid_count = valid.sum().to(dtype=torch.float32)
        ctx.save_for_backward(hidden, weight, labels, lse, valid)
        ctx.token_block_size = token_block_size
        ctx.vocab_block_size = vocab_block_size
        ctx.reduction_id = reduction_id
        ctx.ignore_index = ignore_index
        ctx.compute_dtype_id = compute_dtype_id
        ctx.valid_count = valid_count

        if reduction_id == 0:
            return losses
        if reduction_id == 1:
            return losses.sum()
        if reduction_id == 2:
            return losses.sum() / valid_count.clamp_min(1.0)
        raise ValueError(f"unsupported reduction id {reduction_id}")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, labels, lse, valid = ctx.saved_tensors
        compute_dtype = torch.float32 if ctx.compute_dtype_id == 0 else hidden.dtype
        n_tokens = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])
        token_block_size = int(ctx.token_block_size)
        vocab_block_size = int(ctx.vocab_block_size)
        reduction_id = int(ctx.reduction_id)
        ignore_index = int(ctx.ignore_index)

        grad_hidden = torch.zeros_like(hidden, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        if reduction_id == 0:
            token_scale = grad_output.reshape(-1).to(device=hidden.device, dtype=torch.float32)
        else:
            scalar = grad_output.to(device=hidden.device, dtype=torch.float32)
            if reduction_id == 2:
                scalar = scalar / ctx.valid_count.to(device=hidden.device, dtype=torch.float32).clamp_min(1.0)
            token_scale = torch.full((n_tokens,), scalar, device=hidden.device, dtype=torch.float32)
        token_scale = torch.where(valid, token_scale, torch.zeros_like(token_scale))

        for token_start in range(0, n_tokens, token_block_size):
            token_end = min(n_tokens, token_start + token_block_size)
            scale = token_scale[token_start:token_end]
            if not bool(scale.ne(0).any()):
                continue
            h_compute = hidden[token_start:token_end].to(dtype=compute_dtype)
            h_float = hidden[token_start:token_end].to(dtype=torch.float32)
            y = labels[token_start:token_end]
            block_lse = lse[token_start:token_end]
            grad_h_block = (
                torch.zeros((token_end - token_start, hidden.shape[1]), device=hidden.device, dtype=torch.float32)
                if grad_hidden is not None
                else None
            )
            for vocab_start in range(0, vocab_size, vocab_block_size):
                vocab_end = min(vocab_size, vocab_start + vocab_block_size)
                w = weight[vocab_start:vocab_end].to(device=hidden.device, dtype=compute_dtype)
                logits = (h_compute @ w.transpose(0, 1)).to(dtype=torch.float32)
                grad_logits = torch.exp(logits - block_lse[:, None])
                in_block = y.ge(vocab_start) & y.lt(vocab_end) & y.ne(ignore_index)
                if bool(in_block.any()):
                    row_idx = in_block.nonzero(as_tuple=False).flatten()
                    grad_logits[row_idx, y[row_idx] - vocab_start] -= 1.0
                grad_logits = grad_logits * scale[:, None]
                if grad_h_block is not None:
                    grad_h_block = grad_h_block + grad_logits @ weight[vocab_start:vocab_end].to(
                        device=hidden.device, dtype=torch.float32
                    )
                if grad_weight is not None:
                    grad_weight[vocab_start:vocab_end] = (
                        grad_weight[vocab_start:vocab_end] + grad_logits.transpose(0, 1) @ h_float
                    )
            if grad_hidden is not None:
                grad_hidden[token_start:token_end] = grad_h_block

        if grad_hidden is not None and grad_hidden.dtype != hidden.dtype:
            grad_hidden = grad_hidden.to(dtype=hidden.dtype)
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(dtype=weight.dtype)
        return grad_hidden, grad_weight, None, None, None, None, None, None


def tiled_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    labels: torch.Tensor,
    *,
    token_block_size: int | None = None,
    vocab_block_size: int | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Cross entropy for ``hidden @ lm_head.T`` without materializing full logits.

    ``lm_head`` may be either ``[V, D]`` or ``[D, V]``; the layout is inferred from
    the final hidden dimension. The local implementation streams over vocab
    blocks in both forward and backward, recomputing logits during backward.
    """
    if reduction not in {"none", "sum", "mean"}:
        raise ValueError(f"unsupported reduction {reduction!r}")
    original_label_shape = labels.shape
    hidden_2d = hidden.reshape(-1, hidden.shape[-1])
    labels_1d = labels.reshape(-1).to(device=hidden_2d.device, dtype=torch.long)
    weight, _ = _as_classifier_weight(hidden_2d, lm_head)
    if weight.device != hidden_2d.device:
        weight = weight.to(device=hidden_2d.device, non_blocking=True)
    token_block_size = int(token_block_size or os.environ.get("BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK", "1024"))
    vocab_block_size = int(vocab_block_size or os.environ.get("BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK", "8192"))
    reduction_id = {"none": 0, "sum": 1, "mean": 2}[reduction]
    compute_dtype_id = 0 if dtype == torch.float32 else 1
    losses = _TiledLinearCrossEntropy.apply(
        hidden_2d,
        weight,
        labels_1d,
        token_block_size,
        vocab_block_size,
        reduction_id,
        ignore_index,
        compute_dtype_id,
    )
    if reduction == "none":
        return losses.reshape(original_label_shape)
    return losses


@torch.no_grad()
def tiled_linear_argmax(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    *,
    token_block_size: int | None = None,
    vocab_block_size: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Argmax of ``hidden @ lm_head.T`` without materializing full logits."""
    original_shape = hidden.shape[:-1]
    hidden_2d = hidden.reshape(-1, hidden.shape[-1])
    weight, _ = _as_classifier_weight(hidden_2d, lm_head)
    if weight.device != hidden_2d.device:
        weight = weight.to(device=hidden_2d.device, non_blocking=True)
    token_block_size = int(token_block_size or os.environ.get("BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK", "1024"))
    vocab_block_size = int(vocab_block_size or os.environ.get("BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK", "8192"))
    out = torch.empty(hidden_2d.shape[0], device=hidden_2d.device, dtype=torch.long)
    compute_dtype = dtype
    for token_start in range(0, hidden_2d.shape[0], token_block_size):
        token_end = min(hidden_2d.shape[0], token_start + token_block_size)
        h = hidden_2d[token_start:token_end].to(dtype=compute_dtype)
        best_val = torch.full((token_end - token_start,), -torch.inf, device=hidden_2d.device, dtype=torch.float32)
        best_idx = torch.zeros((token_end - token_start,), device=hidden_2d.device, dtype=torch.long)
        for vocab_start in range(0, weight.shape[0], vocab_block_size):
            vocab_end = min(weight.shape[0], vocab_start + vocab_block_size)
            logits = (h @ weight[vocab_start:vocab_end].to(dtype=compute_dtype).transpose(0, 1)).to(torch.float32)
            values, indices = logits.max(dim=-1)
            update = values > best_val
            best_val = torch.where(update, values, best_val)
            best_idx = torch.where(update, indices + vocab_start, best_idx)
        out[token_start:token_end] = best_idx
    return out.reshape(original_shape)


def standard_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    labels: torch.Tensor,
    *,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Reference path that materializes logits; useful for tests and opt-out."""
    weight, transposed = _as_classifier_weight(hidden.reshape(-1, hidden.shape[-1]), lm_head)
    logits = hidden.reshape(-1, hidden.shape[-1]) @ weight.transpose(0, 1)
    return F.cross_entropy(logits, labels.reshape(-1), reduction=reduction, ignore_index=ignore_index)


def use_tiled_linear_ce_default() -> bool:
    return _env_flag("BLOCK_DIFFUSION_USE_TILED_LINEAR_CE", True)
