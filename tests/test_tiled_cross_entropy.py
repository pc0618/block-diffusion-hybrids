# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from block_diffusion_cuda.tiled_cross_entropy import tiled_linear_argmax, tiled_linear_cross_entropy


def _reference_loss(hidden, weight, labels, *, reduction="mean", ignore_index=-100):
    logits = hidden.reshape(-1, hidden.shape[-1]) @ weight.T
    return F.cross_entropy(logits, labels.reshape(-1), reduction=reduction, ignore_index=ignore_index)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_tiled_linear_cross_entropy_matches_standard_loss(reduction):
    torch.manual_seed(0)
    hidden = torch.randn(3, 5, 7, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(13, 7, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 13, (3, 5))

    actual = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=4,
        vocab_block_size=5,
        reduction=reduction,
    )
    expected = _reference_loss(hidden, weight, labels, reduction=reduction)

    assert torch.allclose(actual, expected.view_as(actual), atol=1e-5, rtol=1e-5)


def test_tiled_linear_cross_entropy_matches_standard_gradients():
    torch.manual_seed(1)
    hidden = torch.randn(9, 6, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(17, 6, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 17, (9,))

    actual = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=3,
        vocab_block_size=4,
        reduction="mean",
    )
    actual.backward()
    actual_hidden_grad = hidden.grad.detach().clone()
    actual_weight_grad = weight.grad.detach().clone()

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    expected = _reference_loss(hidden_ref, weight_ref, labels, reduction="mean")
    expected.backward()

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.allclose(actual_hidden_grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(actual_weight_grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_tiled_linear_cross_entropy_respects_ignore_index():
    torch.manual_seed(2)
    hidden = torch.randn(2, 4, 5, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 11, (2, 4))
    labels[0, 1] = -100
    labels[1, 3] = -100

    actual_none = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=2,
        vocab_block_size=3,
        reduction="none",
        ignore_index=-100,
    )
    expected_none = _reference_loss(hidden, weight, labels, reduction="none", ignore_index=-100).view_as(labels)
    assert torch.allclose(actual_none, expected_none, atol=1e-5, rtol=1e-5)

    actual_mean = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=2,
        vocab_block_size=3,
        reduction="mean",
        ignore_index=-100,
    )
    expected_mean = _reference_loss(hidden, weight, labels, reduction="mean", ignore_index=-100)
    assert torch.allclose(actual_mean, expected_mean, atol=1e-5, rtol=1e-5)


def test_tiled_linear_cross_entropy_supports_transposed_weight_and_noncontiguous_inputs():
    torch.manual_seed(3)
    hidden_base = torch.randn(5, 2, 4, dtype=torch.float32)
    hidden = hidden_base.transpose(0, 1).requires_grad_(True)
    labels = torch.randint(0, 9, (5, 2)).transpose(0, 1)
    weight = torch.randn(9, 4, dtype=torch.float32, requires_grad=True)

    actual = tiled_linear_cross_entropy(
        hidden,
        weight.T,
        labels,
        token_block_size=3,
        vocab_block_size=4,
        reduction="sum",
    )
    expected = _reference_loss(hidden, weight, labels, reduction="sum")
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    actual.backward()
    assert hidden.grad is not None


def test_tiled_linear_argmax_matches_standard_argmax():
    torch.manual_seed(4)
    hidden = torch.randn(6, 7)
    weight = torch.randn(19, 7)
    expected = (hidden @ weight.T).argmax(dim=-1)
    actual = tiled_linear_argmax(hidden, weight, token_block_size=2, vocab_block_size=5)
    assert torch.equal(actual, expected)


def test_tiled_linear_cross_entropy_bf16_close_to_standard_bf16():
    if not torch.cuda.is_available():
        pytest.skip("bf16 smoke is CUDA-only")
    torch.manual_seed(5)
    hidden = torch.randn(4, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(23, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 23, (4,), device="cuda")

    actual = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=2,
        vocab_block_size=7,
        reduction="mean",
    )
    expected = _reference_loss(hidden.float(), weight.float(), labels, reduction="mean")
    assert torch.allclose(actual, expected, atol=1e-2, rtol=1e-2)


def test_tiled_linear_cross_entropy_large_vocab_smoke():
    torch.manual_seed(6)
    hidden = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(4096, 16, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 4096, (8,))

    loss = tiled_linear_cross_entropy(
        hidden,
        weight,
        labels,
        token_block_size=2,
        vocab_block_size=257,
        reduction="mean",
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad is not None
    assert weight.grad is not None
