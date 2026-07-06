# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest

from block_diffusion_cuda.eval_bpb import bits_per_byte_from_nll, marin_token_weighted_bpb


def test_bits_per_byte_from_nll_converts_nats_to_bits_per_utf8_byte() -> None:
    nll_nats = 8.0 * math.log(2.0)

    assert bits_per_byte_from_nll(nll_nats, 4) == pytest.approx(2.0)


def test_marin_bpb_matches_token_weighted_batch_average_not_fixed_bpb() -> None:
    # Batch A has low BPB and many tokens; batch B has high BPB and few tokens.
    # Marin eval/.../bpb averages per-batch BPB with token-count weights.
    # Marin eval/.../bpb_fixed is total loss bits divided by total bytes.
    parts = [
        (8.0 * math.log(2.0), 4, 100),  # bpb = 2.0
        (100.0 * math.log(2.0), 25, 1),  # bpb = 4.0
    ]

    marin_bpb, marin_bpb_fixed = marin_token_weighted_bpb(parts)

    assert marin_bpb == pytest.approx((2.0 * 100.0 + 4.0) / 101.0)
    assert marin_bpb_fixed == pytest.approx(108.0 / 29.0)
    assert marin_bpb != pytest.approx(marin_bpb_fixed)

