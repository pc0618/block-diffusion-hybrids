# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
import math
from typing import Literal

from .config import ModelConfig

BD3LMValidationObjective = Literal["auto", "mdlm", "bdlm"]


def resolve_bd3lm_validation_config(
    model_config: ModelConfig,
    *,
    seq_len: int,
    objective: BD3LMValidationObjective,
) -> tuple[ModelConfig, str]:
    """Return a config that makes hybrid validation match BD3LM likelihood modes.

    BD3LM's MDLM path scores the whole validation sequence as one diffusion
    block. BD3LM's BDLM path scores all block-denoising rows for the same
    sequence under the block objective, where each row sees only its clean
    prefix and its noisy current block.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    if objective == "auto":
        objective = "bdlm" if model_config.all_block_objective else "mdlm"

    if objective == "mdlm":
        return (
            replace(
                model_config,
                block_size=seq_len,
                window_blocks=1,
                max_seq_len_override=seq_len,
                all_block_objective=False,
                hybrid_all_block_prefix_cache_training_v0=False,
                hybrid_all_block_chunk_size=0,
                hybrid_all_block_prefix_scan_chunk_blocks=0,
                training_objective="bd3lm",
            ),
            "mdlm",
        )

    if objective == "bdlm":
        block_size = int(model_config.block_size)
        if block_size <= 0:
            raise ValueError(f"BDLM validation requires positive block_size, got {block_size}")
        if seq_len % block_size != 0:
            raise ValueError(
                f"BDLM validation requires seq_len divisible by block_size; "
                f"got seq_len={seq_len}, block_size={block_size}"
            )
        return (
            replace(
                model_config,
                window_blocks=max(1, seq_len // block_size),
                max_seq_len_override=seq_len,
                all_block_objective=True,
                training_objective="bd3lm",
            ),
            "bdlm",
        )

    raise ValueError(f"unsupported BD3LM validation objective {objective!r}")


def bd3lm_validation_description(effective_objective: str) -> str:
    if effective_objective == "mdlm":
        return (
            "MDLM/full-sequence NELBO: score each fixed-length validation sequence "
            "as one diffusion block with no prefix cache rows."
        )
    if effective_objective == "bdlm":
        return (
            "BDLM/block NELBO: score all current-block denoising rows for each "
            "fixed-length validation sequence under clean-prefix/noisy-block semantics."
        )
    raise ValueError(f"unsupported effective objective {effective_objective!r}")


def bd3lm_lightning_style_val_fields(nll_per_token: float) -> dict[str, float | bool | str]:
    """Metric aliases matching BD3LM Lightning ``mode=ppl_eval``.

    BD3LM Lightning logs ``val/nll`` as a token-weighted mean NLL and
    ``val/ppl`` as ``exp(val/nll)``.  Hybrid validation uses the same scalar
    contract for checkpoint families that cannot be loaded by the upstream
    Lightning module.
    """
    val_ppl = math.exp(nll_per_token) if math.isfinite(nll_per_token) else float("nan")
    return {
        "bd3lm_lightning_compatible_metric": True,
        "bd3lm_lightning_metric_semantics": (
            "Matches BD3LM Lightning validation metric semantics: val/nll is the "
            "mean token NLL over valid tokens for one sampled corruption interval, "
            "and val/ppl is exp(val/nll). This evaluator uses the hybrid checkpoint "
            "loader and vectorized/chunked scoring kernels rather than Lightning's "
            "Trainer.validate implementation."
        ),
        "val/nll": nll_per_token,
        "val/ppl": val_ppl,
        "official_style_val_nll": nll_per_token,
        "official_style_val_ppl": val_ppl,
    }
