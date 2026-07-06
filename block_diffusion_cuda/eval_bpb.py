# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoTokenizer

from .bd3lm_validation import (
    bd3lm_lightning_style_val_fields,
    bd3lm_validation_description,
    resolve_bd3lm_validation_config,
)
from .config import ModelConfig
from .data import _with_hf_retry
from .model import DDIT_ATTENTION_VARIANTS, PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS
from .diffusion import BlockDiffusionObjective
from .eval_mcqa import blockwise_score, load_checkpoint
from .train import resolve_device, resolve_precision

MARIN_PALOMA_REVISION = "65cd6fc"
ATTENTION_BASELINE_VARIANTS = set(DDIT_ATTENTION_VARIANTS)


def bits_per_byte_from_nll(nll_nats: float, num_bytes: int) -> float:
    """Convert a summed NLL in nats into bits per UTF-8 byte."""
    if num_bytes <= 0:
        return float("nan")
    return (nll_nats / math.log(2.0)) / num_bytes


def marin_token_weighted_bpb(
    parts: list[tuple[float, int, int]],
) -> tuple[float, float]:
    """Return Marin `bpb` and `bpb_fixed` from (nll_nats, bytes, tokens) parts.

    Marin/Levanter's logged `eval/.../bpb` averages per-batch BPB values with
    token-count weights. Its `eval/.../bpb_fixed` is the byte-weighted value:
    total loss bits divided by total bytes.
    """
    marin_weighted_sum = 0.0
    marin_weight = 0
    total_nll_nats = 0.0
    total_bytes = 0
    for nll_nats, num_bytes, num_tokens in parts:
        if num_bytes <= 0 or num_tokens <= 0:
            continue
        bpb = bits_per_byte_from_nll(nll_nats, num_bytes)
        marin_weighted_sum += bpb * num_tokens
        marin_weight += num_tokens
        total_nll_nats += nll_nats
        total_bytes += num_bytes
    return (
        marin_weighted_sum / marin_weight if marin_weight > 0 else float("nan"),
        bits_per_byte_from_nll(total_nll_nats, total_bytes),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BDLM checkpoints with bits-per-byte.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        choices=(
            "c4_en",
            "paloma",
            "paloma_c4_en",
            "marin_paloma",
            "marin_paloma_c4_en",
            "marin_paloma_subset",
            "diffumamba_paper",
            "fineweb",
            "fineweb_edu",
        ),
        required=True,
    )
    parser.add_argument(
        "--paloma-configs",
        default=os.environ.get("BDLM_EVAL_PALOMA_CONFIGS", ""),
        help=(
            "Whitespace- or comma-separated Paloma configs to evaluate with "
            "--dataset marin_paloma_subset. Example: 'c4_en falcon-refinedweb'."
        ),
    )
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=128,
        help="Maximum accepted text rows per eval set. Use 0 or a negative value to evaluate the full split.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help=(
            "Optional Hugging Face dataset revision. Marin-style Paloma aliases default to "
            f"{MARIN_PALOMA_REVISION!r}."
        ),
    )
    parser.add_argument(
        "--diffusion-score-mode",
        choices=("final_t0", "reverse_chain_argmax", "diffusion_nelbo"),
        default="final_t0",
        help=(
            "final_t0 is the stable blockwise final-denoising pseudo-BPB used by prior runs. "
            "reverse_chain_argmax runs the inference-style reverse chain with deterministic argmax "
            "intermediate predictions, then scores targets under the final t=0 logits; this is a "
            "generation-consistency pseudo-score, not an exact likelihood. diffusion_nelbo "
            "estimates held-out diffusion NLL/BPB by evaluating the training denoising objective "
            "over sampled noising timesteps."
        ),
    )
    parser.add_argument(
        "--score-seed",
        type=int,
        default=0,
        help="Seed for stochastic remasking inside reverse_chain_argmax scoring.",
    )
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=0,
        help=(
            "Optional eval-only cap on context tokens passed to the scorer. "
            "Use this to evaluate long validation rows in smaller memory chunks; "
            "0 keeps the checkpoint's full context window."
        ),
    )
    parser.add_argument(
        "--nelbo-block-chunk-size",
        type=int,
        default=int(os.environ.get("BDLM_EVAL_NELBO_BLOCK_CHUNK_SIZE", "0") or "0"),
        help=(
            "For diffusion_nelbo on all-block BDLM checkpoints, score an intact validation "
            "sequence by chunking the per-block denoising rows instead of materializing the "
            "full all-block forward at once. 0 keeps the default objective.loss path."
        ),
    )
    parser.add_argument(
        "--nelbo-document-mode",
        choices=("packed_stream", "document_chunks", "mixed_by_dataset"),
        default=os.environ.get("BDLM_EVAL_NELBO_DOCUMENT_MODE", "packed_stream"),
        help=(
            "For diffusion_nelbo, packed_stream concatenates examples with EOS before fixed-length scoring. "
            "document_chunks resets at each text row and only chunks within a document; shorter rows are "
            "padded to the eval sequence length but only real tokens contribute to NELBO/PPL. "
            "mixed_by_dataset uses packed_stream for short DiffuMamba paper datasets and document_chunks "
            "for long PubMed/ArXiv rows."
        ),
    )
    parser.add_argument(
        "--nelbo-eval-batch-size",
        type=int,
        default=int(os.environ.get("BDLM_EVAL_NELBO_BATCH_SIZE", "1") or "1"),
        help=(
            "For diffusion_nelbo, batch this many fixed-length validation chunks per model call. "
            "For all-block BDLM rows, the effective block-row chunk size is multiplied by this "
            "batch size so each forward sees the same number of blocks per sequence as the "
            "single-sequence path. OOM retry still halves the resulting block-row chunk."
        ),
    )
    parser.add_argument(
        "--nelbo-full-all-block",
        action="store_true",
        default=os.environ.get("BDLM_EVAL_NELBO_FULL_ALL_BLOCK", "0").lower() in {"1", "true", "yes", "on"},
        help=(
            "For chunkable all-block BDLM NELBO eval, try to score every active block in the "
            "current eval batch in one forward. If the full all-block forward OOMs, the existing "
            "retry path halves the block-row chunk size."
        ),
    )
    parser.add_argument(
        "--nelbo-time-samples",
        type=int,
        default=int(os.environ.get("BDLM_EVAL_NELBO_TIME_SAMPLES", "1") or "1"),
        help=(
            "For diffusion_nelbo, score each validation sequence with this many independent "
            "sampled timestep/mask corruptions and average the masked-token CE before converting "
            "to sequence-token PPL/BPB. Values greater than 1 reduce Monte Carlo variance."
        ),
    )
    parser.add_argument(
        "--bd3lm-validation-objective",
        choices=("auto", "mdlm", "bdlm"),
        default=os.environ.get("BDLM_EVAL_BD3LM_OBJECTIVE", "auto"),
        help=(
            "For diffusion_nelbo, choose BD3LM-style likelihood semantics. "
            "mdlm scores the whole eval sequence as one diffusion block. bdlm scores "
            "all clean-prefix/noisy-current-block rows. auto preserves the checkpoint "
            "family: all-block checkpoints use bdlm, others use mdlm."
        ),
    )
    parser.add_argument(
        "--holdout-mod",
        type=int,
        default=int(os.environ.get("BDLM_EVAL_FINEWEB_HOLDOUT_MOD", "100")),
        help="For FineWeb/FineWeb-Edu evals, keep rows whose stable text hash modulo this value matches holdout-bucket.",
    )
    parser.add_argument(
        "--holdout-bucket",
        type=int,
        default=int(os.environ.get("BDLM_EVAL_FINEWEB_HOLDOUT_BUCKET", "99")),
        help="For FineWeb/FineWeb-Edu evals, selected stable text-hash bucket.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--tokenizer", default="gpt2")
    return parser.parse_args()


@dataclass(frozen=True)
class EvalSet:
    label: str
    hf_name: str
    config_name: str
    split: str
    revision: str | None = None


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _paloma_revision(dataset_name: str, revision: str | None) -> str | None:
    if revision is not None:
        return revision
    if dataset_name in {"marin_paloma", "marin_paloma_c4_en", "marin_paloma_subset"}:
        return MARIN_PALOMA_REVISION
    return None


def _parse_config_list(value: str) -> list[str]:
    return [item for item in value.replace(",", " ").split() if item]


def _resolve_eval_sets(
    dataset_name: str,
    split: str | None,
    revision: str | None,
    paloma_configs: str = "",
) -> list[EvalSet]:
    if dataset_name == "c4_en":
        return [EvalSet("c4_en", "allenai/c4", "en", split or "validation", revision)]
    if dataset_name == "diffumamba_paper":
        if split:
            raise ValueError("--dataset diffumamba_paper uses per-dataset paper splits; do not pass --split")
        return [
            EvalSet("diffumamba_paper/ptb", "allenai/paloma", "ptb", "val", _paloma_revision("marin_paloma_subset", revision)),
            EvalSet("diffumamba_paper/wikitext103", "Salesforce/wikitext", "wikitext-103-raw-v1", "test", revision),
            EvalSet("diffumamba_paper/lm1b", "FrankCCCCC/lm1b", "default", "test", revision),
            EvalSet("diffumamba_paper/lambada", "EleutherAI/lambada_openai", "default", "test", revision),
            EvalSet("diffumamba_paper/ag_news", "fancyzhx/ag_news", "default", "test", revision),
            # The original HF `scientific_papers` loader is script-backed and
            # is rejected by recent `datasets`. These CCDV mirrors expose the
            # same paper-style PubMed/ArXiv domains with native streaming.
            EvalSet("diffumamba_paper/pubmed", "ccdv/pubmed-summarization", "document", "test", revision),
            EvalSet("diffumamba_paper/arxiv", "ccdv/arxiv-summarization", "document", "test", revision),
        ]
    if dataset_name in {"paloma_c4_en", "marin_paloma_c4_en"}:
        return [
            EvalSet(
                "paloma/c4_en",
                "allenai/paloma",
                "c4_en",
                split or "val",
                _paloma_revision(dataset_name, revision),
            )
        ]
    if dataset_name == "fineweb":
        return [
            EvalSet(
                "fineweb/sample-10BT/hash_holdout",
                "HuggingFaceFW/fineweb",
                "sample-10BT",
                split or "train",
                revision,
            )
        ]
    if dataset_name == "fineweb_edu":
        return [
            EvalSet(
                "fineweb_edu/sample-10BT/hash_holdout",
                "HuggingFaceFW/fineweb-edu",
                "sample-10BT",
                split or "train",
                revision,
            )
        ]
    if dataset_name in {"paloma", "marin_paloma"}:
        paloma_revision = _paloma_revision(dataset_name, revision)
        configs = _with_hf_retry(
            "get_dataset_config_names(allenai/paloma)",
            lambda: get_dataset_config_names("allenai/paloma", revision=paloma_revision, token=_hf_token()),
        )
        return [
            EvalSet(f"paloma/{config}", "allenai/paloma", config, split or "val", paloma_revision)
            for config in configs
        ]
    if dataset_name == "marin_paloma_subset":
        paloma_revision = _paloma_revision(dataset_name, revision)
        configs = _parse_config_list(paloma_configs)
        if not configs:
            raise ValueError("--dataset marin_paloma_subset requires --paloma-configs or BDLM_EVAL_PALOMA_CONFIGS")
        available = set(
            _with_hf_retry(
                "get_dataset_config_names(allenai/paloma)",
                lambda: get_dataset_config_names("allenai/paloma", revision=paloma_revision, token=_hf_token()),
            )
        )
        missing = sorted(set(configs) - available)
        if missing:
            raise ValueError(f"unknown Paloma configs for revision {paloma_revision}: {missing}")
        return [
            EvalSet(f"paloma/{config}", "allenai/paloma", config, split or "val", paloma_revision)
            for config in configs
        ]
    raise ValueError(f"unsupported dataset {dataset_name!r}")


def _load_text_rows(eval_set: EvalSet):
    return _with_hf_retry(
        f"load_dataset({eval_set.hf_name}, {eval_set.config_name}, streaming=True)",
        lambda: load_dataset(
            eval_set.hf_name,
            eval_set.config_name,
            split=eval_set.split,
            streaming=True,
            revision=eval_set.revision,
            token=_hf_token(),
        ),
    )


def _row_text(row: dict[str, object]) -> str | None:
    for key in ("text", "sentence", "article", "abstract"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _score_dataset(
    *,
    model,
    model_config: ModelConfig,
    tokenizer,
    device: torch.device,
    precision: str,
    label: str,
    hf_name: str,
    config_name: str,
    split: str,
    revision: str | None,
    max_examples: int,
    diffusion_score_mode: str,
    score_seed: int,
    max_context_tokens: int,
    progress_every: int,
    holdout_mod: int,
    holdout_bucket: int,
) -> dict[str, object]:
    eval_set = EvalSet(label, hf_name, config_name, split, revision)
    ds = _load_text_rows(eval_set)
    total_logprob = 0.0
    total_bytes = 0
    total_tokens = 0
    marin_bpb_weighted_sum = 0.0
    marin_bpb_weight = 0.0
    examples = 0
    scanned_examples = 0
    full_eval = max_examples <= 0
    for row in ds:
        text = _row_text(row)
        if not text:
            continue
        scanned_examples += 1
        if label.startswith("fineweb"):
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, byteorder="big", signed=False) % holdout_mod
            if bucket != holdout_bucket:
                continue
        byte_count = len(text.encode("utf-8"))
        if byte_count == 0:
            continue
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids:
            continue
        score = blockwise_score(
            model,
            model_config,
            prefix_tokens=[],
            target_tokens=token_ids,
            device=device,
            precision=precision,
            diffusion_score_mode=diffusion_score_mode,
            score_seed=score_seed + examples,
            max_context_tokens=max_context_tokens if max_context_tokens > 0 else None,
        )
        total_logprob += score
        total_bytes += byte_count
        total_tokens += len(token_ids)
        row_bpb = bits_per_byte_from_nll(-score, byte_count)
        marin_bpb_weighted_sum += row_bpb * len(token_ids)
        marin_bpb_weight += len(token_ids)
        examples += 1
        if progress_every > 0 and examples % progress_every == 0:
            print(
                json.dumps(
                    {
                        "event": "bpb_progress",
                        "dataset": label,
                        "examples": examples,
                        "scanned_examples": scanned_examples,
                        "num_bytes": total_bytes,
                        "num_tokens": total_tokens,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        if not full_eval and examples >= max_examples:
            break
    bits_per_byte = float("nan")
    nll_per_token = float("nan")
    if total_bytes > 0:
        bits_per_byte = bits_per_byte_from_nll(-total_logprob, total_bytes)
    if total_tokens > 0:
        nll_per_token = (-total_logprob) / total_tokens
    marin_bits_per_byte = (
        marin_bpb_weighted_sum / marin_bpb_weight if marin_bpb_weight > 0 else float("nan")
    )
    metric_name = "pseudo_bpb"
    if diffusion_score_mode == "diffusion_nelbo":
        metric_name = "diffusion_nelbo_bpb"
    return {
        "dataset": label,
        "hf_dataset": hf_name,
        "hf_config": config_name,
        "split": split,
        "revision": revision,
        "full_eval": full_eval,
        "max_examples": None if full_eval else max_examples,
        "diffusion_score_mode": diffusion_score_mode,
        "score_seed": score_seed,
        "max_context_tokens": max_context_tokens if max_context_tokens > 0 else None,
        "holdout_mod": holdout_mod if label.startswith("fineweb") else None,
        "holdout_bucket": holdout_bucket if label.startswith("fineweb") else None,
        "num_examples": examples,
        "num_scanned_examples": scanned_examples,
        "num_bytes": total_bytes,
        "num_tokens": total_tokens,
        "bits_per_byte": bits_per_byte,
        "marin_bits_per_byte": marin_bits_per_byte,
        "marin_bits_per_byte_fixed": bits_per_byte,
        "marin_bpb_semantics": (
            "Matches Marin/Levanter eval/.../bpb: per-eval-batch bits-per-byte "
            "averaged with token-count weights. marin_bits_per_byte_fixed matches "
            "Marin/Levanter eval/.../bpb_fixed: total loss bits divided by total bytes."
        ),
        "metric_name": metric_name,
        "nll_per_token_nats": nll_per_token,
    }


def _pack_text_stream_for_diffusion_nelbo(
    ds,
    *,
    tokenizer,
    label: str,
    seq_len: int,
    eos_token_id: int,
    max_examples: int,
    holdout_mod: int,
    holdout_bucket: int,
):
    buffer: list[int] = []
    byte_buffer = 0
    scanned_examples = 0
    accepted_examples = 0
    full_eval = max_examples <= 0
    for row in ds:
        text = _row_text(row)
        if not text:
            continue
        scanned_examples += 1
        if label.startswith("fineweb"):
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, byteorder="big", signed=False) % holdout_mod
            if bucket != holdout_bucket:
                continue
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids:
            continue
        byte_buffer += len(text.encode("utf-8"))
        buffer.extend(token_ids)
        buffer.append(eos_token_id)
        accepted_examples += 1
        while len(buffer) >= seq_len:
            tokens = buffer[:seq_len]
            del buffer[:seq_len]
            # Attribute bytes to the emitted packed sequence by GPT-2's realized text bytes.
            # This keeps BPB denominator aligned to the exact tokens scored, including EOS.
            packed_text = tokenizer.decode(tokens)
            packed_bytes = len(packed_text.encode("utf-8"))
            yield tokens, packed_bytes, accepted_examples, scanned_examples
        if not full_eval and accepted_examples >= max_examples:
            break


def _document_chunks_for_diffusion_nelbo(
    ds,
    *,
    tokenizer,
    label: str,
    seq_len: int,
    eos_token_id: int,
    pad_token_id: int,
    max_examples: int,
    holdout_mod: int,
    holdout_bucket: int,
):
    scanned_examples = 0
    accepted_examples = 0
    full_eval = max_examples <= 0
    for row in ds:
        text = _row_text(row)
        if not text:
            continue
        scanned_examples += 1
        if label.startswith("fineweb"):
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, byteorder="big", signed=False) % holdout_mod
            if bucket != holdout_bucket:
                continue
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids:
            continue
        token_ids = token_ids + [eos_token_id]
        accepted_examples += 1
        for chunk_start in range(0, len(token_ids), seq_len):
            chunk = token_ids[chunk_start : chunk_start + seq_len]
            valid_len = len(chunk)
            if valid_len <= 0:
                continue
            padded = chunk + [pad_token_id] * (seq_len - valid_len)
            valid_mask = [True] * valid_len + [False] * (seq_len - valid_len)
            chunk_text = tokenizer.decode(chunk)
            chunk_bytes = len(chunk_text.encode("utf-8"))
            yield padded, valid_mask, chunk_bytes, accepted_examples, scanned_examples
        if not full_eval and accepted_examples >= max_examples:
            break


def _masked_real_positions(
    masked_positions: torch.Tensor,
    valid_positions: torch.Tensor,
    *,
    rescue_empty: bool = True,
) -> torch.Tensor:
    masked = masked_positions & valid_positions
    if not rescue_empty:
        return masked
    needs_rescue = valid_positions.any(dim=-1) & ~masked.any(dim=-1)
    if needs_rescue.any():
        rescue = valid_positions.to(dtype=torch.long).argmax(dim=-1)
        masked[needs_rescue, rescue[needs_rescue]] = True
    return masked


def _index_corrupted_batch(batch, indices: torch.Tensor):
    return type(batch)(
        context_tokens=batch.context_tokens.index_select(0, indices),
        target_tokens=batch.target_tokens.index_select(0, indices),
        noisy_tokens=batch.noisy_tokens.index_select(0, indices),
        masked_positions=batch.masked_positions.index_select(0, indices),
        timesteps=batch.timesteps.index_select(0, indices),
        context_lengths=None if batch.context_lengths is None else batch.context_lengths.index_select(0, indices),
        full_sequence_mode=batch.full_sequence_mode,
        loss_weights=None if batch.loss_weights is None else batch.loss_weights.index_select(0, indices),
        loss_token_mask=None if batch.loss_token_mask is None else batch.loss_token_mask.index_select(0, indices),
    )


def _loss_stats_from_lm_stats(
    lm_stats: dict[str, torch.Tensor],
    *,
    use_block_mean_loss: bool = False,
) -> tuple[float, float, float]:
    masked = float(lm_stats["masked_counts"].sum().detach())
    if masked <= 0:
        return float("nan"), 0.0, 0.0
    if use_block_mean_loss:
        loss = float(lm_stats["mean_loss"].detach())
    else:
        loss = float(
            (lm_stats["per_block_loss"] * lm_stats["masked_counts"]).sum().detach()
            / lm_stats["masked_counts"].sum().detach().clamp_min(1.0)
        )
    acc = float((lm_stats["per_block_accuracy"] * lm_stats["masked_counts"]).sum().detach())
    return loss, masked, acc


def _nll_count_from_objective_stats(stats: dict[str, torch.Tensor]) -> tuple[float, float, float]:
    if "bd3lm_token_nll" in stats and "bd3lm_token_count" in stats:
        count = float(stats["bd3lm_token_count"].detach())
        loss = float(stats["bd3lm_token_nll"].detach())
        acc_count = float(stats.get("num_corrupted", stats["num_masked"]).detach())
        acc_num = float(stats["masked_accuracy"].detach()) * acc_count
        return loss, count, acc_num
    count = float(stats["num_masked"].detach())
    loss = float(stats.get("token_weighted_lm_loss", stats["loss"]).detach())
    acc_num = float(stats["masked_accuracy"].detach()) * count
    return loss, count, acc_num


def _eval_packed_prefix_all_blocks_token_weighted(
    *,
    model,
    objective: BlockDiffusionObjective,
    tokens: torch.Tensor,
    valid_mask: torch.Tensor | None,
    generator: torch.Generator,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype,
) -> dict[str, float]:
    raw_model = model.module if hasattr(model, "module") else model
    if objective.config.variant not in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS:
        raise ValueError(f"variant={objective.config.variant!r} does not support packed all-block prefix caches")

    batches = objective.prepare_all_blocks(tokens, generator=generator)
    if valid_mask is not None:
        block_size = max(1, int(objective.config.block_size))
        num_blocks = tokens.shape[1] // block_size
        target_valid_mask = valid_mask.view(valid_mask.shape[0], num_blocks, block_size)
        for block_index, batch in enumerate(batches):
            batch.loss_token_mask = target_valid_mask[:, block_index]
            batch.masked_positions = _masked_real_positions(
                batch.masked_positions,
                target_valid_mask[:, block_index],
                rescue_empty=not objective._uses_bd3lm_objective(),
            )

    with torch.autocast(device_type=tokens.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
        prefix_caches = raw_model.build_all_block_prefix_caches_v0(tokens)
        stats = objective._loss_on_packed_prefix_cached_all_blocks_lite(
            model,
            batches,
            prefix_caches=prefix_caches,
            generator=generator,
        )

    nll_per_masked_token, masked, acc_num = _nll_count_from_objective_stats(stats)
    if masked <= 0:
        return {"nll_per_masked_token": float("nan"), "masked": 0.0, "masked_acc_num": 0.0}
    return {
        "nll_per_masked_token": nll_per_masked_token,
        "masked": masked,
        "masked_acc_num": acc_num,
    }


def _eval_sequence_diffusion_nelbo(
    *,
    model,
    objective: BlockDiffusionObjective,
    model_config: ModelConfig,
    tokens: torch.Tensor,
    valid_mask: torch.Tensor | None,
    generator: torch.Generator,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype,
    nelbo_block_chunk_size: int,
    nelbo_full_all_block: bool,
) -> dict[str, float]:
    chunkable_all_block = (
        model_config.all_block_objective
        and (
            model_config.variant in ATTENTION_BASELINE_VARIANTS
            or model_config.variant == "diffumamba_h"
            or model_config.variant == "diffumamba_h_partial_bwd"
        )
    )
    packed_prefix_all_block = (
        model_config.all_block_objective
        and model_config.variant in PACKED_ALL_BLOCK_PREFIX_CACHE_VARIANTS
        and model_config.variant != "diffumamba_h_partial_bwd"
    )
    if (nelbo_full_all_block or nelbo_block_chunk_size > 0) and chunkable_all_block:
        batch = objective.prepare_all_blocks_vectorized(tokens, generator=generator)
        target_valid_mask = None
        if valid_mask is not None:
            block_size = max(1, int(model_config.block_size))
            target_valid_mask = (
                valid_mask.view(valid_mask.shape[0], -1, block_size)
                .transpose(0, 1)
                .reshape(-1, block_size)
            )
            batch.loss_token_mask = target_valid_mask
            batch.masked_positions = _masked_real_positions(
                batch.masked_positions,
                target_valid_mask,
                rescue_empty=not objective._uses_bd3lm_objective(),
            )
        total_examples = int(batch.target_tokens.shape[0])
        chunk_size = total_examples if nelbo_full_all_block else max(1, int(nelbo_block_chunk_size))
        sequence_nll_masked = 0.0
        sequence_masked = 0.0
        sequence_acc_num = 0.0
        start = 0
        while start < total_examples:
            end = min(start + chunk_size, total_examples)
            chunk = None
            try:
                chunk = objective._slice_corrupted_batch(batch, start, end)
                if chunk.context_lengths is not None and chunk.context_lengths.numel() > 0:
                    max_context_len = int(chunk.context_lengths.max().item())
                    chunk.context_tokens = chunk.context_tokens[:, :max_context_len]
                with torch.autocast(device_type=tokens.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    stats = objective._loss_on_batch(model, chunk, generator=generator)
                chunk_loss, chunk_masked, chunk_acc_num = _nll_count_from_objective_stats(stats)
                sequence_acc_num += chunk_acc_num
            except torch.cuda.OutOfMemoryError:
                if chunk_size <= 1:
                    raise
                del chunk
                torch.cuda.empty_cache()
                next_chunk_size = max(1, chunk_size // 2)
                print(
                    json.dumps(
                        {
                            "event": "nelbo_block_chunk_oom_retry",
                            "requested_chunk_size": chunk_size,
                            "retry_chunk_size": next_chunk_size,
                            "start": start,
                            "total_examples": total_examples,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                chunk_size = next_chunk_size
                continue
            sequence_nll_masked += chunk_loss * chunk_masked
            sequence_masked += chunk_masked
            start = end
            del chunk
        del batch
        nll_per_masked_token = sequence_nll_masked / sequence_masked if sequence_masked > 0 else float("nan")
        masked = sequence_masked
        masked_acc_num = sequence_acc_num
    elif (nelbo_full_all_block or nelbo_block_chunk_size > 0) and packed_prefix_all_block:
        packed_stats = _eval_packed_prefix_all_blocks_token_weighted(
            model=model,
            objective=objective,
            tokens=tokens,
            valid_mask=valid_mask,
            generator=generator,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
        )
        nll_per_masked_token = packed_stats["nll_per_masked_token"]
        masked = packed_stats["masked"]
        masked_acc_num = packed_stats["masked_acc_num"]
    else:
        with torch.autocast(device_type=tokens.device.type, dtype=autocast_dtype, enabled=autocast_enabled):
            if valid_mask is None:
                stats = objective.loss(model, tokens, generator=generator)
            elif model_config.all_block_objective and model_config.variant in ATTENTION_BASELINE_VARIANTS:
                batch = objective.prepare_all_blocks_reference_baseline(tokens, generator=generator)
                batch.loss_token_mask = valid_mask
                batch.masked_positions = _masked_real_positions(
                    batch.masked_positions,
                    valid_mask,
                    rescue_empty=not objective._uses_bd3lm_objective(),
                )
                stats = objective._loss_on_batch(model, batch, generator=generator)
            else:
                batch = objective.prepare_batch(tokens, generator=generator)
                block_size = max(1, int(model_config.block_size))
                num_blocks = tokens.shape[1] // block_size
                target_block = batch.context_tokens.shape[1] // block_size
                target_valid_mask = valid_mask.view(valid_mask.shape[0], num_blocks, block_size)[:, target_block]
                batch.loss_token_mask = target_valid_mask
                batch.masked_positions = _masked_real_positions(
                    batch.masked_positions,
                    target_valid_mask,
                    rescue_empty=not objective._uses_bd3lm_objective(),
                )
                stats = objective._loss_on_batch(model, batch, generator=generator)
        nll_per_masked_token, masked, masked_acc_num = _nll_count_from_objective_stats(stats)
    return {
        "nll_per_masked_token": nll_per_masked_token,
        "masked": masked,
        "masked_acc_num": masked_acc_num,
    }


def _score_dataset_diffusion_nelbo(
    *,
    model,
    model_config: ModelConfig,
    tokenizer,
    device: torch.device,
    precision: str,
    label: str,
    hf_name: str,
    config_name: str,
    split: str,
    revision: str | None,
    max_examples: int,
    max_context_tokens: int,
    score_seed: int,
    progress_every: int,
    holdout_mod: int,
    holdout_bucket: int,
    nelbo_block_chunk_size: int,
    nelbo_document_mode: str,
    nelbo_time_samples: int,
    nelbo_eval_batch_size: int,
    nelbo_full_all_block: bool,
    bd3lm_validation_objective: str,
) -> dict[str, object]:
    eval_set = EvalSet(label, hf_name, config_name, split, revision)
    ds = _load_text_rows(eval_set)
    autocast_enabled, autocast_dtype = resolve_precision(
        type("TrainLike", (), {"precision": precision, "bf16": precision in {"auto", "bf16"}})(),
        device,
    )
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    seq_len = model_config.max_seq_len
    if max_context_tokens > 0:
        capped_seq_len = min(seq_len, max_context_tokens)
        block_size = max(1, int(model_config.block_size))
        requested_bdlm = (
            bd3lm_validation_objective == "bdlm"
            or (bd3lm_validation_objective == "auto" and model_config.all_block_objective)
        )
        if requested_bdlm:
            capped_seq_len = (capped_seq_len // block_size) * block_size
            if capped_seq_len <= 0:
                raise ValueError(
                    f"--max-context-tokens={max_context_tokens} is smaller than block_size={block_size}"
                )
        elif capped_seq_len <= 0:
            raise ValueError(f"--max-context-tokens={max_context_tokens} produced an empty eval sequence")
        seq_len = capped_seq_len

    eval_model_config, effective_bd3lm_objective = resolve_bd3lm_validation_config(
        model_config,
        seq_len=seq_len,
        objective=bd3lm_validation_objective,  # type: ignore[arg-type]
    )
    objective = BlockDiffusionObjective(eval_model_config)
    total_nll_masked = 0.0
    total_nll_tokens = 0.0
    total_tokens = 0
    total_bytes = 0
    marin_bpb_weighted_sum = 0.0
    marin_bpb_weight = 0.0
    total_masked = 0.0
    total_corruption_samples = 0
    acc_num = 0.0
    sequences = 0
    examples = 0
    scanned_examples = 0
    generator = torch.Generator(device=device)
    generator.manual_seed(score_seed)
    effective_document_mode = nelbo_document_mode
    if nelbo_document_mode == "mixed_by_dataset":
        if label.endswith("/pubmed") or label.endswith("/arxiv"):
            effective_document_mode = "document_chunks"
        else:
            effective_document_mode = "packed_stream"

    eval_batch_size = max(1, int(nelbo_eval_batch_size))

    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1

    with torch.inference_mode():
        if effective_document_mode == "packed_stream":
            sequence_iter = (
                (token_ids, None, byte_count, examples, scanned_examples)
                for token_ids, byte_count, examples, scanned_examples in _pack_text_stream_for_diffusion_nelbo(
                    ds,
                    tokenizer=tokenizer,
                    label=label,
                    seq_len=seq_len,
                    eos_token_id=eos_token_id,
                    max_examples=max_examples,
                    holdout_mod=holdout_mod,
                    holdout_bucket=holdout_bucket,
                )
            )
        else:
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
            sequence_iter = _document_chunks_for_diffusion_nelbo(
                ds,
                tokenizer=tokenizer,
                label=label,
                seq_len=seq_len,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                max_examples=max_examples,
                holdout_mod=holdout_mod,
                holdout_bucket=holdout_bucket,
            )

        batch_items: list[tuple[list[int], list[bool] | None, int, int, int]] = []

        def flush_batch() -> None:
            nonlocal total_nll_masked
            nonlocal total_nll_tokens
            nonlocal total_tokens
            nonlocal total_bytes
            nonlocal total_masked
            nonlocal total_corruption_samples
            nonlocal acc_num
            nonlocal sequences
            nonlocal examples
            nonlocal scanned_examples
            nonlocal marin_bpb_weighted_sum
            nonlocal marin_bpb_weight
            nonlocal batch_items

            if not batch_items:
                return

            token_batch = [item[0] for item in batch_items]
            valid_batch = [item[1] for item in batch_items]
            byte_count = sum(item[2] for item in batch_items)
            examples = batch_items[-1][3]
            scanned_examples = batch_items[-1][4]
            tokens = torch.tensor(token_batch, dtype=torch.long, device=device)
            if any(valid_positions is not None for valid_positions in valid_batch):
                valid_mask = torch.tensor(
                    [
                        valid_positions
                        if valid_positions is not None
                        else [True] * len(token_ids)
                        for token_ids, valid_positions in zip(token_batch, valid_batch, strict=True)
                    ],
                    dtype=torch.bool,
                    device=device,
                )
            else:
                valid_mask = None

            batch_token_count = sum(
                len(token_ids) if valid_positions is None else int(sum(valid_positions))
                for token_ids, valid_positions in zip(token_batch, valid_batch, strict=True)
            )
            batch_sequences = len(batch_items)
            batch_nll_masked = 0.0
            batch_masked = 0.0
            batch_acc_num = 0.0
            time_samples = max(1, int(nelbo_time_samples))
            for _sample_index in range(time_samples):
                eval_stats = _eval_sequence_diffusion_nelbo(
                    model=model,
                    objective=objective,
                    model_config=eval_model_config,
                    tokens=tokens,
                    valid_mask=valid_mask,
                    generator=generator,
                    autocast_enabled=autocast_enabled,
                    autocast_dtype=autocast_dtype,
                    nelbo_block_chunk_size=nelbo_block_chunk_size * tokens.shape[0],
                    nelbo_full_all_block=nelbo_full_all_block,
                )
                sample_masked = eval_stats["masked"]
                if sample_masked <= 0:
                    continue
                batch_nll_masked += eval_stats["nll_per_masked_token"] * sample_masked
                batch_masked += sample_masked
                batch_acc_num += eval_stats["masked_acc_num"]
                total_corruption_samples += 1
            nll_per_masked_token = batch_nll_masked / batch_masked if batch_masked > 0 else float("nan")
            total_nll_masked += nll_per_masked_token * batch_masked
            batch_nll_tokens = nll_per_masked_token * batch_token_count
            total_nll_tokens += batch_nll_tokens
            total_masked += batch_masked
            acc_num += batch_acc_num
            total_tokens += batch_token_count
            total_bytes += byte_count
            if byte_count > 0 and batch_token_count > 0:
                batch_bpb = bits_per_byte_from_nll(batch_nll_tokens, byte_count)
                marin_bpb_weighted_sum += batch_bpb * batch_token_count
                marin_bpb_weight += batch_token_count
            sequences += batch_sequences
            if progress_every > 0 and sequences % progress_every == 0:
                print(
                    json.dumps(
                        {
                            "event": "diffusion_nelbo_progress",
                            "dataset": label,
                            "sequences": sequences,
                            "examples": examples,
                            "scanned_examples": scanned_examples,
                            "num_bytes": total_bytes,
                            "num_tokens": total_tokens,
                            "num_masked": total_masked,
                            "nelbo_time_samples": max(1, int(nelbo_time_samples)),
                            "num_corruption_samples": total_corruption_samples,
                            "nelbo_document_mode": nelbo_document_mode,
                            "effective_nelbo_document_mode": effective_document_mode,
                            "nelbo_eval_batch_size": eval_batch_size,
                            "nelbo_block_chunk_size": nelbo_block_chunk_size if nelbo_block_chunk_size > 0 else None,
                            "effective_nelbo_block_chunk_size": (
                                nelbo_block_chunk_size * tokens.shape[0]
                                if nelbo_block_chunk_size > 0
                                else None
                            ),
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            batch_items = []

        local_sequence_index = 0
        for item in sequence_iter:
            examples = item[3]
            scanned_examples = item[4]
            if local_sequence_index % world_size != rank:
                local_sequence_index += 1
                continue
            batch_items.append(item)
            local_sequence_index += 1
            if len(batch_items) >= eval_batch_size:
                flush_batch()
        flush_batch()

    if distributed:
        sum_values = torch.tensor(
            [
                total_nll_masked,
                total_nll_tokens,
                float(total_tokens),
                float(total_bytes),
                total_masked,
                float(total_corruption_samples),
                acc_num,
                float(sequences),
                marin_bpb_weighted_sum,
                marin_bpb_weight,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(sum_values, op=dist.ReduceOp.SUM)
        max_values = torch.tensor(
            [float(examples), float(scanned_examples)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(max_values, op=dist.ReduceOp.MAX)
        total_nll_masked = float(sum_values[0].item())
        total_nll_tokens = float(sum_values[1].item())
        total_tokens = int(round(float(sum_values[2].item())))
        total_bytes = int(round(float(sum_values[3].item())))
        total_masked = float(sum_values[4].item())
        total_corruption_samples = int(round(float(sum_values[5].item())))
        acc_num = float(sum_values[6].item())
        sequences = int(round(float(sum_values[7].item())))
        marin_bpb_weighted_sum = float(sum_values[8].item())
        marin_bpb_weight = float(sum_values[9].item())
        examples = int(round(float(max_values[0].item())))
        scanned_examples = int(round(float(max_values[1].item())))

    nll_per_token = total_nll_tokens / total_tokens if total_tokens > 0 else float("nan")
    bits_per_byte = bits_per_byte_from_nll(total_nll_tokens, total_bytes)
    marin_bits_per_byte = (
        marin_bpb_weighted_sum / marin_bpb_weight if marin_bpb_weight > 0 else float("nan")
    )
    masked_accuracy = acc_num / total_masked if total_masked > 0 else float("nan")
    val_fields = bd3lm_lightning_style_val_fields(nll_per_token)
    return {
        "dataset": label,
        "hf_dataset": hf_name,
        "hf_config": config_name,
        "split": split,
        "revision": revision,
        "full_eval": max_examples <= 0,
        "max_examples": None if max_examples <= 0 else max_examples,
        "max_context_tokens": max_context_tokens if max_context_tokens > 0 else None,
        "effective_seq_len": seq_len,
        "checkpoint_block_size": model_config.block_size,
        "eval_block_size": eval_model_config.block_size,
        "diffusion_score_mode": "diffusion_nelbo",
        "bd3lm_validation_objective": bd3lm_validation_objective,
        "effective_bd3lm_validation_objective": effective_bd3lm_objective,
        "bd3lm_validation_semantics": bd3lm_validation_description(effective_bd3lm_objective),
        "loss_aggregation": "bd3lm_sequence_token_weighted",
        "time_sample_aggregation": "sequence_token_weighted_mean_over_sampled_corruptions",
        "nelbo_time_samples": max(1, int(nelbo_time_samples)),
        "nelbo_document_mode": nelbo_document_mode,
        "effective_nelbo_document_mode": effective_document_mode,
        "nelbo_eval_batch_size": eval_batch_size,
        "nelbo_full_all_block": bool(nelbo_full_all_block),
        "distributed_world_size": world_size,
        "nelbo_block_chunk_size": nelbo_block_chunk_size if nelbo_block_chunk_size > 0 else None,
        "score_seed": score_seed,
        "holdout_mod": holdout_mod if label.startswith("fineweb") else None,
        "holdout_bucket": holdout_bucket if label.startswith("fineweb") else None,
        "num_examples": examples,
        "num_scanned_examples": scanned_examples,
        "num_sequences": sequences,
        "num_bytes": total_bytes,
        "num_tokens": total_tokens,
        "num_masked": total_masked,
        "num_corruption_samples": total_corruption_samples,
        "masked_accuracy": masked_accuracy,
        "bits_per_byte": bits_per_byte,
        "token_weighted_bits_per_byte": marin_bits_per_byte,
        "marin_bits_per_byte": marin_bits_per_byte,
        "marin_bits_per_byte_fixed": bits_per_byte,
        "marin_bpb_semantics": (
            "Matches Marin/Levanter eval/.../bpb: per-eval-batch bits-per-byte "
            "averaged with token-count weights. marin_bits_per_byte_fixed matches "
            "Marin/Levanter eval/.../bpb_fixed: total loss bits divided by total bytes."
        ),
        "metric_name": "diffusion_nelbo_bpb",
        "unified_metric_name": "sequence_token_weighted_nelbo_ppl",
        "nll_per_token_nats": nll_per_token,
        "ppl_nelbo_upper_bound": val_fields["val/ppl"],
        **val_fields,
        "masked_nll_sum_nats": total_nll_masked,
        "token_nll_estimate_sum_nats": total_nll_tokens,
    }


def main() -> None:
    args = parse_args()
    distributed = "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, token=_hf_token())
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, model_config = load_checkpoint(args.checkpoint, device)
    eval_sets = _resolve_eval_sets(args.dataset, args.split, args.revision, args.paloma_configs)
    if args.diffusion_score_mode == "diffusion_nelbo":
        results = [
            _score_dataset_diffusion_nelbo(
                model=model,
                model_config=model_config,
                tokenizer=tokenizer,
                device=device,
                precision=args.precision,
                label=eval_set.label,
                hf_name=eval_set.hf_name,
                config_name=eval_set.config_name,
                split=eval_set.split,
                revision=eval_set.revision,
                max_examples=args.max_examples,
                max_context_tokens=args.max_context_tokens,
                score_seed=args.score_seed,
                progress_every=args.progress_every,
                holdout_mod=args.holdout_mod,
                holdout_bucket=args.holdout_bucket,
                nelbo_block_chunk_size=args.nelbo_block_chunk_size,
                nelbo_document_mode=args.nelbo_document_mode,
                nelbo_time_samples=args.nelbo_time_samples,
                nelbo_eval_batch_size=args.nelbo_eval_batch_size,
                nelbo_full_all_block=args.nelbo_full_all_block,
                bd3lm_validation_objective=args.bd3lm_validation_objective,
            )
            for eval_set in eval_sets
        ]
    else:
        results = [
            _score_dataset(
                model=model,
                model_config=model_config,
                tokenizer=tokenizer,
                device=device,
                precision=args.precision,
                label=eval_set.label,
                hf_name=eval_set.hf_name,
                config_name=eval_set.config_name,
                split=eval_set.split,
                revision=eval_set.revision,
                max_examples=args.max_examples,
                diffusion_score_mode=args.diffusion_score_mode,
                score_seed=args.score_seed,
                max_context_tokens=args.max_context_tokens,
                progress_every=args.progress_every,
                holdout_mod=args.holdout_mod,
                holdout_bucket=args.holdout_bucket,
            )
            for eval_set in eval_sets
        ]
    total_bytes = sum(int(result["num_bytes"]) for result in results)
    total_marin_bpb_weight = sum(
        int(result["num_tokens"])
        for result in results
        if int(result.get("num_tokens", 0)) > 0 and math.isfinite(float(result.get("marin_bits_per_byte", float("nan"))))
    )
    marin_weighted_bpb = (
        sum(
            float(result["marin_bits_per_byte"]) * int(result["num_tokens"])
            for result in results
            if int(result.get("num_tokens", 0)) > 0
            and math.isfinite(float(result.get("marin_bits_per_byte", float("nan"))))
        )
        / total_marin_bpb_weight
        if total_marin_bpb_weight > 0
        else float("nan")
    )
    byte_weighted_bpb = (
        sum(float(result["bits_per_byte"]) * int(result["num_bytes"]) for result in results if int(result["num_bytes"]) > 0)
        / total_bytes
        if total_bytes > 0
        else float("nan")
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "dataset": args.dataset,
        "max_examples": None if args.max_examples <= 0 else args.max_examples,
        "full_eval": args.max_examples <= 0,
        "revision": args.revision,
        "paloma_configs": _parse_config_list(args.paloma_configs),
        "diffusion_score_mode": args.diffusion_score_mode,
        "nelbo_document_mode": args.nelbo_document_mode if args.diffusion_score_mode == "diffusion_nelbo" else None,
        "nelbo_time_samples": (
            max(1, int(args.nelbo_time_samples))
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "nelbo_eval_batch_size": (
            max(1, int(args.nelbo_eval_batch_size))
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "bd3lm_validation_objective": (
            args.bd3lm_validation_objective
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "nelbo_full_all_block": (
            bool(args.nelbo_full_all_block)
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "loss_aggregation": "bd3lm_sequence_token_weighted" if args.diffusion_score_mode == "diffusion_nelbo" else None,
        "unified_metric_name": (
            "sequence_token_weighted_nelbo_ppl"
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "bd3lm_lightning_compatible_metric": (
            args.diffusion_score_mode == "diffusion_nelbo"
            and max(1, int(args.nelbo_time_samples)) == 1
        ),
        "bd3lm_lightning_metric_semantics": (
            "For diffusion_nelbo with nelbo_time_samples=1, per-dataset val/nll "
            "is the mean token NLL over valid tokens and val/ppl is exp(val/nll), "
            "matching BD3LM Lightning mode=ppl_eval metric semantics. The code path "
            "uses the hybrid evaluator instead of Lightning so it can load all hybrid "
            "checkpoint families."
            if args.diffusion_score_mode == "diffusion_nelbo"
            else None
        ),
        "score_seed": args.score_seed,
        "max_context_tokens": args.max_context_tokens if args.max_context_tokens > 0 else None,
        "weighted_bits_per_byte": byte_weighted_bpb,
        "token_weighted_bits_per_byte": marin_weighted_bpb,
        "marin_bits_per_byte": marin_weighted_bpb,
        "marin_bits_per_byte_fixed": byte_weighted_bpb,
        "marin_bpb_semantics": (
            "marin_bits_per_byte matches Marin/Levanter eval/.../bpb: per-eval-batch "
            "bits-per-byte averaged with token-count weights. marin_bits_per_byte_fixed "
            "and weighted_bits_per_byte match Marin/Levanter eval/.../bpb_fixed: total "
            "loss bits divided by total bytes."
        ),
        "results": results,
    }
    finite_ppls = [
        float(result["ppl_nelbo_upper_bound"])
        for result in results
        if "ppl_nelbo_upper_bound" in result and math.isfinite(float(result["ppl_nelbo_upper_bound"]))
    ]
    if finite_ppls:
        summary["arithmetic_mean_ppl_nelbo_upper_bound"] = sum(finite_ppls) / len(finite_ppls)
        total_tokens = sum(int(result["num_tokens"]) for result in results if int(result["num_tokens"]) > 0)
        if total_tokens > 0:
            weighted_nll = (
                sum(float(result["nll_per_token_nats"]) * int(result["num_tokens"]) for result in results if int(result["num_tokens"]) > 0)
                / total_tokens
            )
            weighted_ppl = math.exp(weighted_nll)
            summary["token_weighted_ppl_nelbo_upper_bound"] = weighted_ppl
            summary.update(bd3lm_lightning_style_val_fields(weighted_nll))
    if not distributed or dist.get_rank() == 0:
        print(json.dumps(summary))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
