# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

STARTUP_DEBUG = os.environ.get("BDLM_STARTUP_DEBUG") == "1"

def startup_debug(event: str, **payload):
    if not STARTUP_DEBUG:
        return
    record = {"event": event, **payload}
    try:
        print(json.dumps(record), flush=True)
    except Exception:
        print(record, flush=True)


import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .config import DataConfig, ModelConfig, TrainConfig
from .data import build_dataset
from .diffusion import BlockDiffusionObjective
from .model import BlockDiffusionDenoiser


def configure_cuda_backend() -> None:
    """Enable low-risk CUDA backend defaults unless explicitly disabled."""
    if not torch.cuda.is_available():
        return
    precision = os.environ.get("BLOCK_DIFFUSION_FLOAT32_MATMUL_PRECISION", "high")
    if precision:
        torch.set_float32_matmul_precision(precision)
    enable_tf32 = os.environ.get("BLOCK_DIFFUSION_ENABLE_TF32", "1").lower() not in {"0", "false", "no", "off"}
    torch.backends.cuda.matmul.allow_tf32 = enable_tf32
    torch.backends.cudnn.allow_tf32 = enable_tf32
    torch.backends.cudnn.benchmark = os.environ.get("BLOCK_DIFFUSION_CUDNN_BENCHMARK", "1").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def maybe_mark_cudagraph_step_begin() -> None:
    if os.environ.get("BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS", "0").lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return
    mark_step_begin = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    if mark_step_begin is not None:
        mark_step_begin()


def partial_training_cudagraphs_enabled() -> bool:
    return os.environ.get("BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS", "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def transformer_engine_autocast_context():
    if os.environ.get("BLOCK_DIFFUSION_USE_TRANSFORMER_ENGINE_FP8", "0").lower() not in {"1", "true", "yes", "on"}:
        return nullcontext()
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "BLOCK_DIFFUSION_USE_TRANSFORMER_ENGINE_FP8=1 requires a transformer-engine build "
            "compatible with the active CUDA/PyTorch runtime"
        ) from exc
    recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16, amax_compute_algo="max")
    autocast = getattr(te, "fp8_autocast", None) or getattr(te, "autocast")
    try:
        return autocast(enabled=True, fp8_recipe=recipe)
    except TypeError:
        return autocast(enabled=True, recipe=recipe)


def parse_args() -> tuple[ModelConfig, DataConfig, TrainConfig]:
    parser = argparse.ArgumentParser(description="Train attention and Mamba-hybrid block diffusion models in PyTorch.")
    parser.add_argument(
        "--variant",
        choices=(
            "ddit_attention",
            "diffumamba_h_partial_bwd",
            "diffumamba",
            "diffumamba_h",
        ),
        default="ddit_attention",
        help=(
            "Model architecture. Defaults to ddit_attention, the upstream-style "
            "full-attention DDiT recipe."
        ),
    )
    parser.add_argument("--dataset", choices=("toy", "text", "hf", "fineweb", "fineweb_edu", "dclm"), default="toy")
    parser.add_argument("--tokenizer", default="auto")
    parser.add_argument("--text-file")
    parser.add_argument("--hf-dataset")
    parser.add_argument("--hf-dataset-config")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-field", default="text")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--train-seq-len", type=int)
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    parser.add_argument("--toy-size", type=int, default=4096)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/block_diffusion_cuda"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument(
        "--resume-lr-rewarmup-steps",
        type=int,
        default=0,
        help="Linearly ramp LR for this many optimizer steps after loading a resume checkpoint.",
    )
    parser.add_argument(
        "--resume-lr-rewarmup-start-factor",
        type=float,
        default=1.0,
        help="Starting LR factor, relative to the resume-step scheduled LR, for resume re-warmup.",
    )
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--save-final-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--eval-max-examples", type=int, default=1024)
    parser.add_argument("--sample-every", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--check-finite", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-stage", type=int, default=0)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--init-checkpoint-step",
        type=int,
        default=0,
        help="Training step represented by --init-checkpoint for model-weight restarts.",
    )
    parser.add_argument("--vocab-size", type=int, default=50_257)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--window-blocks", type=int, default=8)
    parser.add_argument("--max-seq-len-override", "--model-max-seq-len", dest="max_seq_len_override", type=int)
    parser.add_argument("--diffusion-steps", type=int, default=8)
    parser.add_argument(
        "--training-objective",
        choices=("masked_ce", "bd3lm"),
        default="masked_ce",
        help=(
            "masked_ce preserves the legacy masked-token CE objective. bd3lm "
            "uses the DiffuMamba/BD3LM continuous-time masked diffusion "
            "objective: t ~ U(eps, 1), mask probability t, and CE/t averaged "
            "over sequence tokens."
        ),
    )
    parser.add_argument(
        "--bd3lm-sampling-eps",
        type=float,
        default=1e-3,
        help="Minimum continuous time for --training-objective bd3lm.",
    )
    parser.add_argument(
        "--use-timestep-conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Condition the denoiser on the sampled diffusion timestep. "
            "Disable only for matched no-timestep ablation controls; the "
            "diffusion schedule and sampled timesteps still define corruption."
        ),
    )
    parser.add_argument(
        "--adaln-shift-cap",
        type=float,
        default=0.0,
        help="If positive, bound AdaLN timestep-conditioned shifts to cap * tanh(raw_shift).",
    )
    parser.add_argument(
        "--adaln-scale-cap",
        type=float,
        default=0.0,
        help="If positive, bound AdaLN timestep-conditioned scales to cap * tanh(raw_scale).",
    )
    parser.add_argument(
        "--adaln-gate-cap",
        type=float,
        default=0.0,
        help="If positive, bound AdaLN residual gates to cap * tanh(raw_gate).",
    )
    parser.add_argument("--all-block-objective", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--baseline-all-block-timestep-conditioning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For DDiT attention all-block training, condition the noisy xt half on "
            "per-block sampled timesteps while keeping the clean x0 half "
            "timestep-invariant."
        ),
    )
    parser.add_argument(
        "--hybrid-all-block-prefix-cache-training-v0",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--hybrid-all-block-chunk-size", type=int, default=0)
    parser.add_argument("--hybrid-all-block-prefix-scan-chunk-blocks", type=int, default=0)
    parser.add_argument("--position-encoding", choices=("absolute", "rope"), default="absolute")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attention-period", type=int, default=4)
    parser.add_argument("--noise-aware-writes", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--activation-checkpoint-every", type=int, default=1)
    parser.add_argument("--mamba-d-state", type=int, default=64)
    parser.add_argument("--mamba-d-conv", type=int, default=4)
    parser.add_argument("--mamba-expand", type=int, default=2)
    parser.add_argument("--mamba-chunk-size", type=int, default=256)
    args = parser.parse_args()

    model = ModelConfig(
        vocab_size=args.vocab_size,
        mask_token_id=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        block_size=args.block_size,
        window_blocks=args.window_blocks,
        max_seq_len_override=args.max_seq_len_override,
        diffusion_steps=args.diffusion_steps,
        training_objective=args.training_objective,
        bd3lm_sampling_eps=args.bd3lm_sampling_eps,
        use_timestep_conditioning=args.use_timestep_conditioning,
        adaln_shift_cap=args.adaln_shift_cap,
        adaln_scale_cap=args.adaln_scale_cap,
        adaln_gate_cap=args.adaln_gate_cap,
        all_block_objective=args.all_block_objective,
        baseline_all_block_timestep_conditioning=args.baseline_all_block_timestep_conditioning,
        hybrid_all_block_prefix_cache_training_v0=args.hybrid_all_block_prefix_cache_training_v0,
        hybrid_all_block_chunk_size=args.hybrid_all_block_chunk_size,
        hybrid_all_block_prefix_scan_chunk_blocks=args.hybrid_all_block_prefix_scan_chunk_blocks,
        position_encoding=args.position_encoding,
        rope_theta=args.rope_theta,
        variant=args.variant,
        attention_period=args.attention_period,
        noise_aware_writes=args.noise_aware_writes,
        activation_checkpointing=args.activation_checkpointing,
        activation_checkpoint_every=args.activation_checkpoint_every,
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_expand=args.mamba_expand,
        mamba_chunk_size=args.mamba_chunk_size,
    )
    data = DataConfig(
        dataset=args.dataset,
        tokenizer=args.tokenizer,
        text_file=args.text_file,
        hf_dataset=args.hf_dataset,
        hf_dataset_config=args.hf_dataset_config,
        hf_split=args.hf_split,
        hf_text_field=args.hf_text_field,
        max_examples=args.max_examples,
        streaming=args.streaming,
        shuffle_buffer=args.shuffle_buffer,
        toy_size=args.toy_size,
        seed=args.seed,
        seq_len_override=args.train_seq_len,
    )
    train = TrainConfig(
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        resume_lr_rewarmup_steps=args.resume_lr_rewarmup_steps,
        resume_lr_rewarmup_start_factor=args.resume_lr_rewarmup_start_factor,
        steps=args.steps,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        eval_max_examples=args.eval_max_examples,
        save_every=args.save_every,
        save_final_checkpoint=args.save_final_checkpoint,
        sample_every=args.sample_every,
        num_workers=args.num_workers,
        grad_clip=args.grad_clip,
        check_finite=args.check_finite,
        seed=args.seed,
        device=args.device,
        compile=args.compile,
        fused_adamw=args.fused_adamw,
        bf16=args.bf16,
        precision=args.precision or ("bf16" if args.bf16 else "fp32"),
        ddp=args.ddp,
        zero_stage=args.zero_stage,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        init_checkpoint=args.init_checkpoint,
        resume_checkpoint=args.resume_checkpoint,
        init_checkpoint_step=args.init_checkpoint_step,
    )
    return model, data, train


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def ddp_state(enabled: bool) -> tuple[bool, int, int, int]:
    if not enabled or "RANK" not in os.environ:
        return False, 0, 1, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, local_rank


def cleanup_ddp(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, *, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def scheduled_lr(step: int, train_config: TrainConfig, *, resume_step: int) -> float:
    lr = cosine_lr(
        step,
        base_lr=train_config.lr,
        min_lr=train_config.min_lr,
        warmup_steps=train_config.warmup_steps,
        total_steps=train_config.steps,
    )
    rewarmup_steps = train_config.resume_lr_rewarmup_steps
    if resume_step <= 0 or rewarmup_steps <= 0:
        return lr
    rewarmup_offset = step - resume_step
    if rewarmup_offset < 0 or rewarmup_offset >= rewarmup_steps:
        return lr
    start_factor = max(0.0, train_config.resume_lr_rewarmup_start_factor)
    resume_lr = cosine_lr(
        resume_step,
        base_lr=train_config.lr,
        min_lr=train_config.min_lr,
        warmup_steps=train_config.warmup_steps,
        total_steps=train_config.steps,
    )
    start_lr = max(train_config.min_lr, resume_lr * start_factor)
    progress = float(rewarmup_offset + 1) / float(max(1, rewarmup_steps))
    return start_lr + (lr - start_lr) * progress


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in getattr(optimizer, "param_groups", []):
        group["lr"] = lr
    inner_optimizer = getattr(optimizer, "optimizer", None)
    if inner_optimizer is not None and inner_optimizer is not optimizer:
        for group in getattr(inner_optimizer, "param_groups", []):
            group["lr"] = lr


def _read_optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    groups = getattr(optimizer, "param_groups", None)
    if groups:
        return float(groups[0].get("lr", float("nan")))
    inner_optimizer = getattr(optimizer, "optimizer", None)
    inner_groups = getattr(inner_optimizer, "param_groups", None)
    if inner_groups:
        return float(inner_groups[0].get("lr", float("nan")))
    return float("nan")


def resolve_precision(train_config: TrainConfig, device: torch.device) -> tuple[bool, torch.dtype]:
    precision = train_config.precision
    if precision == "auto":
        if device.type != "cuda":
            return False, torch.float32
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    if precision == "bf16":
        return device.type == "cuda", torch.bfloat16
    if precision == "fp16":
        return device.type == "cuda", torch.float16
    return False, torch.float32


def maybe_init_wandb(train_config: TrainConfig, *, rank: int, config_payload: dict[str, object]):
    if rank != 0 or train_config.wandb_project is None:
        startup_debug("wandb_skipped", rank=rank, reason="disabled_or_nonzero_rank")
        return None
    try:
        import wandb
    except ImportError:
        startup_debug("wandb_skipped", rank=rank, reason="import_error")
        return None
    file_stream_interval = float(os.environ.get("BDLM_WANDB_FILE_STREAM_TRANSMIT_INTERVAL", "120"))
    startup_debug("wandb_init_enter", rank=rank, project=train_config.wandb_project)
    wandb_run_id = _resolve_wandb_run_id(train_config.wandb_run_name)
    wandb_resume = os.environ.get("WANDB_RESUME") or os.environ.get("BDLM_WANDB_RESUME") or "allow"
    init_kwargs = {
        "project": train_config.wandb_project,
        "entity": os.environ.get("WANDB_ENTITY") or os.environ.get("BDLM_WANDB_ENTITY"),
        "name": train_config.wandb_run_name,
        "config": config_payload,
        "tags": _wandb_tags(config_payload),
        "settings": wandb.Settings(x_file_stream_transmit_interval=file_stream_interval),
    }
    if not init_kwargs["entity"]:
        init_kwargs.pop("entity")
    if wandb_run_id:
        init_kwargs["id"] = wandb_run_id
        init_kwargs["resume"] = wandb_resume
    startup_debug("wandb_init_configured", rank=rank, run_id=wandb_run_id, resume=init_kwargs.get("resume"))
    try:
        run = wandb.init(**init_kwargs)
    except Exception as exc:
        if not wandb_run_id:
            raise
        startup_debug("wandb_init_failed", rank=rank, run_id=wandb_run_id, error=repr(exc))
        startup_debug("wandb_init_retry_without_run_id", rank=rank, run_id=wandb_run_id)
        retry_kwargs = dict(init_kwargs)
        retry_kwargs.pop("id", None)
        retry_kwargs.pop("resume", None)
        restored_env: dict[str, str | None] = {}
        for key in ("WANDB_RUN_ID", "BDLM_WANDB_RUN_ID"):
            restored_env[key] = os.environ.pop(key, None)
        try:
            run = wandb.init(**retry_kwargs)
        except Exception as exc:
            startup_debug(
                "wandb_init_disabled_after_retry_failure",
                rank=rank,
                run_id=wandb_run_id,
                error=repr(exc),
            )
            return None
        finally:
            for key, value in restored_env.items():
                if value is not None:
                    os.environ[key] = value
    startup_debug("wandb_init_exit", rank=rank)
    return run


def runtime_optimization_config() -> dict[str, object]:
    """Capture path-selection knobs that materially affect memory/throughput."""
    names = (
        "BLOCK_DIFFUSION_USE_TILED_LINEAR_CE",
        "BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK",
        "BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK",
        "BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS",
        "BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK",
        "BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK",
        "BLOCK_DIFFUSION_HYBRID_ATTENTION_QUERY_CHUNK_TOKENS",
        "BLOCK_DIFFUSION_ATTENTION_PACKED_BATCH_CHUNK",
        "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX",
        "BLOCK_DIFFUSION_DISABLE_PACKED_BOUNDARY_MAMBA_ALL_BLOCK",
        "BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK",
        "BLOCK_DIFFUSION_ENABLE_EXACT_PACKED_MAMBA_LITE_ALL_BLOCK",
        "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS",
        "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_TARGETS",
        "BLOCK_DIFFUSION_DISABLE_FLA_IMPORT",
        "BLOCK_DIFFUSION_DISABLE_FLA_COMPILE",
        "BLOCK_DIFFUSION_DISABLE_COMPILED_FLEX_ATTENTION",
        "BLOCK_DIFFUSION_MAMBA_BACKEND",
        "BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA",
        "BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY",
        "BLOCK_DIFFUSION_FLOAT32_MATMUL_PRECISION",
        "BLOCK_DIFFUSION_ENABLE_TF32",
    )
    return {name: os.environ.get(name) for name in names if os.environ.get(name) is not None}


def _wandb_tags(config_payload: dict[str, object]) -> list[str]:
    tags: list[str] = []
    env_tags = os.environ.get("BDLM_WANDB_TAGS") or os.environ.get("WANDB_TAGS")
    if env_tags:
        tags.extend(tag.strip() for tag in env_tags.replace(",", " ").split() if tag.strip())
    model_config = config_payload.get("model")
    train_config = config_payload.get("train")
    if isinstance(model_config, dict):
        variant = model_config.get("variant")
        if variant is not None:
            variant_tag = _format_wandb_tag_value(variant)
            tags.extend([f"arch:{variant_tag}", f"model_architecture:{variant_tag}"])
    if isinstance(train_config, dict):
        lr = train_config.get("lr")
        if lr is not None:
            lr_tag = _format_wandb_tag_value(lr)
            tags.extend([f"lr:{lr_tag}", f"learning_rate:{lr_tag}"])
    deduped: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        if tag in seen:
            continue
        deduped.append(tag)
        seen.add(tag)
    return deduped


def _format_wandb_tag_value(value: object) -> str:
    text = str(value).strip()
    if not text:
        return "unset"
    return re.sub(r"\s+", "_", text)


def _resolve_wandb_run_id(wandb_run_name: str | None) -> str | None:
    explicit = os.environ.get("WANDB_RUN_ID") or os.environ.get("BDLM_WANDB_RUN_ID")
    if explicit:
        return explicit
    deterministic = os.environ.get("BDLM_WANDB_DETERMINISTIC_RUN_ID", "1").lower()
    if deterministic in {"0", "false", "no", "off"} or not wandb_run_name:
        return None
    run_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", wandb_run_name).strip(".-")
    if not run_id:
        run_id = "run"
    if len(run_id) > 120:
        digest = hashlib.sha1(wandb_run_name.encode("utf-8")).hexdigest()[:12]
        run_id = f"{run_id[:107].rstrip('.-')}-{digest}"
    return run_id


def save_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    train_config: TrainConfig,
    model_config: ModelConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if hasattr(model, "save_checkpoint"):
        tag = path.stem
        client_state = {
            "step": step,
            "train_config": train_config,
            "model_config": model_config,
            "rank0_model_checkpoint": str(path),
        }
        model.save_checkpoint(str(path.parent), tag=tag, client_state=client_state)
        if rank == 0:
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "step": step,
                    "train_config": train_config,
                    "model_config": model_config,
                    "deepspeed_checkpoint_dir": str(path.with_suffix("")),
                    "deepspeed_checkpoint_tag": tag,
                },
                path,
            )
        return
    if rank != 0:
        return
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "train_config": train_config,
            "model_config": model_config,
        },
        path,
    )


def load_init_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
) -> tuple[list[str], list[str], list[str], int]:
    """Load model weights from a checkpoint file with key-and-shape filtering."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    target_state = model.state_dict()
    compatible_state = {}
    skipped_mismatched: list[str] = []
    unexpected: list[str] = []
    for key, value in state_dict.items():
        if key not in target_state:
            unexpected.append(key)
            continue
        if target_state[key].shape != value.shape:
            skipped_mismatched.append(key)
            continue
        compatible_state[key] = value
    missing, _ = model.load_state_dict(compatible_state, strict=False)
    return list(missing), unexpected, skipped_mismatched, len(compatible_state)


def load_resume_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    if hasattr(model, "load_checkpoint"):
        tag = path.stem if path.suffix else path.name
        checkpoint_dir = path.parent if path.suffix else path.parent
        load_path, client_state = model.load_checkpoint(
            str(checkpoint_dir),
            tag=tag,
            load_module_strict=True,
            load_optimizer_states=True,
            load_lr_scheduler_states=False,
        )
        if load_path is None:
            raise RuntimeError(
                f"DeepSpeed checkpoint tag {tag!r} was not found under {checkpoint_dir}; "
                "cannot safely resume ZeRO optimizer state."
            )
        step_value = 0
        if isinstance(client_state, dict):
            step_value = int(client_state.get("step", 0))
        if step_value == 0:
            try:
                step_value = int(tag.removeprefix("step-"))
            except ValueError:
                step_value = 0
        return step_value

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "optimizer" not in checkpoint:
        raise ValueError(f"resume checkpoint {path} must contain model and optimizer state")
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(checkpoint["model"])
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
    except Exception as exc:
        allow_model_only = env_flag(
            "BLOCK_DIFFUSION_ALLOW_MODEL_ONLY_RESUME_ON_OPTIMIZER_FAILURE",
            False,
        )
        if not allow_model_only:
            raise RuntimeError(
                "optimizer state failed to load from resume checkpoint; refusing model-only resume. "
                "Set BLOCK_DIFFUSION_ALLOW_MODEL_ONLY_RESUME_ON_OPTIMIZER_FAILURE=1 only for "
                "explicit recovery/evaluation runs."
            ) from exc
        print(
            json.dumps(
                {
                    "event": "optimizer_resume_failed_model_only_fallback",
                    "path": str(path),
                    "step": int(checkpoint.get("step", 0)),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            ),
            flush=True,
        )
    return int(checkpoint.get("step", 0))


def decode_sample(tokens: torch.Tensor, tokenizer: object | None) -> str:
    if tokenizer is None:
        return " ".join(map(str, tokens.tolist()))
    return tokenizer.decode(tokens.tolist())


def estimate_peak_device_flops(device: torch.device, *, dtype: torch.dtype) -> float | None:
    """Return an approximate peak device FLOP/s for MFU estimation."""
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device).upper()
    if "A100" in name:
        return 312e12 if dtype in {torch.bfloat16, torch.float16} else 19.5e12
    if "B200" in name:
        return 4.5e15 if dtype in {torch.bfloat16, torch.float16} else 90e12
    if "H100" in name or "H200" in name:
        return 989e12 if dtype in {torch.bfloat16, torch.float16} else 67e12
    return None


def _estimate_attention_layer_flops_per_token(model_config: ModelConfig, *, seq_len: int) -> float:
    d_model = model_config.d_model
    mlp_ratio = model_config.effective_mlp_ratio()
    proj_flops = 8.0 * d_model * d_model
    attn_flops = 4.0 * seq_len * d_model
    mlp_flops = 4.0 * mlp_ratio * d_model * d_model
    return proj_flops + attn_flops + mlp_flops


def _estimate_mamba_direction_flops_per_token(model_config: ModelConfig) -> float:
    d_model = model_config.d_model
    expand = model_config.mamba_expand
    d_state = model_config.mamba_d_state
    d_conv = model_config.mamba_d_conv
    expanded = d_model * expand
    proj_flops = 6.0 * d_model * expanded
    ssm_flops = 4.0 * expanded * d_state
    conv_flops = 2.0 * expanded * d_conv
    return proj_flops + ssm_flops + conv_flops


def _estimate_gdn_direction_flops_per_token(model_config: ModelConfig) -> float:
    d_model = model_config.d_model
    n_heads = model_config.gdn_heads
    head_dim = d_model // n_heads
    value_dim = max(1, round(head_dim * model_config.gdn_value_multiplier))
    value_width = n_heads * value_dim
    in_width = 2 * d_model + 2 * value_width + 2 * n_heads
    proj_flops = 2.0 * d_model * in_width + 2.0 * value_width * d_model
    recurrent_flops = 7.0 * n_heads * head_dim * value_dim
    return proj_flops + recurrent_flops


def estimate_model_flops_per_token(model_config: ModelConfig, *, seq_len: int) -> float:
    """Estimate training FLOPs per token for MFU-style comparisons.

    The estimate is intentionally simple and architecture-aware. It uses the
    configured sequence length and hybrid schedule, counts major mixer/MLP
    terms in the forward pass, and applies a standard `x3` multiplier to
    approximate forward + backward + update training cost.
    """
    block_fraction = model_config.block_size / max(1, seq_len)
    attention_layer = _estimate_attention_layer_flops_per_token(model_config, seq_len=seq_len)
    mamba_direction = _estimate_mamba_direction_flops_per_token(model_config)
    total_forward = 0.0
    for layer_idx in range(model_config.n_layers):
        use_attention = False
        if model_config.variant in {"diffumamba_h", "diffumamba_h_partial_bwd"}:
            use_attention = model_config.uses_paper_hybrid_schedule(layer_idx)
        elif model_config.variant in {"ddit_attention", "ddit_attention_prefix_cache_v0"}:
            use_attention = True

        if use_attention:
            total_forward += attention_layer
            continue

        if model_config.variant in {"diffumamba", "diffumamba_h"}:
            total_forward += 2.0 * mamba_direction + 4.0 * model_config.effective_mlp_ratio() * (
                model_config.d_model * model_config.d_model
            )
            continue

        if model_config.variant in {
            "diffumamba_h_partial_bwd",
        }:
            total_forward += (1.0 + block_fraction) * mamba_direction + 4.0 * model_config.effective_mlp_ratio() * (
                model_config.d_model * model_config.d_model
            )
            continue
            continue

        total_forward += attention_layer
    return 3.0 * total_forward


def main() -> None:
    model_config, data_config, train_config = parse_args()
    configure_cuda_backend()
    distributed, rank, world_size, local_rank = ddp_state(train_config.ddp)
    seed_everything(train_config.seed + rank)

    device = resolve_device(train_config.device)
    if distributed:
        device = torch.device(f"cuda:{local_rank}")

    out_dir = train_config.out_dir / model_config.variant
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "model": model_config.__dict__,
                    "data": data_config.__dict__,
                    "train": {k: str(v) if isinstance(v, Path) else v for k, v in train_config.__dict__.items()},
                },
                fp,
                indent=2,
            )
    startup_debug("before_build_dataset", rank=rank, dataset=data_config.dataset, streaming=data_config.streaming, batch_size=train_config.batch_size, grad_accum=train_config.grad_accum_steps, variant=model_config.variant)
    loaded = build_dataset(data_config, model_config, rank=rank, world_size=world_size)
    startup_debug("after_build_dataset", rank=rank, loaded_streaming=loaded.is_streaming, dataset_type=type(loaded.dataset).__name__)
    eval_dataloader = None
    if train_config.eval_every and data_config.dataset in {"hf", "fineweb", "fineweb_edu", "dclm"}:
        # Keep training on the streaming loader, but materialize the small eval
        # slice eagerly to avoid HF streaming iterator teardown aborts on cluster.
        eval_data_config = replace(
            data_config,
            max_examples=train_config.eval_max_examples,
            shuffle_buffer=0,
            streaming=False,
        )
        startup_debug("before_build_eval_dataset", rank=rank)
        eval_loaded = build_dataset(eval_data_config, model_config, rank=0, world_size=1)
        startup_debug("after_build_eval_dataset", rank=rank)
        startup_debug("before_eval_dataloader", rank=rank)
        eval_dataloader = DataLoader(
            eval_loaded.dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    sampler = None
    if distributed and not loaded.is_streaming:
        sampler = DistributedSampler(loaded.dataset, num_replicas=world_size, rank=rank, shuffle=True)
    startup_debug("before_train_dataloader", rank=rank, num_workers=train_config.num_workers)
    dataloader = DataLoader(
        loaded.dataset,
        batch_size=train_config.batch_size,
        sampler=sampler,
        shuffle=sampler is None and not loaded.is_streaming,
        num_workers=train_config.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    startup_debug("before_model_init", rank=rank, device=str(device))
    model = BlockDiffusionDenoiser(model_config).to(device)
    startup_debug("after_model_init", rank=rank)
    init_missing: list[str] = []
    init_unexpected: list[str] = []
    init_skipped_mismatched: list[str] = []
    init_loaded_count = 0
    resume_step = 0
    if train_config.init_checkpoint is not None and train_config.resume_checkpoint is not None:
        raise ValueError("--init-checkpoint and --resume-checkpoint are mutually exclusive")
    if train_config.init_checkpoint is not None:
        init_missing, init_unexpected, init_skipped_mismatched, init_loaded_count = load_init_checkpoint(
            path=train_config.init_checkpoint,
            model=model,
        )
        resume_step = max(0, train_config.init_checkpoint_step)
    if train_config.compile and device.type == "cuda" and train_config.zero_stage == 0:
        model = torch.compile(model)
    startup_debug("before_objective_init", rank=rank)
    objective = BlockDiffusionObjective(model_config)
    startup_debug("after_objective_init", rank=rank)
    startup_debug("before_optimizer_init", rank=rank)
    optimizer_kwargs = {
        "lr": train_config.lr,
        "betas": train_config.betas,
        "weight_decay": train_config.weight_decay,
    }
    if train_config.fused_adamw and device.type == "cuda" and train_config.zero_stage == 0:
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        **optimizer_kwargs,
    )
    if train_config.zero_stage:
        import deepspeed
        overlap_comm = train_config.zero_stage >= 2 and os.environ.get(
            "BLOCK_DIFFUSION_DEEPSPEED_OVERLAP_COMM",
            "1",
        ).lower() not in {"0", "false", "no", "off"}
        contiguous_gradients = env_flag(
            "BLOCK_DIFFUSION_DEEPSPEED_CONTIGUOUS_GRADIENTS",
            default=train_config.zero_stage < 2,
        )
        ds_grad_accum_steps = train_config.grad_accum_steps
        packed_block_chunk = int(os.environ.get("BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK", "0") or "0")
        if model_config.all_block_objective and 0 < packed_block_chunk < model_config.window_blocks:
            ds_grad_accum_steps *= math.ceil(model_config.window_blocks / packed_block_chunk)
        ds_config = {
            "train_micro_batch_size_per_gpu": train_config.batch_size,
            "gradient_accumulation_steps": ds_grad_accum_steps,
            "gradient_clipping": train_config.grad_clip,
            "bf16": {"enabled": train_config.precision in {"auto", "bf16"}},
            "fp16": {"enabled": train_config.precision == "fp16"},
            "zero_optimization": {
                "stage": train_config.zero_stage,
                "contiguous_gradients": contiguous_gradients,
                "overlap_comm": overlap_comm,
                "reduce_scatter": train_config.zero_stage >= 2,
            },
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": train_config.lr,
                    "betas": list(train_config.betas),
                    "weight_decay": train_config.weight_decay,
                },
            },
        }
        if rank == 0:
            print(
                json.dumps(
                    {
                        "event": "deepspeed_config",
                        "zero_stage": train_config.zero_stage,
                        "gradient_accumulation_steps": ds_grad_accum_steps,
                        "contiguous_gradients": contiguous_gradients,
                        "overlap_comm": overlap_comm,
                        "reduce_scatter": train_config.zero_stage >= 2,
                    }
                ),
                flush=True,
            )
        model, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
    elif distributed:
        model = DDP(model, device_ids=[local_rank])
    if train_config.resume_checkpoint is not None:
        resume_step = load_resume_checkpoint(
            path=train_config.resume_checkpoint,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        if resume_step > train_config.steps:
            raise ValueError(
                f"resume checkpoint step {resume_step} is beyond requested total steps {train_config.steps}"
            )
    startup_debug("after_optimizer_init", rank=rank)
    startup_debug("before_wandb_init", rank=rank)
    run = maybe_init_wandb(
        train_config,
        rank=rank,
        config_payload={
            "model": model_config.__dict__,
            "data": data_config.__dict__,
            "train": {k: str(v) if isinstance(v, Path) else v for k, v in train_config.__dict__.items()},
            "runtime_optimization": runtime_optimization_config(),
        },
    )
    startup_debug("after_wandb_init", rank=rank, wandb_enabled=run is not None)

    if rank == 0:
        if train_config.init_checkpoint is not None:
            print(
                json.dumps(
                    {
                        "event": "init_checkpoint_loaded",
                        "path": str(train_config.init_checkpoint),
                        "init_checkpoint_step": train_config.init_checkpoint_step,
                        "resume_step": resume_step,
                        "loaded_key_count": init_loaded_count,
                        "missing_keys": init_missing,
                        "unexpected_keys": init_unexpected,
                        "skipped_shape_mismatch_keys": init_skipped_mismatched,
                    }
                ),
                flush=True,
            )
        if train_config.resume_checkpoint is not None:
            print(
                json.dumps(
                    {
                        "event": "resume_checkpoint_loaded",
                        "path": str(train_config.resume_checkpoint),
                        "resume_step": resume_step,
                        "target_steps": train_config.steps,
                    }
                ),
                flush=True,
            )
    autocast_enabled, autocast_dtype = resolve_precision(train_config, device)
    train_seq_len = data_config.seq_len_override or model_config.max_seq_len
    estimated_flops_per_token = estimate_model_flops_per_token(model_config, seq_len=train_seq_len)
    peak_flops = estimate_peak_device_flops(device, dtype=autocast_dtype)
    startup_debug(
        "after_precision_setup",
        rank=rank,
        autocast_enabled=autocast_enabled,
        autocast_dtype=str(autocast_dtype),
        train_seq_len=train_seq_len,
    )
    startup_debug("before_data_iter", rank=rank)
    data_iter = iter(dataloader)
    startup_debug("after_data_iter", rank=rank)
    started = time.time()
    last_log_time = started
    last_log_step = resume_step - 1
    last_saved_step = 0

    try:
        for step in range(resume_step, train_config.steps):
            maybe_mark_cudagraph_step_begin()
            model.train()
            lr = scheduled_lr(step, train_config, resume_step=resume_step)
            _set_optimizer_lr(optimizer, lr)
            optimizer_lr_before_step = _read_optimizer_lr(optimizer)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if sampler is not None and step % max(1, len(dataloader)) == 0:
                sampler.set_epoch(step)
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            accuracy_accum = 0.0
            accuracy_weighted_accum = 0.0
            accuracy_weight_accum = 0.0
            masked_accum = 0.0
            corrupted_accum = 0.0
            stability_loss_accum = 0.0
            stability_acc_accum = 0.0
            stability_count = 0
            prefix_invariance_loss_accum = 0.0
            prefix_invariance_count = 0
            for _ in range(train_config.grad_accum_steps):
                startup_debug("before_next_batch", rank=rank, step=step)
                try:
                    batch_tokens = next(data_iter)
                except StopIteration:
                    startup_debug("before_data_iter", rank=rank)
                    data_iter = iter(dataloader)
                    startup_debug("after_data_iter", rank=rank)
                    batch_tokens = next(data_iter)
                startup_debug("after_next_batch", rank=rank, step=step, shape=list(batch_tokens.shape), dtype=str(batch_tokens.dtype))
                batch_tokens = batch_tokens.to(device, non_blocking=True)
                startup_debug("after_batch_to_device", rank=rank, step=step, device=str(batch_tokens.device))
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                    cache_enabled=not partial_training_cudagraphs_enabled(),
                ):
                    with transformer_engine_autocast_context():
                        startup_debug("before_objective_loss", rank=rank, step=step)
                        if model_config.all_block_objective:
                            def _set_deepspeed_internal_backward_boundary(is_boundary: bool) -> None:
                                if not train_config.zero_stage:
                                    return
                                setter = getattr(model, "set_gradient_accumulation_boundary", None)
                                if setter is not None:
                                    setter(is_boundary)

                            stats = objective.backward_all_blocks_streaming(
                                model,
                                batch_tokens,
                                grad_scale=1.0 / train_config.grad_accum_steps,
                                backward_fn=model.backward if train_config.zero_stage else None,
                                backward_boundary_fn=_set_deepspeed_internal_backward_boundary
                                if train_config.zero_stage
                                else None,
                            )
                            loss = stats["loss"]
                        else:
                            stats = objective.loss(model, batch_tokens)
                            loss = stats["loss"] / train_config.grad_accum_steps
                        startup_debug("after_objective_loss", rank=rank, step=step)
                if train_config.check_finite and not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}: {stats['loss'].detach().item()}")
                startup_debug("before_backward", rank=rank, step=step)
                if not model_config.all_block_objective:
                    if train_config.zero_stage:
                        model.backward(loss)
                    else:
                        loss.backward()
                startup_debug("after_backward", rank=rank, step=step)
                if train_config.zero_stage:
                    model.step()
                loss_accum += float(stats["loss"].detach())
                masked_accuracy = float(stats["masked_accuracy"].detach())
                masked_count = float(stats["num_masked"].detach())
                corrupted_count = float(stats.get("num_corrupted", stats["num_masked"]).detach())
                accuracy_weight = corrupted_count if corrupted_count > 0.0 else masked_count
                accuracy_accum += masked_accuracy
                accuracy_weighted_accum += masked_accuracy * accuracy_weight
                accuracy_weight_accum += accuracy_weight
                masked_accum += masked_count
                corrupted_accum += corrupted_count
                if "stability_loss" in stats and "stability_accuracy" in stats:
                    stability_loss_accum += float(stats["stability_loss"].detach())
                    stability_acc_accum += float(stats["stability_accuracy"].detach())
                    stability_count += 1
                if "prefix_invariance_loss" in stats:
                    prefix_invariance_loss_accum += float(stats["prefix_invariance_loss"].detach())
                    prefix_invariance_count += 1

            if train_config.zero_stage:
                grad_norm = torch.tensor(float("nan"), device=device)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                if train_config.check_finite and not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite grad norm at step {step}: {float(grad_norm)}")
            if not train_config.zero_stage:
                startup_debug("before_optimizer_step", rank=rank, step=step)
                optimizer.step()
                startup_debug("after_optimizer_step", rank=rank, step=step)
            optimizer_lr_after_step = _read_optimizer_lr(optimizer)

            if rank == 0 and (step % train_config.log_every == 0 or step == train_config.steps - 1):
                now = time.time()
                elapsed = now - started
                interval_elapsed = now - last_log_time
                interval_steps = step - last_log_step
                microbatch_tokens_per_step = train_config.batch_size * world_size * train_seq_len
                effective_tokens_per_step = microbatch_tokens_per_step * train_config.grad_accum_steps
                segment_steps = step - resume_step + 1
                microbatch_tokens_per_second = microbatch_tokens_per_step * segment_steps / max(elapsed, 1e-6)
                effective_tokens_per_second = effective_tokens_per_step * segment_steps / max(elapsed, 1e-6)
                interval_microbatch_tokens_per_second = (
                    microbatch_tokens_per_step * interval_steps / max(interval_elapsed, 1e-6)
                )
                interval_effective_tokens_per_second = (
                    effective_tokens_per_step * interval_steps / max(interval_elapsed, 1e-6)
                )
                effective_tokens_processed = effective_tokens_per_step * (step + 1)
                configured_total_train_tokens = effective_tokens_per_step * train_config.steps
                microbatch_estimated_mfu = (
                    None if peak_flops is None else (microbatch_tokens_per_second * estimated_flops_per_token) / peak_flops
                )
                effective_estimated_mfu = (
                    None if peak_flops is None else (effective_tokens_per_second * estimated_flops_per_token) / peak_flops
                )
                interval_microbatch_estimated_mfu = (
                    None
                    if peak_flops is None
                    else (interval_microbatch_tokens_per_second * estimated_flops_per_token) / peak_flops
                )
                interval_effective_estimated_mfu = (
                    None
                    if peak_flops is None
                    else (interval_effective_tokens_per_second * estimated_flops_per_token) / peak_flops
                )
                peak_allocated_gb = None
                peak_reserved_gb = None
                if device.type == "cuda":
                    peak_allocated_gb = torch.cuda.max_memory_allocated(device) / 1e9
                    peak_reserved_gb = torch.cuda.max_memory_reserved(device) / 1e9
                log = {
                    "step": step,
                    "loss": loss_accum / train_config.grad_accum_steps,
                    "loss_sum": loss_accum,
                    "masked_accuracy": (
                        accuracy_weighted_accum / accuracy_weight_accum
                        if accuracy_weight_accum > 0.0
                        else accuracy_accum / train_config.grad_accum_steps
                    ),
                    "masked_accuracy_microbatch_mean": accuracy_accum / train_config.grad_accum_steps,
                    "masked_acc": (
                        accuracy_weighted_accum / accuracy_weight_accum
                        if accuracy_weight_accum > 0.0
                        else accuracy_accum / train_config.grad_accum_steps
                    ),
                    "train/masked_accuracy": (
                        accuracy_weighted_accum / accuracy_weight_accum
                        if accuracy_weight_accum > 0.0
                        else accuracy_accum / train_config.grad_accum_steps
                    ),
                    "masked_tokens": masked_accum / train_config.grad_accum_steps,
                    "corrupted_tokens": corrupted_accum / train_config.grad_accum_steps,
                    "corrupted_fraction": corrupted_accum / max(masked_accum, 1.0),
                    "lr": lr,
                    "learning_rate": lr,
                    "scheduler_lr": lr,
                    "optimizer_lr_before_step": optimizer_lr_before_step,
                    "optimizer_lr_after_step": optimizer_lr_after_step,
                    "grad_norm": float(grad_norm),
                    "tokens_per_second": microbatch_tokens_per_second,
                    "microbatch_tokens_per_second": microbatch_tokens_per_second,
                    "effective_tokens_per_second": effective_tokens_per_second,
                    "interval_tokens_per_second": interval_microbatch_tokens_per_second,
                    "interval_microbatch_tokens_per_second": interval_microbatch_tokens_per_second,
                    "interval_effective_tokens_per_second": interval_effective_tokens_per_second,
                    "microbatch_tokens_per_step": microbatch_tokens_per_step,
                    "effective_tokens_per_step": effective_tokens_per_step,
                    "effective_tokens_processed": effective_tokens_processed,
                    "configured_total_train_tokens": configured_total_train_tokens,
                    "elapsed_seconds": elapsed,
                    "interval_elapsed_seconds": interval_elapsed,
                    "interval_steps": interval_steps,
                    "estimated_flops_per_token": estimated_flops_per_token,
                    "estimated_mfu": microbatch_estimated_mfu,
                    "microbatch_estimated_mfu": microbatch_estimated_mfu,
                    "effective_estimated_mfu": effective_estimated_mfu,
                    "interval_estimated_mfu": interval_microbatch_estimated_mfu,
                    "interval_microbatch_estimated_mfu": interval_microbatch_estimated_mfu,
                    "interval_effective_estimated_mfu": interval_effective_estimated_mfu,
                    "peak_cuda_allocated_gb": peak_allocated_gb,
                    "peak_cuda_reserved_gb": peak_reserved_gb,
                }
                if stability_count:
                    log["stability_loss"] = stability_loss_accum / stability_count
                    log["stability_accuracy"] = stability_acc_accum / stability_count
                if prefix_invariance_count:
                    log["prefix_invariance_loss"] = prefix_invariance_loss_accum / prefix_invariance_count
                print(json.dumps(log), flush=True)
                if run is not None:
                    run.log(log, step=step)
                last_log_time = time.time()
                last_log_step = step

            if rank == 0 and train_config.eval_every and eval_dataloader is not None and (step + 1) % train_config.eval_every == 0:
                raw_model = model.module if hasattr(model, "module") else model
                raw_model.eval()
                eval_loss = 0.0
                eval_acc = 0.0
                eval_acc_weighted = 0.0
                eval_acc_weight = 0.0
                eval_masked = 0.0
                eval_corrupted = 0.0
                eval_stability_loss = 0.0
                eval_stability_acc = 0.0
                eval_stability_steps = 0
                eval_prefix_invariance_loss = 0.0
                eval_prefix_invariance_steps = 0
                eval_steps = 0
                with torch.inference_mode():
                    for eval_idx, eval_batch in enumerate(eval_dataloader):
                        if eval_idx >= train_config.eval_batches:
                            break
                        eval_batch = eval_batch.to(device, non_blocking=True)
                        with torch.autocast(
                            device_type=device.type,
                            dtype=autocast_dtype,
                            enabled=autocast_enabled,
                            cache_enabled=not partial_training_cudagraphs_enabled(),
                        ):
                            eval_stats = objective.loss(raw_model, eval_batch)
                        eval_loss += float(eval_stats["loss"].detach())
                        eval_masked_accuracy = float(eval_stats["masked_accuracy"].detach())
                        eval_masked_count = float(eval_stats["num_masked"].detach())
                        eval_corrupted_count = float(eval_stats.get("num_corrupted", eval_stats["num_masked"]).detach())
                        eval_accuracy_weight = eval_corrupted_count if eval_corrupted_count > 0.0 else eval_masked_count
                        eval_acc += eval_masked_accuracy
                        eval_acc_weighted += eval_masked_accuracy * eval_accuracy_weight
                        eval_acc_weight += eval_accuracy_weight
                        eval_masked += eval_masked_count
                        eval_corrupted += eval_corrupted_count
                        if "stability_loss" in eval_stats and "stability_accuracy" in eval_stats:
                            eval_stability_loss += float(eval_stats["stability_loss"].detach())
                            eval_stability_acc += float(eval_stats["stability_accuracy"].detach())
                            eval_stability_steps += 1
                        if "prefix_invariance_loss" in eval_stats:
                            eval_prefix_invariance_loss += float(eval_stats["prefix_invariance_loss"].detach())
                            eval_prefix_invariance_steps += 1
                        eval_steps += 1
                denom = max(1, eval_steps)
                eval_log = {
                    "step": step,
                    "val_loss": eval_loss / denom,
                    "val_masked_accuracy": (
                        eval_acc_weighted / eval_acc_weight if eval_acc_weight > 0.0 else eval_acc / denom
                    ),
                    "val_masked_accuracy_microbatch_mean": eval_acc / denom,
                    "val/masked_accuracy": (
                        eval_acc_weighted / eval_acc_weight if eval_acc_weight > 0.0 else eval_acc / denom
                    ),
                    "val_masked_tokens": eval_masked / denom,
                    "val_corrupted_tokens": eval_corrupted / denom,
                    "val_corrupted_fraction": eval_corrupted / max(eval_masked, 1.0),
                }
                if eval_stability_steps:
                    eval_log["val_stability_loss"] = eval_stability_loss / eval_stability_steps
                    eval_log["val_stability_accuracy"] = eval_stability_acc / eval_stability_steps
                if eval_prefix_invariance_steps:
                    eval_log["val_prefix_invariance_loss"] = (
                        eval_prefix_invariance_loss / eval_prefix_invariance_steps
                    )
                print(json.dumps(eval_log), flush=True)
                if run is not None:
                    run.log(eval_log, step=step)

            if train_config.save_every and (step + 1) % train_config.save_every == 0:
                ckpt_path = out_dir / f"step-{step + 1}.pt"
                if train_config.zero_stage or rank == 0:
                    save_checkpoint(
                        path=ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        step=step + 1,
                        train_config=train_config,
                        model_config=model_config,
                    )
                if rank == 0:
                    print(json.dumps({"event": "checkpoint_saved", "step": step + 1, "path": str(ckpt_path)}), flush=True)
                    if run is not None:
                        run.log({"checkpoint_step": step + 1}, step=step)
                if train_config.zero_stage or rank == 0:
                    last_saved_step = step + 1

            if rank == 0 and train_config.sample_every and (step + 1) % train_config.sample_every == 0:
                raw_model = model.module if hasattr(model, "module") else model
                raw_model.eval()
                sampled = objective.sample_sequence(raw_model, num_blocks=2)
                sample_text = decode_sample(sampled[0], loaded.tokenizer)
                print(f"sample step {step + 1}: {sample_text[:400]}", flush=True)
                if run is not None:
                    run.log({"sample_text": sample_text}, step=step)

        if train_config.save_final_checkpoint and last_saved_step != train_config.steps:
            ckpt_path = out_dir / f"step-{train_config.steps}.pt"
            if train_config.zero_stage or rank == 0:
                save_checkpoint(
                    path=ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    step=train_config.steps,
                    train_config=train_config,
                    model_config=model_config,
                )
            if rank == 0:
                print(json.dumps({"event": "checkpoint_saved", "step": train_config.steps, "path": str(ckpt_path)}), flush=True)
    finally:
        if rank == 0 and run is not None:
            run.finish()
        cleanup_ddp(distributed)


if __name__ == "__main__":
    main()
