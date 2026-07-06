# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import time
from pathlib import Path

import torch

from . import layers as layer_mod
from .config import ModelConfig
from .diffusion import BlockDiffusionObjective
from .eval_mcqa import load_checkpoint
from .model import BlockDiffusionDenoiser
from .train import configure_cuda_backend, resolve_device, resolve_precision


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


PREFIX_CACHE_VARIANTS = {
    "ddit_attention_prefix_cache_v0",
    "diffumamba_h_partial_bwd",
}

SAFE_CHECKPOINT_VARIANT_OVERRIDES = {
    ("ddit_attention", "ddit_attention_prefix_cache_v0"),
    ("ddit_attention_prefix_cache_v0", "ddit_attention"),
}


def apply_optimized_inference_defaults(args: argparse.Namespace, variant: str) -> None:
    if not args.optimized_inference:
        return
    if variant in PREFIX_CACHE_VARIANTS:
        args.use_prefix_cache = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark block-diffusion inference throughput.")
    parser.add_argument(
        "--variant",
        choices=(
            "ddit_attention",
            "ddit_attention_prefix_cache_v0",
            "diffumamba_h_partial_bwd",
            "diffumamba",
            "diffumamba_h",
        ),
        default="ddit_attention",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Legacy generated length for sample_sequence, or total input window for denoise_block/prefill.",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="Clean prompt length for sample_sequence continuation benchmarks.",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=None,
        help="Generated continuation length for sample_sequence. Defaults to --seq-len.",
    )
    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=None,
        help="Override model max_seq_len for random-init benchmarking.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--diffusion-steps", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--position-encoding", choices=("absolute", "rope"), default="absolute")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--attention-period", type=int, default=4)
    parser.add_argument("--mamba-d-state", type=int, default=64)
    parser.add_argument("--mamba-d-conv", type=int, default=4)
    parser.add_argument("--mamba-expand", type=int, default=2)
    parser.add_argument("--mamba-chunk-size", type=int, default=None)
    parser.add_argument(
        "--mamba-backend",
        choices=("auto", "mamba2", "mamba3"),
        default="auto",
        help="Select the native Mamba backend for DiffuMamba-style mixers.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--model-parallel-devices",
        default="",
        help=(
            "Comma-separated CUDA devices for inference-only layerwise model parallelism "
            "(for example 'cuda:0,cuda:1' or 'auto' for all visible CUDA devices)."
        ),
    )
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--mode", choices=("sample_sequence", "denoise_block", "prefill"), default="sample_sequence")
    parser.add_argument(
        "--optimized-inference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Select the best non-kernel cache/reuse path for the requested variant.",
    )
    parser.add_argument("--use-prefix-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-fast-dllm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fast-dllm-threshold", type=float, default=0.9)
    parser.add_argument(
        "--allow-recurrent-cache-overflow",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Approximate recurrent-hybrid systems probe: when generation exceeds max_context_tokens, "
            "trim attention K/V under RoPE but carry Mamba recurrent states instead of rebuilding."
        ),
    )
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--compile-denoiser",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile the fixed-shape denoise_block callable used by this benchmark.",
    )
    parser.add_argument(
        "--compile-sample-cached-denoise",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in torch.compile around sample_sequence cached denoise calls. This is useful only when cache "
            "tensor shapes are stable enough to avoid repeated recompilation."
        ),
    )
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measure-runs", type=int, default=5)
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="If set, profile measured inference iterations and write chrome trace plus a top-ops table.",
    )
    parser.add_argument(
        "--profile-skip-trace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When profiling, write the top-op table and JSON summary but skip large Chrome trace export.",
    )
    parser.add_argument(
        "--stage-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For sample_sequence, run a low-overhead stage timing pass and report prefill, block denoise/sample, "
            "context copy, and prefix-cache update times."
        ),
    )
    parser.add_argument("--profile-row-limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--use-active-set", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--active-threshold", type=float, default=0.9)
    parser.add_argument("--active-halo", type=int, default=8)
    parser.add_argument("--active-freeze-rule", choices=("confidence", "persistence", "head"), default="confidence")
    parser.add_argument("--active-patience", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_cuda_backend()
    if args.allow_recurrent_cache_overflow:
        os.environ["BLOCK_DIFFUSION_ALLOW_RECURRENT_CACHE_OVERFLOW"] = "1"
    if args.mamba_backend != "auto":
        os.environ["BLOCK_DIFFUSION_MAMBA_BACKEND"] = args.mamba_backend
    if args.compile_sample_cached_denoise:
        os.environ["BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE"] = "1"
    if args.mode == "sample_sequence":
        output_len = args.output_len if args.output_len is not None else args.seq_len
        if output_len is None:
            raise ValueError("sample_sequence requires --output-len or --seq-len")
        if args.seq_len is not None and args.output_len is not None and args.seq_len != args.output_len:
            raise ValueError("when both are set for sample_sequence, --seq-len must match --output-len")
        if args.prompt_len < 0:
            raise ValueError("--prompt-len must be non-negative")
        if output_len % args.block_size != 0:
            raise ValueError(f"output_len {output_len} must be divisible by block_size {args.block_size}")
        bench_seq_len = output_len
        config_seq_len = max(args.max_seq_len_override or 0, args.prompt_len + args.block_size, output_len)
    else:
        if args.seq_len is None:
            raise ValueError(f"{args.mode} requires --seq-len")
        if args.seq_len % args.block_size != 0:
            raise ValueError(f"seq_len {args.seq_len} must be divisible by block_size {args.block_size}")
        output_len = args.seq_len
        bench_seq_len = args.seq_len
        config_seq_len = max(args.max_seq_len_override or 0, args.seq_len)
    config_window_blocks = max(1, (config_seq_len + args.block_size - 1) // args.block_size)

    device = resolve_device(args.device)
    if args.checkpoint is not None:
        model, config = load_checkpoint(args.checkpoint, device)
        if config.block_size != args.block_size:
            raise ValueError(
                f"checkpoint block_size={config.block_size} does not match --block-size={args.block_size}; "
                "checkpointed sample_sequence benchmarks require matching block sizes"
            )
        config_updates = {
            **config.__dict__,
            "window_blocks": config_window_blocks,
            "diffusion_steps": args.diffusion_steps,
        }
        if args.variant != config.variant:
            override = (config.variant, args.variant)
            if override not in SAFE_CHECKPOINT_VARIANT_OVERRIDES:
                raise ValueError(
                    f"checkpoint variant {config.variant!r} is not safely compatible with requested "
                    f"inference variant {args.variant!r}"
                )
            config_updates["variant"] = args.variant
        if args.mamba_chunk_size is not None:
            config_updates["mamba_chunk_size"] = args.mamba_chunk_size
        config = ModelConfig(**config_updates)
        model.config = config
        for layer in getattr(model, "layers", []):
            if hasattr(layer, "variant"):
                layer.variant = config.variant
    else:
        config = ModelConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            mlp_ratio=args.mlp_ratio,
            block_size=args.block_size,
            window_blocks=config_window_blocks,
            max_seq_len_override=args.max_seq_len_override,
            diffusion_steps=args.diffusion_steps,
            position_encoding=args.position_encoding,
            rope_theta=args.rope_theta,
            variant=args.variant,
            attention_period=args.attention_period,
            mamba_d_state=args.mamba_d_state,
            mamba_d_conv=args.mamba_d_conv,
            mamba_expand=args.mamba_expand,
            mamba_chunk_size=args.mamba_chunk_size if args.mamba_chunk_size is not None else ModelConfig.mamba_chunk_size,
        )
        model = BlockDiffusionDenoiser(config).to(device)
    model_parallel_devices: list[torch.device] = []
    if args.model_parallel_devices:
        if args.model_parallel_devices.strip().lower() == "auto":
            if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
                raise ValueError("--model-parallel-devices=auto requires at least two visible CUDA devices")
            model_parallel_devices = [torch.device(f"cuda:{idx}") for idx in range(torch.cuda.device_count())]
        else:
            model_parallel_devices = [
                torch.device(item.strip())
                for item in args.model_parallel_devices.split(",")
                if item.strip()
            ]
        if len(model_parallel_devices) < 2:
            raise ValueError("--model-parallel-devices requires at least two devices")
        model.enable_layerwise_model_parallel(model_parallel_devices)
        if args.cuda_graphs:
            print(
                json.dumps(
                    {
                        "event": "disable_cuda_graphs_for_model_parallel",
                        "reason": "single-process layerwise model parallelism launches work on multiple CUDA devices",
                    }
                ),
                flush=True,
            )
            args.cuda_graphs = False
        for graph_env in (
            "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH",
            "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH",
        ):
            os.environ[graph_env] = "0"
    apply_optimized_inference_defaults(args, config.variant)
    autocast_enabled, autocast_dtype = resolve_precision(
        type("TrainLike", (), {"precision": args.precision, "bf16": args.precision in {"auto", "bf16"}})(),
        device,
    )
    model.eval()
    parameter_count = sum(param.numel() for param in model.parameters())
    resolved_gdn_impls = sorted(
        {
            str(getattr(getattr(layer, "mixer", None), "impl"))
            for layer in getattr(model, "layers", [])
            if getattr(getattr(layer, "mixer", None), "impl", None) is not None
        }
    )
    resolved_mamba_backends = sorted(
        {
            str(getattr(getattr(layer, "mixer", None), "backend"))
            for layer in getattr(model, "layers", [])
            if getattr(getattr(layer, "mixer", None), "backend", None) is not None
        }
    )
    objective = BlockDiffusionObjective(config)
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(args.seed)
    effective_prompt_len = min(args.prompt_len, config.max_context_tokens)
    prompt = torch.zeros(args.batch_size, effective_prompt_len, dtype=torch.long, device=device)
    if args.use_prefix_cache and config.variant not in PREFIX_CACHE_VARIANTS:
        raise ValueError(
            "--use-prefix-cache is only supported for ddit_attention_prefix_cache_v0 and diffumamba_h_partial_bwd"
        )
    if args.use_active_set and not args.use_prefix_cache:
        raise ValueError("--use-active-set requires --use-prefix-cache")
    if args.use_active_set:
        raise ValueError("--use-active-set is not part of the release inference path")
    aux_stats: dict[str, float] = {}
    cuda_stat_devices = model_parallel_devices or ([device] if device.type == "cuda" else [])
    if device.type == "cuda":
        for stat_device in cuda_stat_devices:
            torch.cuda.reset_peak_memory_stats(stat_device)

    def _sync_all_cuda() -> None:
        if device.type == "cuda":
            for stat_device in cuda_stat_devices:
                torch.cuda.synchronize(stat_device)

    def run_sample_sequence() -> None:
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                if args.use_prefix_cache:
                    if args.use_fast_dllm:
                        _, stats = objective.sample_sequence_with_fast_dllm(
                            model,
                            num_blocks=output_len // args.block_size,
                            prompt_tokens=prompt,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            generator=generator,
                            confidence_threshold=args.fast_dllm_threshold,
                            use_prefix_cache=True,
                        )
                        aux_stats.clear()
                        aux_stats.update(stats)
                    elif args.use_active_set:
                        _, stats = objective.sample_sequence_with_active_set(
                            model,
                            num_blocks=output_len // args.block_size,
                            prompt_tokens=prompt,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            generator=generator,
                            confidence_threshold=args.active_threshold,
                            halo=args.active_halo,
                            freeze_rule=args.active_freeze_rule,
                            persistence_steps=args.active_patience,
                        )
                        aux_stats.clear()
                        aux_stats.update(stats)
                    else:
                        _ = objective.sample_sequence_with_cache(
                            model,
                            num_blocks=output_len // args.block_size,
                            prompt_tokens=prompt,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            generator=generator,
                        )
                else:
                    if args.use_fast_dllm:
                        _, stats = objective.sample_sequence_with_fast_dllm(
                            model,
                            num_blocks=output_len // args.block_size,
                            prompt_tokens=prompt,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            generator=generator,
                            confidence_threshold=args.fast_dllm_threshold,
                            use_prefix_cache=False,
                        )
                        aux_stats.clear()
                        aux_stats.update(stats)
                    else:
                        _ = objective.sample_sequence(
                            model,
                            num_blocks=output_len // args.block_size,
                            prompt_tokens=prompt,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            generator=generator,
                        )
        _sync_all_cuda()

    def _sync_device() -> None:
        _sync_all_cuda()

    def _timed(callable_obj):
        _sync_device()
        started_local = time.perf_counter()
        value = callable_obj()
        _sync_device()
        return value, time.perf_counter() - started_local

    def run_sample_sequence_stage_profile() -> dict[str, float]:
        if args.mode != "sample_sequence":
            raise ValueError("--stage-profile is only supported for --mode sample_sequence")
        use_block_cuda_graph = _env_flag("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH", default=True)
        stats = {
            "stage_prefill_seconds": 0.0,
            "stage_graph_setup_seconds": 0.0,
            "stage_static_cache_copy_seconds": 0.0,
            "stage_block_seconds": 0.0,
            "stage_context_copy_seconds": 0.0,
            "stage_prefix_update_seconds": 0.0,
            "stage_num_blocks": float(output_len // args.block_size),
        }
        use_stable_sequence_graph = (
            args.use_prefix_cache
            and device.type == "cuda"
            and os.environ.get("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH", "0").lower()
            in {"1", "true", "yes", "on"}
            and not args.use_fast_dllm
            and not args.use_active_set
        )
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                context, context_len_local = objective._allocate_generation_context(
                    model,
                    prompt,
                    num_blocks=output_len // args.block_size,
                )
                prefix_cache_local = None
                if args.use_prefix_cache:
                    prefix_cache_local, elapsed_stage = _timed(
                        lambda: objective._initial_prefix_cache(model, context[:, :context_len_local])
                    )
                    stats["stage_prefill_seconds"] += elapsed_stage
                if use_stable_sequence_graph:
                    if prefix_cache_local is None:
                        raise RuntimeError("missing prefix cache")

                    def setup_stable_sequence_graph():
                        static_cache_local = objective._allocate_static_packed_cache_from_prefix(
                            prefix_cache_local,
                            max_context_len=config.max_context_tokens,
                        )
                        current_local = torch.full(
                            (prefix_cache_local.batch_size, config.block_size),
                            config.mask_token_id,
                            dtype=torch.long,
                            device=device,
                        )
                        timestep_tensors_local, remask_probs_local = objective._reverse_step_tensors(
                            batch=prefix_cache_local.batch_size,
                            device=device,
                        )
                        static_noisy_local = torch.empty_like(current_local)
                        static_timestep_local = torch.empty_like(timestep_tensors_local[0])
                        static_noisy_local.copy_(current_local)
                        static_timestep_local.copy_(timestep_tensors_local[0])
                        outputs_local = model.denoise_block_outputs_with_packed_cache(
                            static_cache_local,
                            static_noisy_local,
                            static_timestep_local,
                        )
                        logits_local = outputs_local["logits"]
                        torch.cuda.synchronize(device)
                        graph_local = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_local):
                            outputs_local = model.denoise_block_outputs_with_packed_cache(
                                static_cache_local,
                                static_noisy_local,
                                static_timestep_local,
                            )
                            logits_local = outputs_local["logits"]
                        return (
                            static_cache_local,
                            current_local,
                            timestep_tensors_local,
                            remask_probs_local,
                            static_noisy_local,
                            static_timestep_local,
                            graph_local,
                            logits_local,
                        )

                    (
                        static_cache,
                        current,
                        timestep_tensors,
                        remask_probs,
                        static_noisy,
                        static_timestep,
                        graph,
                        logits,
                    ), elapsed_stage = _timed(setup_stable_sequence_graph)
                    stats["stage_graph_setup_seconds"] += elapsed_stage

                    for block_index in range(output_len // args.block_size):
                        _, elapsed_stage = _timed(
                            lambda: objective._copy_prefix_cache_to_static_packed_cache(
                                static_cache,
                                prefix_cache_local,
                            )
                        )
                        stats["stage_static_cache_copy_seconds"] += elapsed_stage
                        current.fill_(config.mask_token_id)

                        def denoise_current_block():
                            for step_index, step in enumerate(reversed(range(config.diffusion_steps))):
                                static_noisy.copy_(current)
                                static_timestep.copy_(timestep_tensors[step_index])
                                graph.replay()
                                step_logits = objective._maybe_scale_logits(logits, args.temperature)
                                if args.top_k is not None:
                                    top_values, _ = torch.topk(
                                        step_logits,
                                        k=min(args.top_k, step_logits.shape[-1]),
                                        dim=-1,
                                    )
                                    cutoff = top_values[..., -1:].clone()
                                    step_logits = step_logits.masked_fill(step_logits < cutoff, float("-inf"))
                                probs = step_logits.softmax(dim=-1)
                                sampled = torch.multinomial(
                                    probs.view(-1, probs.shape[-1]),
                                    num_samples=1,
                                    generator=generator,
                                )
                                sampled = sampled.view(prefix_cache_local.batch_size, config.block_size)
                                if step == 0:
                                    current.copy_(sampled)
                                    continue
                                current.copy_(
                                    objective._remask_sampled(
                                        sampled,
                                        remask_prob=remask_probs[step_index],
                                        generator=generator,
                                    )
                                )
                            return current.clone()

                        block, elapsed_stage = _timed(denoise_current_block)
                        stats["stage_block_seconds"] += elapsed_stage
                        block_len = block.shape[1]

                        _, elapsed_stage = _timed(
                            lambda: context[:, context_len_local : context_len_local + block_len].copy_(block)
                        )
                        stats["stage_context_copy_seconds"] += elapsed_stage
                        context_len_local += block_len
                        if block_index + 1 == output_len // args.block_size:
                            break
                        prefix_cache_local, elapsed_stage = _timed(
                            lambda: objective._append_block_to_prefix_cache(
                                model,
                                prefix_cache=prefix_cache_local,
                                context=context[:, :context_len_local],
                                block=block,
                            )
                        )
                        stats["stage_prefix_update_seconds"] += elapsed_stage
                    return stats
                for _ in range(output_len // args.block_size):
                    cropped_start = max(0, context_len_local - config.max_context_tokens)
                    cropped = context[:, cropped_start:context_len_local]
                    if args.use_prefix_cache:
                        if prefix_cache_local is None:
                            raise RuntimeError("missing prefix cache")
                        if args.use_fast_dllm:
                            (block, block_stats), elapsed_stage = _timed(
                                lambda: objective.sample_block_with_fast_dllm_cache(
                                    model,
                                    prefix_cache=prefix_cache_local,
                                    temperature=args.temperature,
                                    top_k=args.top_k,
                                    generator=generator,
                                    confidence_threshold=args.fast_dllm_threshold,
                                )
                            )
                            aux_stats.clear()
                            aux_stats.update(block_stats)
                        elif args.use_active_set:
                            (block, block_stats), elapsed_stage = _timed(
                                lambda: objective.sample_block_with_active_set(
                                    model,
                                    prefix_cache=prefix_cache_local,
                                    temperature=args.temperature,
                                    top_k=args.top_k,
                                    generator=generator,
                                    confidence_threshold=args.active_threshold,
                                    halo=args.active_halo,
                                    freeze_rule=args.active_freeze_rule,
                                    persistence_steps=args.active_patience,
                                )
                            )
                            aux_stats.clear()
                            aux_stats.update(block_stats)
                        else:
                            if use_block_cuda_graph:
                                block, elapsed_stage = _timed(
                                    lambda: objective.sample_block_with_cache_cuda_graph(
                                        model,
                                        prefix_cache=prefix_cache_local,
                                        temperature=args.temperature,
                                        top_k=args.top_k,
                                        generator=generator,
                                    )
                                )
                            else:
                                block, elapsed_stage = _timed(
                                    lambda: objective.sample_block_with_cache(
                                        model,
                                        prefix_cache=prefix_cache_local,
                                        temperature=args.temperature,
                                        top_k=args.top_k,
                                        generator=generator,
                                    )
                                )
                    else:
                        block, elapsed_stage = _timed(
                            lambda: objective.sample_block(
                                model,
                                context_tokens=cropped,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                generator=generator,
                            )
                        )
                    stats["stage_block_seconds"] += elapsed_stage
                    block_len = block.shape[1]

                    _, elapsed_stage = _timed(
                        lambda: context[:, context_len_local : context_len_local + block_len].copy_(block)
                    )
                    stats["stage_context_copy_seconds"] += elapsed_stage
                    context_len_local += block_len

                    if args.use_prefix_cache:
                        prefix_cache_local, elapsed_stage = _timed(
                            lambda: objective._append_block_to_prefix_cache(
                                model,
                                prefix_cache=prefix_cache_local,
                                context=context[:, :context_len_local],
                                block=block,
                            )
                        )
                        stats["stage_prefix_update_seconds"] += elapsed_stage
        return stats

    context_len = max(0, bench_seq_len - args.block_size)
    static_context = torch.zeros(args.batch_size, context_len, dtype=torch.long, device=device)
    static_noisy = torch.full(
        (args.batch_size, args.block_size),
        fill_value=config.mask_token_id,
        dtype=torch.long,
        device=device,
    )
    static_timestep = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    prefix_cache = None
    if args.use_prefix_cache:
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                prefix_cache = model.prefill_prefix_cache(static_context)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    compiled_uncached_denoise = None
    compiled_cached_denoise = None
    if args.compile_denoiser:
        if args.mode != "denoise_block":
            raise ValueError("--compile-denoiser currently only supports --mode denoise_block")
        if args.use_active_set:
            raise ValueError("--compile-denoiser currently only supports the base denoise callable, not reuse/span policies")
        if args.cuda_graphs:
            raise ValueError("--compile-denoiser and --cuda-graphs are mutually exclusive in this benchmark")

        if args.use_prefix_cache:
            def cached_denoise(noisy: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
                return model.denoise_block_with_cache(prefix_cache, noisy, timestep)

            compiled_cached_denoise = torch.compile(cached_denoise, mode="reduce-overhead")
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    _ = compiled_cached_denoise(static_noisy, static_timestep)
        else:
            def uncached_denoise(context: torch.Tensor, noisy: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
                return model(context, noisy, timestep)

            compiled_uncached_denoise = torch.compile(uncached_denoise, mode="reduce-overhead")
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    _ = compiled_uncached_denoise(static_context, static_noisy, static_timestep)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    graph = None
    graph_logits = None
    if (
        args.mode == "denoise_block"
        and args.cuda_graphs
        and args.use_prefix_cache
        and not args.use_active_set
    ):
        if device.type != "cuda":
            raise ValueError("--cuda-graphs requires CUDA")
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                graph_logits = model.denoise_block_with_cache(prefix_cache, static_noisy, static_timestep)
            torch.cuda.synchronize(device)
            with torch.cuda.graph(graph):
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    graph_logits = model.denoise_block_with_cache(prefix_cache, static_noisy, static_timestep)
    elif args.mode in {"denoise_block", "prefill"} and args.cuda_graphs and not args.use_prefix_cache:
        if device.type != "cuda":
            raise ValueError("--cuda-graphs requires CUDA")
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                graph_logits = model(static_context, static_noisy, static_timestep)
            torch.cuda.synchronize(device)
            with torch.cuda.graph(graph):
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    graph_logits = model(static_context, static_noisy, static_timestep)

    def run_denoise_block() -> None:
        if args.use_prefix_cache:
            if graph is not None:
                with torch.inference_mode():
                    for step in reversed(range(args.diffusion_steps)):
                        static_timestep.fill_(step)
                        graph.replay()
                        _ = graph_logits
                torch.cuda.synchronize(device)
                return
            with torch.inference_mode():
                active_mask = torch.ones_like(static_noisy, dtype=torch.bool)
                last_prediction = torch.full_like(static_noisy, config.mask_token_id)
                stable_counts = torch.zeros_like(static_noisy, dtype=torch.long)
                local_active_tokens = 0.0
                local_span_width = 0.0
                local_active_steps = 0.0
                for step in reversed(range(args.diffusion_steps)):
                    static_timestep.fill_(step)
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                        if args.use_active_set:
                            span = objective._active_span(active_mask, halo=args.active_halo)
                            if span is None:
                                break
                            span_start, span_end = span
                            if args.active_freeze_rule == "head":
                                outputs = model.denoise_block_span_outputs_with_cache(
                                    prefix_cache,
                                    static_noisy,
                                    static_timestep,
                                    span_start=span_start,
                                    span_end=span_end,
                                )
                                logits = outputs["logits"]
                                confidence = outputs["stability_logits"].sigmoid()
                            else:
                                logits = model.denoise_block_span_with_cache(
                                    prefix_cache,
                                    static_noisy,
                                    static_timestep,
                                    span_start=span_start,
                                    span_end=span_end,
                                )
                                probs = logits.softmax(dim=-1)
                                confidence = probs.max(dim=-1).values
                            local_active_tokens += float(active_mask.sum().item())
                            local_span_width += float(span_end - span_start)
                            local_active_steps += 1.0
                            next_active = active_mask.clone()
                            span_active = next_active[:, span_start:span_end]
                            if args.active_freeze_rule == "persistence":
                                prediction = probs.argmax(dim=-1)
                                prev_prediction = last_prediction[:, span_start:span_end]
                                prev_counts = stable_counts[:, span_start:span_end]
                                next_counts = torch.where(
                                    prediction == prev_prediction,
                                    prev_counts + 1,
                                    torch.ones_like(prev_counts),
                                )
                                last_prediction[:, span_start:span_end] = prediction
                                stable_counts[:, span_start:span_end] = next_counts
                                span_active = span_active & (next_counts < args.active_patience)
                            else:
                                span_active = span_active & (confidence < args.active_threshold)
                            next_active[:, span_start:span_end] = span_active
                            active_mask = next_active
                        elif compiled_cached_denoise is not None:
                            _ = compiled_cached_denoise(static_noisy, static_timestep)
                        else:
                            _ = model.denoise_block_with_cache(prefix_cache, static_noisy, static_timestep)
                if args.use_active_set:
                    aux_stats["active_steps"] = local_active_steps
                    aux_stats["avg_active_tokens"] = local_active_tokens / max(local_active_steps, 1.0)
                    aux_stats["avg_active_span_width"] = local_span_width / max(local_active_steps, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return
        if graph is None:
            with torch.inference_mode():
                for step in reversed(range(args.diffusion_steps)):
                    static_timestep.fill_(step)
                    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                        if compiled_uncached_denoise is not None:
                            _ = compiled_uncached_denoise(static_context, static_noisy, static_timestep)
                        else:
                            _ = model(static_context, static_noisy, static_timestep)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return

        with torch.inference_mode():
            for step in reversed(range(args.diffusion_steps)):
                static_timestep.fill_(step)
                graph.replay()
                _ = graph_logits
        torch.cuda.synchronize(device)

    def run_prefill() -> None:
        if args.use_prefix_cache:
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    _ = model.prefill_prefix_cache(static_context)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return
        if graph is None:
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    _ = model(static_context, static_noisy, static_timestep)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return
        with torch.inference_mode():
            graph.replay()
            _ = graph_logits
        torch.cuda.synchronize(device)

    if args.mode == "sample_sequence":
        run_once = run_sample_sequence
    elif args.mode == "denoise_block":
        run_once = run_denoise_block
    else:
        run_once = run_prefill

    for _ in range(args.warmup_runs):
        run_once()

    stage_profile_summary: dict[str, object] = {}
    if args.stage_profile:
        stage_stats = run_sample_sequence_stage_profile()
        stage_total = sum(
            float(stage_stats[key])
            for key in (
                "stage_prefill_seconds",
                "stage_graph_setup_seconds",
                "stage_static_cache_copy_seconds",
                "stage_block_seconds",
                "stage_context_copy_seconds",
                "stage_prefix_update_seconds",
            )
        )
        stage_profile_summary = {
            **stage_stats,
            "stage_total_seconds": stage_total,
            "stage_block_fraction": float(stage_stats["stage_block_seconds"]) / max(stage_total, 1e-9),
            "stage_static_cache_copy_fraction": float(stage_stats["stage_static_cache_copy_seconds"])
            / max(stage_total, 1e-9),
            "stage_prefix_update_fraction": float(stage_stats["stage_prefix_update_seconds"]) / max(stage_total, 1e-9),
        }

    profile_summary: dict[str, object] = {}
    if args.profile_dir is not None:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profile_stem = (
            f"infer_{config.variant}_{args.mode}_p{args.prompt_len}_o{output_len}"
            f"_b{args.batch_size}_d{config.d_model}_l{config.n_layers}"
        )
        trace_path = args.profile_dir / f"{profile_stem}.chrome.json"
        table_path = args.profile_dir / f"{profile_stem}.table.txt"
        started = time.perf_counter()
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            for _ in range(args.measure_runs):
                run_once()
                prof.step()
        elapsed = time.perf_counter() - started
        if not args.profile_skip_trace:
            prof.export_chrome_trace(str(trace_path))
        sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
        table = prof.key_averages().table(sort_by=sort_key, row_limit=args.profile_row_limit)
        table_path.write_text(table + "\n", encoding="utf-8")
        profile_summary = {
            "profile_trace_path": None if args.profile_skip_trace else str(trace_path),
            "profile_table_path": str(table_path),
            "profile_top_ops": table,
        }
    else:
        started = time.perf_counter()
        for _ in range(args.measure_runs):
            run_once()
        elapsed = time.perf_counter() - started

    total_tokens = args.batch_size * bench_seq_len * args.measure_runs
    cuda_stats: dict[str, object] = {}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        per_device_memory = []
        for stat_device in cuda_stat_devices:
            stat_props = torch.cuda.get_device_properties(stat_device)
            per_device_memory.append(
                {
                    "device": str(stat_device),
                    "device_name": stat_props.name,
                    "device_total_memory_bytes": int(stat_props.total_memory),
                    "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(stat_device)),
                    "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(stat_device)),
                }
            )
        cuda_stats = {
            "device_name": props.name,
            "device_total_memory_bytes": int(props.total_memory),
            "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "model_parallel_devices": [str(stat_device) for stat_device in model_parallel_devices],
            "per_device_memory": per_device_memory,
            "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
            "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
            "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }
    sample_sequence_cached_denoise_cuda_graphs = (
        args.mode == "sample_sequence"
        and args.use_prefix_cache
        and _env_flag("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH", default=True)
    )
    sample_sequence_stable_cached_denoise_cuda_graphs = (
        args.mode == "sample_sequence"
        and args.use_prefix_cache
        and os.environ.get("BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH", "0").lower()
        in {"1", "true", "yes", "on"}
    )
    effective_cuda_graphs = (
        args.cuda_graphs
        or sample_sequence_cached_denoise_cuda_graphs
        or sample_sequence_stable_cached_denoise_cuda_graphs
    )
    print(
        json.dumps(
            {
                "variant": config.variant,
                "parameter_count": int(parameter_count),
                "mode": args.mode,
                "optimized_inference": args.optimized_inference,
                "use_prefix_cache": args.use_prefix_cache,
                "use_fast_dllm": args.use_fast_dllm,
                "fast_dllm_threshold": args.fast_dllm_threshold,
                "allow_recurrent_cache_overflow": args.allow_recurrent_cache_overflow,
                "use_active_set": args.use_active_set,
                "active_threshold": args.active_threshold,
                "active_halo": args.active_halo,
                "active_freeze_rule": args.active_freeze_rule,
                "active_patience": args.active_patience,
                "mamba_chunk_size": config.mamba_chunk_size,
                "requested_mamba_backend": args.mamba_backend,
                "mamba_backend_env": os.environ.get("BLOCK_DIFFUSION_MAMBA_BACKEND"),
                "resolved_mamba_backends": resolved_mamba_backends,
                "native_mamba2_available": layer_mod.NativeMamba2 is not None,
                "native_mamba3_available": layer_mod.NativeMamba3 is not None,
                "native_mamba_inference_params_available": layer_mod.InferenceParams is not None,
                "causal_conv1d_available": layer_mod.causal_conv1d_fn is not None,
                "mamba_chunk_scan_combined_available": layer_mod.mamba_chunk_scan_combined is not None,
                "mamba3_siso_combined_available": layer_mod.mamba3_siso_combined is not None,
                "mamba_disable_import_env": os.environ.get("BLOCK_DIFFUSION_DISABLE_MAMBA_IMPORT", "0"),
                "native_mamba_disable_import_env": os.environ.get(
                    "BLOCK_DIFFUSION_DISABLE_NATIVE_MAMBA_IMPORT", "0"
                ),
                "force_transformers_mamba_env": os.environ.get("BLOCK_DIFFUSION_FORCE_TRANSFORMERS_MAMBA", "0"),
                "require_native_mamba_env": os.environ.get("BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA", "0"),
                "resolved_gdn_impls": resolved_gdn_impls,
                "flash_attn_with_kvcache_available": layer_mod.flash_attn_with_kvcache is not None,
                "flash_attn_qkvpacked_available": layer_mod.flash_attn_varlen_qkvpacked_func is not None,
                "flash_attn_func_available": layer_mod.flash_attn_func is not None,
                "torch_cuda_arch_list_env": os.environ.get("TORCH_CUDA_ARCH_LIST"),
                "triton_version": importlib.metadata.version("triton")
                if importlib.util.find_spec("triton") is not None
                else None,
                "cuda_graphs": args.cuda_graphs,
                "cuda_graphs_cli": args.cuda_graphs,
                "effective_cuda_graphs": effective_cuda_graphs,
                "sample_sequence_cached_denoise_cuda_graphs": sample_sequence_cached_denoise_cuda_graphs,
                "sample_sequence_stable_cached_denoise_cuda_graphs": sample_sequence_stable_cached_denoise_cuda_graphs,
                "sample_sequence_cached_denoise_cuda_graph_note": (
                    "For sample_sequence, BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH captures "
                    "the fixed-shape cached denoiser inside each generated block after an eager "
                    "pre-capture denoiser call; benchmark warmup_runs warm up full sequence generation."
                ),
                "compile_denoiser": args.compile_denoiser,
                "compile_sample_cached_denoise": args.compile_sample_cached_denoise,
                "compile_sample_cached_denoise_env": os.environ.get(
                    "BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE", "0"
                ),
                "sample_cache_denoise_cudagraph_env": os.environ.get(
                    "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH", "1"
                ),
                "sample_cache_denoise_stable_cudagraph_env": os.environ.get(
                    "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH", "0"
                ),
                "compile_mamba_block_continuation_env": os.environ.get(
                    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION", "0"
                ),
                "compile_mamba_block_cudagraphs_env": os.environ.get(
                    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS", "0"
                ),
                "mamba_assume_cache_readonly_env": os.environ.get(
                    "BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY", "0"
                ),
                "mamba_repack_backward_block_env": os.environ.get(
                    "BLOCK_DIFFUSION_MAMBA_REPACK_BACKWARD_BLOCK", "0"
                ),
                "rebuild_prefix_cache_each_block_env": os.environ.get(
                    "BLOCK_DIFFUSION_REBUILD_PREFIX_CACHE_EACH_BLOCK", "0"
                ),
                "chunked_lm_head_rows_env": os.environ.get("BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS"),
                "mamba_prefill_chunk_tokens_env": os.environ.get("BLOCK_DIFFUSION_MAMBA_PREFILL_CHUNK_TOKENS"),
                "attention_append_key_tile_threshold_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD"
                ),
                "attention_append_key_tile_tokens_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_TOKENS"
                ),
                "attention_mutable_append_cache_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_MUTABLE_APPEND_CACHE"
                ),
                "attention_prealloc_append_cache_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_PREALLOC_APPEND_CACHE"
                ),
                "attention_flash_qkvpacked_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_FLASH_QKVPACKED", "1"
                ),
                "attention_flash_denoise_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_FLASH_DENOISE", "1"
                ),
                "attention_flash_kvcache_append_env": os.environ.get(
                    "BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND", "1"
                ),
                "seq_len": bench_seq_len,
                "prompt_len": args.prompt_len,
                "effective_prompt_len": effective_prompt_len if args.mode == "sample_sequence" else 0,
                "output_len": output_len if args.mode == "sample_sequence" else None,
                "max_context_tokens": config.max_context_tokens,
                "context_len": context_len,
                "active_block_len": args.block_size,
                "batch_size": args.batch_size,
                "diffusion_steps": args.diffusion_steps,
                "warmup_runs": args.warmup_runs,
                "measure_runs": args.measure_runs,
                "elapsed_seconds": elapsed,
                "tokens_per_second": total_tokens / max(elapsed, 1e-6),
                **stage_profile_summary,
                **profile_summary,
                **aux_stats,
                **cuda_stats,
            }
        )
    )


if __name__ == "__main__":
    main()
