# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone paper-facing inference throughput benchmark.

This script runs the four architecture rows used in the paper by calling the
lower-level ``block_diffusion_cuda.bench_bdlm_infer`` module with explicit
geometry and optimization defaults. It intentionally has no Modal dependency:
use it locally, inside a Modal container, or on any single-GPU host with the
repo installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
DEFAULT_EXTENDED_BLOCK_LENGTHS = (131072, 204800, 262144)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    variant: str
    optimized_inference: bool
    is_block_model: bool
    d_model: int | None = None
    n_layers: int | None = None
    n_heads: int | None = None
    mamba_d_state: int | None = None
    mamba_chunk_size: int | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "full_attention": ModelSpec(
        key="full_attention",
        label="Full attention",
        variant="ddit_attention",
        optimized_inference=False,
        is_block_model=False,
    ),
    "full_diffumamba_h": ModelSpec(
        key="full_diffumamba_h",
        label="Full DiffuMamba-H",
        variant="diffumamba_h",
        optimized_inference=False,
        is_block_model=False,
    ),
    "bdlm_attention": ModelSpec(
        key="bdlm_attention",
        label="BDLM attention",
        variant="ddit_attention_prefix_cache_v0",
        optimized_inference=True,
        is_block_model=True,
    ),
    "bdlm_mamba2_h": ModelSpec(
        key="bdlm_mamba2_h",
        label="BDLM Mamba2-H",
        variant="diffumamba_h_partial_bwd",
        optimized_inference=True,
        is_block_model=True,
        d_model=832,
        n_layers=18,
        n_heads=16,
        mamba_d_state=128,
        mamba_chunk_size=512,
    ),
}


@dataclass(frozen=True)
class ScalePreset:
    d_model: int
    n_layers: int
    n_heads: int
    mamba_d_state: int
    mamba_chunk_size: int


SCALE_PRESETS: dict[str, ScalePreset] = {
    # The current COLM sweep configuration used for matched architecture runs.
    "colm_350m": ScalePreset(
        d_model=896,
        n_layers=18,
        n_heads=14,
        mamba_d_state=128,
        mamba_chunk_size=512,
    ),
    # Larger historical figure-generation geometry. Kept explicit so old rows
    # can be reproduced without relying on hidden Modal env defaults.
    "wide_700m": ScalePreset(
        d_model=1280,
        n_layers=22,
        n_heads=20,
        mamba_d_state=128,
        mamba_chunk_size=512,
    ),
}


OPTIMIZATION_ENV_DEFAULTS = {
    "BLOCK_DIFFUSION_ENABLE_TF32": "1",
    "BLOCK_DIFFUSION_FLOAT32_MATMUL_PRECISION": "high",
    "BLOCK_DIFFUSION_CUDNN_BENCHMARK": "1",
    "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH": "1",
    "BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH": "0",
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION": "1",
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS": "1",
    "BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE": "0",
    "BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY": "1",
    "BLOCK_DIFFUSION_MAMBA_REPACK_BACKWARD_BLOCK": "0",
    "BLOCK_DIFFUSION_MAMBA_PREFILL_CHUNK_TOKENS": "65536",
    "BLOCK_DIFFUSION_ATTENTION_PREALLOC_INITIAL_CACHE": "1",
    "BLOCK_DIFFUSION_ATTENTION_PREALLOC_APPEND_CACHE": "1",
    "BLOCK_DIFFUSION_ATTENTION_MUTABLE_APPEND_CACHE": "1",
    "BLOCK_DIFFUSION_ATTENTION_FLASH_QKVPACKED": "1",
    "BLOCK_DIFFUSION_ATTENTION_FLASH_DENOISE": "1",
    "BLOCK_DIFFUSION_ATTENTION_FLASH_KVCACHE_APPEND": "1",
    "BLOCK_DIFFUSION_ATTENTION_QUERY_CHUNK_TOKENS": "16384",
    "BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_TOKENS": "16384",
    "BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD": "16384",
    "BLOCK_DIFFUSION_ATTENTION_DENOISE_KEY_TILE_TOKENS": "16384",
    "BLOCK_DIFFUSION_ATTENTION_DENOISE_KEY_TILE_THRESHOLD": "16384",
    "BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS": "32768",
}


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated integer")
    return values


def _parse_models(value: str) -> tuple[str, ...]:
    if value.strip().lower() == "all":
        return tuple(MODEL_SPECS)
    models = tuple(part.strip() for part in value.split(",") if part.strip())
    unknown = [model for model in models if model not in MODEL_SPECS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown model key(s): {', '.join(unknown)}; choices: {', '.join(MODEL_SPECS)}"
        )
    return models


def _parse_env_override(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--env expects KEY=VALUE")
    key, env_value = value.split("=", 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError("--env expects non-empty KEY")
    return key, env_value


def _load_checkpoint_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("--checkpoint-json must contain an object mapping model keys to paths")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if key not in MODEL_SPECS:
            raise ValueError(f"checkpoint map contains unknown model key {key!r}")
        out[str(key)] = str(value)
    return out


def _device_name(device: str) -> str | None:
    if not device.startswith("cuda"):
        return None
    code = (
        "import torch; "
        "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "failed to query CUDA device")
    return proc.stdout.strip()


def _json_last_line(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("benchmark stdout did not contain a JSON result line")


def _command_for_row(
    *,
    args: argparse.Namespace,
    preset: ScalePreset,
    spec: ModelSpec,
    output_len: int,
    checkpoint: str | None,
) -> list[str]:
    max_seq_len = max(args.max_seq_len, args.prompt_len + output_len, args.block_size)
    d_model = spec.d_model or preset.d_model
    n_heads = spec.n_heads or preset.n_heads
    n_layers = spec.n_layers or preset.n_layers
    mamba_d_state = spec.mamba_d_state or preset.mamba_d_state
    mamba_chunk_size = spec.mamba_chunk_size or preset.mamba_chunk_size
    cmd = [
        sys.executable,
        "-m",
        "block_diffusion_cuda.bench_bdlm_infer",
        "--variant",
        spec.variant,
        "--mode",
        "sample_sequence",
        "--max-seq-len-override",
        str(max_seq_len),
        "--prompt-len",
        str(args.prompt_len),
        "--output-len",
        str(output_len),
        "--batch-size",
        str(args.batch_size),
        "--diffusion-steps",
        str(args.diffusion_steps),
        "--block-size",
        str(args.block_size),
        "--position-encoding",
        args.position_encoding,
        "--rope-theta",
        str(args.rope_theta),
        "--d-model",
        str(args.d_model if args.d_model is not None else d_model),
        "--n-heads",
        str(args.n_heads if args.n_heads is not None else n_heads),
        "--n-layers",
        str(args.n_layers if args.n_layers is not None else n_layers),
        "--mamba-d-state",
        str(args.mamba_d_state if args.mamba_d_state is not None else mamba_d_state),
        "--mamba-chunk-size",
        str(args.mamba_chunk_size if args.mamba_chunk_size is not None else mamba_chunk_size),
        "--device",
        args.device,
        "--precision",
        args.precision,
        "--warmup-runs",
        str(args.warmup_runs),
        "--measure-runs",
        str(args.measure_runs),
    ]
    if spec.optimized_inference:
        cmd.append("--optimized-inference")
    if args.compile_sample_cached_denoise:
        cmd.append("--compile-sample-cached-denoise")
    if checkpoint is not None:
        cmd.extend(["--checkpoint", checkpoint])
    return cmd


def _row_id(model_key: str, output_len: int) -> str:
    return f"{model_key}__p0_o{output_len}"


def _write_summaries(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    summary_rows: list[dict[str, Any]] = []
    for row in rows:
        result = row.get("result") or {}
        summary_rows.append(
            {
                "model_key": row["model_key"],
                "label": row["label"],
                "variant": row["variant"],
                "output_len": row["output_len"],
                "tokens_per_second": result.get("tokens_per_second"),
                "elapsed_seconds": result.get("elapsed_seconds"),
                "device_name": result.get("device_name") or row.get("device_name"),
                "parameter_count": result.get("parameter_count"),
                "peak_memory_reserved_gb": (
                    None
                    if result.get("peak_memory_reserved_bytes") is None
                    else float(result["peak_memory_reserved_bytes"]) / 1e9
                ),
                "ok": row.get("ok", False),
            }
        )

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)

    lines = [
        "| Model | Variant | Output tokens | tok/s | Reserved GB | Device |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        tps = row["tokens_per_second"]
        mem = row["peak_memory_reserved_gb"]
        lines.append(
            "| {label} | `{variant}` | {output_len} | {tps} | {mem} | {device} |".format(
                label=row["label"],
                variant=row["variant"],
                output_len=row["output_len"],
                tps="--" if tps is None else f"{float(tps):.2f}",
                mem="--" if mem is None else f"{float(mem):.2f}",
                device=row["device_name"] or "--",
            )
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        elif isinstance(value, tuple):
            out[key] = list(value)
        elif isinstance(value, list):
            out[key] = [list(item) if isinstance(item, tuple) else item for item in value]
        else:
            out[key] = value
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run standalone single-GPU inference throughput sweeps for the four "
            "paper-facing block diffusion architectures."
        )
    )
    parser.add_argument("--models", type=_parse_models, default=tuple(MODEL_SPECS))
    parser.add_argument("--scale", choices=tuple(SCALE_PRESETS), default="colm_350m")
    parser.add_argument("--lengths", type=_parse_csv_ints, default=DEFAULT_LENGTHS)
    parser.add_argument(
        "--extended-block-lengths",
        type=_parse_csv_ints,
        default=DEFAULT_EXTENDED_BLOCK_LENGTHS,
        help="Extra lengths run only for BDLM block-cache models unless --include-long-full-sequence is set.",
    )
    parser.add_argument("--include-long-full-sequence", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/inference_throughput"))
    parser.add_argument("--checkpoint-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--diffusion-steps", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=262144)
    parser.add_argument("--position-encoding", choices=("absolute", "rope"), default="rope")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--measure-runs", type=int, default=15)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--mamba-d-state", type=int, default=None)
    parser.add_argument("--mamba-chunk-size", type=int, default=None)
    parser.add_argument("--compile-sample-cached-denoise", action="store_true")
    parser.add_argument("--require-device-substring", default="")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-commands", action="store_true")
    parser.add_argument("--no-env-defaults", action="store_true")
    parser.add_argument("--env", action="append", type=_parse_env_override, default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = SCALE_PRESETS[args.scale]
    checkpoint_map = _load_checkpoint_map(args.checkpoint_json)

    if args.require_device_substring:
        device_name = _device_name(args.device)
        if device_name is None:
            raise RuntimeError("--require-device-substring is only meaningful for CUDA devices")
        if args.require_device_substring not in device_name:
            raise RuntimeError(
                f"required device substring {args.require_device_substring!r}, got {device_name!r}"
            )

    out_dir = args.out_dir
    rows_dir = out_dir / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if not args.no_env_defaults:
        for key, value in OPTIMIZATION_ENV_DEFAULTS.items():
            env.setdefault(key, value)
    for key, value in args.env:
        env[key] = value

    selected_specs = [MODEL_SPECS[key] for key in args.models]
    lengths_by_model: dict[str, list[int]] = {}
    for spec in selected_specs:
        lengths = list(args.lengths)
        if spec.is_block_model or args.include_long_full_sequence:
            lengths.extend(length for length in args.extended_block_lengths if length not in lengths)
        lengths_by_model[spec.key] = lengths

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scale": args.scale,
        "preset": preset.__dict__,
        "models": [spec.__dict__ for spec in selected_specs],
        "lengths_by_model": lengths_by_model,
        "optimization_env": {key: env.get(key) for key in sorted(OPTIMIZATION_ENV_DEFAULTS)},
        "env_overrides": dict(args.env),
        "args": _jsonable_args(args),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    all_rows: list[dict[str, Any]] = []
    for spec in selected_specs:
        for output_len in lengths_by_model[spec.key]:
            if output_len % args.block_size != 0:
                raise ValueError(f"output length {output_len} is not divisible by block size {args.block_size}")
            row_path = rows_dir / f"{_row_id(spec.key, output_len)}.json"
            if args.skip_existing and row_path.exists():
                row = json.loads(row_path.read_text())
                if row.get("ok"):
                    all_rows.append(row)
                    continue
            cmd = _command_for_row(
                args=args,
                preset=preset,
                spec=spec,
                output_len=output_len,
                checkpoint=checkpoint_map.get(spec.key),
            )
            if args.print_commands or args.dry_run:
                print(" ".join(shlex.quote(part) for part in cmd), flush=True)
            if args.dry_run:
                continue
            print(
                json.dumps(
                    {
                        "event": "benchmark_start",
                        "model_key": spec.key,
                        "variant": spec.variant,
                        "output_len": output_len,
                        "cmd": cmd,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            started = time.time()
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            elapsed_wall_seconds = time.time() - started
            ok = proc.returncode == 0
            result: dict[str, Any] | None = None
            error: str | None = None
            if ok:
                try:
                    result = _json_last_line(proc.stdout)
                except Exception as exc:  # pragma: no cover - diagnostic path
                    ok = False
                    error = str(exc)
            else:
                error = proc.stderr[-4000:]
            row = {
                "ok": ok,
                "model_key": spec.key,
                "label": spec.label,
                "variant": spec.variant,
                "optimized_inference": spec.optimized_inference,
                "output_len": output_len,
                "block_size": args.block_size,
                "diffusion_steps": args.diffusion_steps,
                "scale": args.scale,
                "warmup_runs": args.warmup_runs,
                "measure_runs": args.measure_runs,
                "elapsed_wall_seconds": elapsed_wall_seconds,
                "cmd": cmd,
                "result": result,
                "stdout_tail": proc.stdout[-4000:],
                "stderr_tail": proc.stderr[-4000:],
                "error": error,
            }
            row_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            all_rows.append(row)
            print(
                json.dumps(
                    {
                        "event": "benchmark_done",
                        "model_key": spec.key,
                        "output_len": output_len,
                        "ok": ok,
                        "tokens_per_second": None if result is None else result.get("tokens_per_second"),
                        "row_path": str(row_path),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if not ok:
                raise RuntimeError(f"benchmark failed for {spec.key} length {output_len}: {error}")

    if not args.dry_run and all_rows:
        _write_summaries(out_dir, all_rows)
        print(json.dumps({"event": "summary_written", "out_dir": str(out_dir)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
