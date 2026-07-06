# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone training command wrapper for paper reproduction.

The historical training jobs in this repo were submitted through Modal helper
scripts. This wrapper keeps the same BD3LM/DCLM command construction
in a cluster-agnostic form: it reads a JSON config and prints or runs one
``torchrun`` command per architecture/LR row.
"""

from __future__ import annotations

import argparse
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


@dataclass(frozen=True)
class ScaleSpec:
    d_model: int
    n_heads: int
    n_layers: int
    mamba_d_state: int
    mamba_chunk_size: int


@dataclass(frozen=True)
class RowSpec:
    key: str
    label: str
    variant: str
    mode: str


SCALES: dict[str, ScaleSpec] = {
    "87m": ScaleSpec(d_model=448, n_heads=8, n_layers=12, mamba_d_state=64, mamba_chunk_size=128),
    "175m": ScaleSpec(d_model=640, n_heads=10, n_layers=16, mamba_d_state=96, mamba_chunk_size=128),
    "350m": ScaleSpec(d_model=896, n_heads=14, n_layers=18, mamba_d_state=128, mamba_chunk_size=128),
    "700m": ScaleSpec(d_model=1152, n_heads=18, n_layers=24, mamba_d_state=128, mamba_chunk_size=128),
}

ROW_SCALE_OVERRIDES: dict[tuple[str, str], ScaleSpec] = {
    # Keep the Mamba BDLM row in the same 350M class as BDLM attention.
    ("350m", "bdlm_mamba2_h"): ScaleSpec(
        d_model=832,
        n_heads=16,
        n_layers=18,
        mamba_d_state=128,
        mamba_chunk_size=128,
    ),
}

ROWS: dict[str, RowSpec] = {
    "full_attention": RowSpec(
        key="full_attention",
        label="Full attention",
        variant="ddit_attention",
        mode="full_sequence",
    ),
    "full_diffumamba_h": RowSpec(
        key="full_diffumamba_h",
        label="Full DiffuMamba-H",
        variant="diffumamba_h",
        mode="full_sequence",
    ),
    "bdlm_attention": RowSpec(
        key="bdlm_attention",
        label="BDLM attention",
        variant="ddit_attention",
        mode="bdlm",
    ),
    "bdlm_mamba2_h": RowSpec(
        key="bdlm_mamba2_h",
        label="BDLM Mamba2-H",
        variant="diffumamba_h_partial_bwd",
        mode="bdlm",
    ),
}

ROW_ALIASES = {
    "bdlm_mamba2_h_partial_bwd_exact": "bdlm_mamba2_h",
    "bdlm_mamba2_h_gradient_cache": "bdlm_mamba2_h",
    "full_ddit_attention": "full_attention",
    "bdlm_ddit_attention": "bdlm_attention",
}

OPTIMIZATION_ENV_DEFAULTS = {
    "BLOCK_DIFFUSION_MAMBA_BACKEND": "mamba2",
    "BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA": "1",
    "BLOCK_DIFFUSION_DISABLE_FLA_IMPORT": "1",
    "BLOCK_DIFFUSION_DISABLE_FLA_COMPILE": "1",
    "BLOCK_DIFFUSION_DISABLE_COMPILED_FLEX_ATTENTION": "0",
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION": "0",
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS": "0",
    "BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE": "0",
    "BLOCK_DIFFUSION_ENABLE_EXACT_PACKED_MAMBA_LITE_ALL_BLOCK": "1",
    "BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY": "1",
    "BLOCK_DIFFUSION_USE_TILED_LINEAR_CE": "1",
    "BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK": "1024",
    "BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK": "8192",
    "BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS": "512",
    "BLOCK_DIFFUSION_HYBRID_ATTENTION_QUERY_CHUNK_TOKENS": "1024",
    "BLOCK_DIFFUSION_ATTENTION_PACKED_BATCH_CHUNK": "64",
    "BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK": "64",
    "BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK": "auto",
    "BLOCK_DIFFUSION_HYBRID_ATTENTION_PACKED_BATCH_CHUNK": "64",
    "BLOCK_DIFFUSION_PACKED_BACKWARD_BLOCK_CHUNK": "32",
    "BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK": "32",
    "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX": "0",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("training config must be a JSON object")
    return config


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _row_key(raw: str) -> str:
    key = ROW_ALIASES.get(raw, raw)
    if key not in ROWS:
        raise ValueError(f"unknown row key {raw!r}; choices: {', '.join(ROWS)}")
    return key


def _scale_for_row(scale_key: str, row_key: str, row_config: dict[str, Any]) -> ScaleSpec:
    if "scale" in row_config:
        scale_key = str(row_config["scale"])
    if "geometry" in row_config:
        geometry = dict(row_config["geometry"])
        return ScaleSpec(
            d_model=int(geometry["d_model"]),
            n_heads=int(geometry["n_heads"]),
            n_layers=int(geometry["n_layers"]),
            mamba_d_state=int(geometry.get("mamba_d_state", 128)),
            mamba_chunk_size=int(geometry.get("mamba_chunk_size", 128)),
        )
    if scale_key not in SCALES:
        raise ValueError(f"unknown scale {scale_key!r}; choices: {', '.join(SCALES)}")
    return ROW_SCALE_OVERRIDES.get((scale_key, row_key), SCALES[scale_key])


def _lr_tag(lr: str) -> str:
    return lr.replace(".", "p").replace("-", "m").replace("+", "")


def _run_name(
    *,
    scale: str,
    row_key: str,
    train_seq_len: int,
    batch_size: int,
    grad_accum: int,
    lr: str,
    nproc_per_node: int,
    zero_stage: int,
    steps: int,
    suffix: str,
) -> str:
    base = (
        f"{scale}-{row_key}-seq{train_seq_len}-bs{batch_size}-ga{grad_accum}-"
        f"lr{_lr_tag(lr)}-np{nproc_per_node}-zero{zero_stage}-steps{steps}"
    )
    return f"{base}-{suffix}" if suffix else base


def _torchrun_prefix(config: dict[str, Any], *, nproc_per_node: int) -> list[str]:
    launcher = config.get("launcher", {})
    if nproc_per_node <= 1 and not _as_bool(launcher.get("force_torchrun"), default=False):
        return [sys.executable, "-m", "block_diffusion_cuda.train"]

    cmd = [sys.executable, "-m", "torch.distributed.run"]
    nnodes = launcher.get("nnodes")
    node_rank = launcher.get("node_rank")
    rdzv_endpoint = launcher.get("rdzv_endpoint")
    master_port = launcher.get("master_port")
    if nnodes is not None:
        cmd.extend(["--nnodes", str(nnodes)])
    if node_rank is not None:
        cmd.extend(["--node_rank", str(node_rank)])
    if rdzv_endpoint:
        cmd.extend(["--rdzv_backend", str(launcher.get("rdzv_backend", "c10d"))])
        cmd.extend(["--rdzv_endpoint", str(rdzv_endpoint)])
    else:
        cmd.append("--standalone")
    if master_port is not None:
        cmd.extend(["--master_port", str(master_port)])
    cmd.extend(["--nproc_per_node", str(nproc_per_node), "-m", "block_diffusion_cuda.train"])
    return cmd


def _append_bool_flag(cmd: list[str], name: str, enabled: bool) -> None:
    cmd.append(f"--{name}" if enabled else f"--no-{name}")


def _build_command(config: dict[str, Any], row_config: dict[str, Any], lr: str) -> tuple[list[str], dict[str, Any]]:
    scale_key = str(config["scale"])
    row_key = _row_key(str(row_config["key"]))
    row = ROWS[row_key]
    scale = _scale_for_row(scale_key, row_key, row_config)

    nproc_per_node = int(config.get("nproc_per_node", 1))
    zero_stage = int(config.get("zero_stage", 0))
    train_seq_len = int(config.get("train_seq_len", 8192))
    block_size = int(row_config.get("block_size", config.get("block_size", 256)))
    window_blocks = 1 if row.mode == "full_sequence" else train_seq_len // block_size
    batch_size = int(row_config.get("batch_size", config["batch_size"]))
    grad_accum = int(row_config.get("grad_accum", config.get("grad_accum", 1)))
    steps = int(row_config.get("steps", config["steps"]))
    run_suffix = str(row_config.get("run_suffix", config.get("run_suffix", ""))).strip()
    run_name = str(
        row_config.get(
            "wandb_run_name",
            _run_name(
                scale=scale_key,
                row_key=row_key,
                train_seq_len=train_seq_len,
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=lr,
                nproc_per_node=nproc_per_node,
                zero_stage=zero_stage,
                steps=steps,
                suffix=run_suffix,
            ),
        )
    )
    out_dir = Path(str(config.get("out_root", "runs/paper_training"))) / run_name

    cmd = _torchrun_prefix(config, nproc_per_node=nproc_per_node)
    cmd.extend(
        [
            "--variant",
            row.variant,
            "--dataset",
            str(config.get("dataset", "dclm")),
            "--tokenizer",
            str(config.get("tokenizer", "gpt2")),
            "--device",
            str(config.get("device", "cuda")),
            "--precision",
            str(config.get("precision", "bf16")),
            "--no-compile",
            "--ddp" if nproc_per_node > 1 else "--no-ddp",
            "--zero-stage",
            str(zero_stage),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            str(grad_accum),
            "--steps",
            str(steps),
            "--block-size",
            str(block_size),
            "--window-blocks",
            str(window_blocks),
            "--train-seq-len",
            str(train_seq_len),
            "--max-seq-len-override",
            str(config.get("max_seq_len", 262144)),
            "--diffusion-steps",
            str(config.get("diffusion_steps", 16)),
            "--training-objective",
            str(config.get("training_objective", "bd3lm")),
            "--bd3lm-sampling-eps",
            str(config.get("bd3lm_sampling_eps", "1e-3")),
            "--position-encoding",
            str(config.get("position_encoding", "rope")),
            "--rope-theta",
            str(config.get("rope_theta", "10000.0")),
            "--d-model",
            str(scale.d_model),
            "--n-heads",
            str(scale.n_heads),
            "--n-layers",
            str(scale.n_layers),
            "--mlp-ratio",
            str(config.get("mlp_ratio", "4.0")),
            "--mamba-d-state",
            str(scale.mamba_d_state),
            "--mamba-d-conv",
            str(config.get("mamba_d_conv", 4)),
            "--mamba-expand",
            str(config.get("mamba_expand", 2)),
            "--mamba-chunk-size",
            str(scale.mamba_chunk_size),
            "--lr",
            lr,
            "--min-lr",
            str(config.get("min_lr", "1e-6")),
            "--weight-decay",
            str(config.get("weight_decay", "0.1")),
            "--warmup-steps",
            str(config.get("warmup_steps", 2000)),
            "--grad-clip",
            str(config.get("grad_clip", "1.0")),
            "--num-workers",
            str(config.get("num_workers", 0)),
            "--log-every",
            str(config.get("log_every", 1)),
            "--eval-every",
            str(config.get("eval_every", 0)),
            "--save-every",
            str(config.get("save_every", 500)),
            "--seed",
            str(config.get("seed", 0)),
            "--shuffle-buffer",
            str(config.get("shuffle_buffer", 10_000)),
            "--out-dir",
            str(out_dir),
            "--wandb-run-name",
            run_name,
        ]
    )
    if config.get("wandb_project"):
        cmd.extend(["--wandb-project", str(config["wandb_project"])])
    if row.mode == "bdlm":
        cmd.extend(["--all-block-objective", "--hybrid-all-block-prefix-cache-training-v0"])
        if row.variant == "ddit_attention":
            cmd.append("--baseline-all-block-timestep-conditioning")
    _append_bool_flag(cmd, "use-timestep-conditioning", _as_bool(config.get("use_timestep_conditioning"), default=False))
    _append_bool_flag(cmd, "activation-checkpointing", _as_bool(config.get("activation_checkpointing"), default=False))
    _append_bool_flag(cmd, "fused-adamw", _as_bool(config.get("fused_adamw"), default=False))
    _append_bool_flag(cmd, "streaming", _as_bool(config.get("streaming"), default=True))
    if _as_bool(config.get("check_finite"), default=True):
        cmd.append("--check-finite")
    else:
        cmd.append("--no-check-finite")

    hf_dataset = config.get("hf_dataset")
    if hf_dataset:
        cmd.extend(["--hf-dataset", str(hf_dataset)])
    if config.get("hf_dataset_config"):
        cmd.extend(["--hf-dataset-config", str(config["hf_dataset_config"])])
    cmd.extend(
        [
            "--hf-split",
            str(config.get("hf_split", "train")),
            "--hf-text-field",
            str(config.get("hf_text_field", "text")),
        ]
    )

    metadata = {
        "row_key": row_key,
        "label": row.label,
        "variant": row.variant,
        "mode": row.mode,
        "scale": scale_key,
        "geometry": scale.__dict__,
        "lr": lr,
        "batch_size_per_gpu": batch_size,
        "grad_accum": grad_accum,
        "global_batch": batch_size * grad_accum * nproc_per_node,
        "steps": steps,
        "tokens": batch_size * grad_accum * nproc_per_node * train_seq_len * steps,
        "out_dir": str(out_dir),
        "wandb_run_name": run_name,
    }
    return cmd, metadata


def _shell_join_with_env(env: dict[str, str], cmd: list[str]) -> str:
    parts = [f"{key}={shlex.quote(value)}" for key, value in sorted(env.items())]
    parts.extend(shlex.quote(part) for part in cmd)
    return " ".join(parts)


def _collect_env(config: dict[str, Any]) -> dict[str, str]:
    env = {} if _as_bool(config.get("no_env_defaults"), default=False) else dict(OPTIMIZATION_ENV_DEFAULTS)
    for key, value in dict(config.get("env", {})).items():
        env[str(key)] = str(value)
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print or run paper reproduction training commands.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--rows", default="all", help="Comma-separated row keys, or all.")
    parser.add_argument("--lrs", default="", help="Optional comma-separated LR override for every selected row.")
    parser.add_argument("--run", action="store_true", help="Actually execute commands sequentially. Default is dry-run.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rows whose final checkpoint already exists.")
    parser.add_argument("--write-shell", type=Path, default=None, help="Write commands to a shell script.")
    parser.add_argument("--metadata-json", type=Path, default=None, help="Write expanded row metadata to JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    if args.rows.strip().lower() == "all":
        selected = set(ROWS)
    else:
        selected = {_row_key(part.strip()) for part in args.rows.split(",") if part.strip()}
    env = _collect_env(config)
    lr_override = [part.strip() for part in args.lrs.replace(",", " ").split() if part.strip()]
    commands: list[tuple[list[str], dict[str, Any]]] = []
    for row_config in _as_list(config.get("rows")):
        if not isinstance(row_config, dict):
            raise ValueError("each config row must be an object")
        row_key = _row_key(str(row_config["key"]))
        if row_key not in selected:
            continue
        lrs = lr_override or [str(value) for value in _as_list(row_config.get("lrs", row_config.get("lr")))]
        if not lrs:
            raise ValueError(f"row {row_key!r} has no lr/lrs")
        for lr in lrs:
            cmd, metadata = _build_command(config, row_config | {"key": row_key}, lr)
            final_ckpt = Path(metadata["out_dir"]) / ROWS[row_key].variant / f"step-{metadata['steps']}.pt"
            if args.skip_existing and final_ckpt.exists():
                continue
            commands.append((cmd, metadata))

    expanded = {
        "config": str(args.config),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": env,
        "rows": [metadata for _, metadata in commands],
    }
    if args.metadata_json:
        args.metadata_json.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_json.write_text(json.dumps(expanded, indent=2) + "\n", encoding="utf-8")
    if args.write_shell:
        args.write_shell.parent.mkdir(parents=True, exist_ok=True)
        lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
        lines.extend(_shell_join_with_env(env, cmd) for cmd, _ in commands)
        args.write_shell.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        args.write_shell.chmod(0o755)

    print(json.dumps(expanded, indent=2), flush=True)
    if not args.run:
        return

    run_env = os.environ.copy()
    run_env.update(env)
    for cmd, metadata in commands:
        print(
            json.dumps(
                {
                    "event": "training_command_start",
                    "row_key": metadata["row_key"],
                    "lr": metadata["lr"],
                    "cmd": cmd,
                }
            ),
            flush=True,
        )
        subprocess.run(cmd, cwd=REPO_ROOT, env=run_env, check=True)


if __name__ == "__main__":
    main()
