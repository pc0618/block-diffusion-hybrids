# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone training throughput benchmark.

This script runs short training probes through the same command construction as
``scripts/train_paper_models.py`` and summarizes the JSON step logs emitted by
``block_diffusion_cuda.train``. It has no Modal dependency and is intended for
paper-facing throughput checks on local GPU nodes, Modal containers, or other
cluster jobs.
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
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_paper_models import (  # noqa: E402
    ROWS,
    _as_list,
    _build_command,
    _collect_env,
    _load_config,
    _row_key,
)


def _parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.replace(",", " ").split() if part.strip()]


def _parse_env_override(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--env expects KEY=VALUE")
    key, env_value = value.split("=", 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError("--env expects non-empty KEY")
    return key, env_value


def _device_name(device: str) -> str | None:
    if not device.startswith("cuda"):
        return None
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')",
        ],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "failed to query CUDA device")
    return proc.stdout.strip()


def _step_logs(stdout: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith('{"step"'):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _mean(values: list[float]) -> float | None:
    return None if not values else sum(values) / len(values)


def _max(values: list[float]) -> float | None:
    return None if not values else max(values)


def _throughput_summary(logs: list[dict[str, Any]], *, warmup_steps: int, target_tokens: int | None) -> dict[str, Any]:
    if not logs:
        return {
            "warmup_steps": warmup_steps,
            "measured_steps": 0,
            "mean_interval_effective_tokens_per_second": None,
            "mean_effective_tokens_per_second": None,
            "mean_interval_effective_estimated_mfu": None,
            "peak_cuda_allocated_gb": None,
            "peak_cuda_reserved_gb": None,
            "estimated_hours_for_target_tokens": None,
        }

    measured = [row for row in logs if int(row.get("step", -1)) >= warmup_steps]
    if not measured:
        measured = logs[-1:]

    interval_tps = [
        float(row["interval_effective_tokens_per_second"])
        for row in measured
        if row.get("interval_effective_tokens_per_second") is not None
    ]
    effective_tps = [
        float(row["effective_tokens_per_second"]) for row in measured if row.get("effective_tokens_per_second") is not None
    ]
    interval_mfu = [
        float(row["interval_effective_estimated_mfu"])
        for row in measured
        if row.get("interval_effective_estimated_mfu") is not None
    ]
    effective_mfu = [
        float(row["effective_estimated_mfu"]) for row in measured if row.get("effective_estimated_mfu") is not None
    ]
    allocated = [
        float(row["peak_cuda_allocated_gb"]) for row in logs if row.get("peak_cuda_allocated_gb") is not None
    ]
    reserved = [float(row["peak_cuda_reserved_gb"]) for row in logs if row.get("peak_cuda_reserved_gb") is not None]
    tps_for_eta = _mean(interval_tps) or _mean(effective_tps)
    return {
        "warmup_steps": warmup_steps,
        "measured_steps": len(measured),
        "mean_interval_effective_tokens_per_second": _mean(interval_tps),
        "mean_effective_tokens_per_second": _mean(effective_tps),
        "last_interval_effective_tokens_per_second": None if not interval_tps else interval_tps[-1],
        "mean_interval_effective_estimated_mfu": _mean(interval_mfu),
        "mean_effective_estimated_mfu": _mean(effective_mfu),
        "peak_cuda_allocated_gb": _max(allocated),
        "peak_cuda_reserved_gb": _max(reserved),
        "target_tokens": target_tokens,
        "estimated_hours_for_target_tokens": None
        if not tps_for_eta or target_tokens is None
        else target_tokens / tps_for_eta / 3600.0,
    }


def _summary_value(summary: dict[str, Any], key: str) -> Any:
    return None if not summary else summary.get(key)


def _write_summaries(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    summary_rows: list[dict[str, Any]] = []
    for row in rows:
        summary = row.get("throughput") or {}
        metadata = row.get("metadata") or {}
        summary_rows.append(
            {
                "row_key": metadata.get("row_key"),
                "variant": metadata.get("variant"),
                "lr": metadata.get("lr"),
                "global_batch": metadata.get("global_batch"),
                "steps": metadata.get("steps"),
                "tokens": metadata.get("tokens"),
                "mean_interval_effective_tokens_per_second": _summary_value(
                    summary, "mean_interval_effective_tokens_per_second"
                ),
                "mean_effective_tokens_per_second": _summary_value(summary, "mean_effective_tokens_per_second"),
                "mean_interval_effective_estimated_mfu": _summary_value(
                    summary, "mean_interval_effective_estimated_mfu"
                ),
                "peak_cuda_reserved_gb": _summary_value(summary, "peak_cuda_reserved_gb"),
                "estimated_hours_for_target_tokens": _summary_value(summary, "estimated_hours_for_target_tokens"),
                "ok": row.get("ok", False),
            }
        )

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if summary_rows:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    lines = [
        "| Row | Variant | LR | Global batch | interval tok/s | MFU | Reserved GB | Target ETA h |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        tps = row["mean_interval_effective_tokens_per_second"] or row["mean_effective_tokens_per_second"]
        mfu = row["mean_interval_effective_estimated_mfu"]
        mem = row["peak_cuda_reserved_gb"]
        eta = row["estimated_hours_for_target_tokens"]
        lines.append(
            "| {row_key} | `{variant}` | {lr} | {gb} | {tps} | {mfu} | {mem} | {eta} |".format(
                row_key=row["row_key"],
                variant=row["variant"],
                lr=row["lr"],
                gb=row["global_batch"],
                tps="--" if tps is None else f"{float(tps):.2f}",
                mfu="--" if mfu is None else f"{float(mfu):.4f}",
                mem="--" if mem is None else f"{float(mem):.2f}",
                eta="--" if eta is None else f"{float(eta):.2f}",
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


def _selected_rows(raw_rows: str) -> set[str]:
    if raw_rows.strip().lower() == "all":
        return set(ROWS)
    return {_row_key(part) for part in _parse_csv(raw_rows)}


def _row_lrs(row_config: dict[str, Any], lr_override: list[str]) -> list[str]:
    if lr_override:
        return lr_override
    values = _as_list(row_config.get("benchmark_lrs", row_config.get("lrs", row_config.get("lr"))))
    if not values:
        raise ValueError(f"row {row_config.get('key')!r} has no lr/lrs")
    return [str(values[0])]


def _benchmark_config(base_config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = dict(base_config)
    config["steps"] = args.steps
    config["log_every"] = 1
    config["eval_every"] = 0
    config["save_every"] = 0
    config["out_root"] = str(args.out_dir / "runs")
    config["run_suffix"] = args.run_suffix
    if args.no_wandb:
        config.pop("wandb_project", None)
    if args.nproc_per_node is not None:
        config["nproc_per_node"] = args.nproc_per_node
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        config["grad_accum"] = args.grad_accum
    if args.zero_stage is not None:
        config["zero_stage"] = args.zero_stage
    if args.train_seq_len is not None:
        config["train_seq_len"] = args.train_seq_len
    if args.max_seq_len is not None:
        config["max_seq_len"] = args.max_seq_len
    if args.target_tokens is not None:
        config["target_tokens"] = args.target_tokens
    return config


def _strip_save_final(cmd: list[str]) -> list[str]:
    return [*cmd, "--no-save-final-checkpoint"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run short standalone training throughput probes for paper architecture rows."
    )
    parser.add_argument("config", type=Path, help="Training JSON config, e.g. configs/training/350m_8gpu_dclm.json.")
    parser.add_argument("--rows", default="all", help="Comma-separated row keys, or all.")
    parser.add_argument("--lrs", default="", help="Optional comma-separated LR override. Defaults to first LR per row.")
    parser.add_argument("--steps", type=int, default=20, help="Total optimizer steps to run for each probe.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Ignore logs before this step in summaries.")
    parser.add_argument("--target-tokens", type=int, default=None, help="Token budget for ETA estimates.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/training_throughput"))
    parser.add_argument("--run-suffix", default="throughput")
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Per-GPU batch override.")
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--zero-stage", type=int, default=None)
    parser.add_argument("--train-seq-len", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--device", default="cuda", help="Expected device family for optional device check.")
    parser.add_argument("--require-device-substring", default="")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-commands", action="store_true")
    parser.add_argument("--no-env-defaults", action="store_true")
    parser.add_argument("--no-wandb", action="store_true", default=True)
    parser.add_argument("--wandb", dest="no_wandb", action="store_false", help="Keep config W&B project enabled.")
    parser.add_argument("--env", action="append", type=_parse_env_override, default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be non-negative")

    if args.require_device_substring:
        device_name = _device_name(args.device)
        if device_name is None:
            raise RuntimeError("--require-device-substring is only meaningful for CUDA devices")
        if args.require_device_substring not in device_name:
            raise RuntimeError(
                f"required device substring {args.require_device_substring!r}, got {device_name!r}"
            )

    selected = _selected_rows(args.rows)
    lr_override = _parse_csv(args.lrs)
    base_config = _load_config(args.config)
    config = _benchmark_config(base_config, args)
    if args.no_env_defaults:
        config["no_env_defaults"] = True
    env = _collect_env(config)
    for key, value in args.env:
        env[key] = value

    out_dir = args.out_dir
    rows_dir = out_dir / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "args": _jsonable_args(args),
        "config": config,
        "env": env,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results: list[dict[str, Any]] = []
    for row_config in _as_list(config.get("rows")):
        if not isinstance(row_config, dict):
            raise ValueError("each config row must be an object")
        row_key = _row_key(str(row_config["key"]))
        if row_key not in selected:
            continue
        for lr in _row_lrs(row_config, lr_override):
            cmd, metadata = _build_command(config, row_config | {"key": row_key}, lr)
            cmd = _strip_save_final(cmd)
            row_id = f"{metadata['row_key']}__lr{str(lr).replace('.', 'p').replace('-', 'm')}__steps{args.steps}"
            row_path = rows_dir / f"{row_id}.json"
            if args.skip_existing and row_path.exists():
                row = json.loads(row_path.read_text())
                if row.get("ok"):
                    results.append(row)
                    continue
            if args.print_commands or args.dry_run:
                print(" ".join(shlex.quote(part) for part in cmd), flush=True)
            if args.dry_run:
                continue

            print(
                json.dumps(
                    {
                        "event": "training_throughput_start",
                        "row_key": metadata["row_key"],
                        "variant": metadata["variant"],
                        "lr": lr,
                        "steps": args.steps,
                        "cmd": cmd,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            started = time.time()
            run_env = os.environ.copy()
            run_env.update(env)
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=run_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            wall_seconds = time.time() - started
            logs = _step_logs(proc.stdout)
            throughput = _throughput_summary(
                logs,
                warmup_steps=args.warmup_steps,
                target_tokens=args.target_tokens or int(metadata["tokens"]),
            )
            row = {
                "ok": proc.returncode == 0,
                "metadata": metadata,
                "throughput": throughput,
                "step_logs": logs,
                "cmd": cmd,
                "elapsed_wall_seconds": wall_seconds,
                "stdout_tail": proc.stdout[-8000:],
                "stderr_tail": proc.stderr[-8000:],
            }
            row_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            results.append(row)
            print(
                json.dumps(
                    {
                        "event": "training_throughput_done",
                        "row_key": metadata["row_key"],
                        "lr": lr,
                        "ok": row["ok"],
                        "mean_interval_effective_tokens_per_second": throughput[
                            "mean_interval_effective_tokens_per_second"
                        ],
                        "peak_cuda_reserved_gb": throughput["peak_cuda_reserved_gb"],
                        "row_path": str(row_path),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"training throughput probe failed for {metadata['row_key']} lr={lr}: "
                    f"{proc.stderr[-4000:]}"
                )

    if not args.dry_run:
        _write_summaries(out_dir, results)
        print(json.dumps({"event": "summary_written", "out_dir": str(out_dir)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
