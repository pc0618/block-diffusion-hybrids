from __future__ import annotations

import json
import netrc
import os
import subprocess
import sys
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_PKGS = REPO_ROOT / ".modal_native_pkgs"
REMOTE_REPO = "/root/repo"
REMOTE_SITE_PACKAGES = "/usr/local/lib/python3.11/site-packages"
CACHE_MOUNT = "/cache"
RUN_MOUNT = "/runs"

VALIDATION_PRESET = os.environ.get("BDLM_COMPLETED_VALIDATE_PRESET", "").strip().lower()
RUN_VOLUME_NAME = os.environ.get(
    "BDLM_COMPLETED_VALIDATE_RUN_VOLUME",
    "bdlm-87m-corrected-dclm-50tp-20run-notimestep-20260618",
)
RESULT_ROOT = os.environ.get("BDLM_COMPLETED_VALIDATE_RESULT_ROOT", "validation/completed_full_suite_max256")
MAX_EXAMPLES = 256
EVAL_CONTEXT_TOKENS = 8192

BPB_DATASETS = ("c4_en", "paloma_c4_en")
MCQA_TASKS = (
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "winogrande",
    "mathqa",
    "aqua_rat",
    "bbh_boolean_expressions",
    "bbh_logical_deduction_three_objects",
    "bbh_date_understanding",
)

COMPLETED_CHECKPOINTS = {
    "full_diffumamba_h_lr5e-4": (
        "1x-full_diffumamba_h-seq8192-bs16-ga1-lr5em4-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h/step-19074.pt"
    ),
    "full_diffumamba_h_lr1e-3": (
        "1x-full_diffumamba_h-seq8192-bs16-ga1-lr1em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h/step-19074.pt"
    ),
    "full_diffumamba_h_lr2e-3": (
        "1x-full_diffumamba_h-seq8192-bs16-ga1-lr2em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h/step-19074.pt"
    ),
    "full_diffumamba_h_lr4e-3": (
        "1x-full_diffumamba_h-seq8192-bs16-ga1-lr4em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h/step-19074.pt"
    ),
    "full_diffumamba_h_lr8e-3": (
        "1x-full_diffumamba_h-seq8192-bs16-ga1-lr8em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h/step-19074.pt"
    ),
    "full_attention_lr5e-4": (
        "1x-full_attention-seq8192-bs16-ga1-lr5em4-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "full_attention_lr1e-3": (
        "1x-full_attention-seq8192-bs16-ga1-lr1em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "full_attention_lr2e-3": (
        "1x-full_attention-seq8192-bs16-ga1-lr2em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "full_attention_lr4e-3": (
        "1x-full_attention-seq8192-bs16-ga1-lr4em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "full_attention_lr8e-3": (
        "1x-full_attention-seq8192-bs16-ga1-lr8em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_attention_lr4e-3": (
        "1x-bdlm_attention-seq8192-bs16-ga1-lr4em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_attention_lr5e-4": (
        "1x-bdlm_attention-seq8192-bs16-ga1-lr5em4-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_attention_lr1e-3": (
        "1x-bdlm_attention-seq8192-bs16-ga1-lr1em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_attention_lr2e-3": (
        "1x-bdlm_attention-seq8192-bs16-ga1-lr2em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_attention_lr8e-3": (
        "1x-bdlm_attention-seq8192-bs16-ga1-lr8em3-np2-zero2-nockpt-notimestep-steps19074"
        "/ddit_attention/step-19074.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_lr5e-4": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs16-ga1-lr5em4-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h_partial_bwd/step-19074.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_lr1e-3": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs16-ga1-lr1em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h_partial_bwd/step-19074.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_lr2e-3": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs16-ga1-lr2em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h_partial_bwd/step-19074.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_lr4e-3": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs16-ga1-lr4em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h_partial_bwd/step-19074.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_lr8e-3": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs16-ga1-lr8em3-np2-zero2-nockpt-notimestep-steps19074"
        "/diffumamba_h_partial_bwd/step-19074.pt"
    ),
}

TIMESTEP_DDITNORM_4EM3_CHECKPOINTS = {
    "full_attention_timestep_lr4e-3": (
        "1x-full_attention-seq8192-bs8-ga1-lr4em3-np2-zero2-nockpt-steps38147"
        "/ddit_attention/step-38147.pt"
    ),
    "full_diffumamba_h_timestep_lr4e-3": (
        "1x-full_diffumamba_h-seq8192-bs8-ga1-lr4em3-np2-zero2-nockpt-steps38147"
        "/diffumamba_h/step-38147.pt"
    ),
    "bdlm_attention_timestep_lr4e-3": (
        "1x-bdlm_attention-seq8192-bs8-ga1-lr4em3-np2-zero2-nockpt-steps38147"
        "/ddit_attention/step-38147.pt"
    ),
    "bdlm_mamba2_h_partial_bwd_exact_timestep_lr4e-3": (
        "1x-bdlm_mamba2_h_partial_bwd_exact-seq8192-bs8-ga1-lr4em3-np2-zero2-nockpt-steps38147"
        "/diffumamba_h_partial_bwd/step-38147.pt"
    ),
}

if VALIDATION_PRESET in {"timestep_4em3_bs16", "dditnorm_timestep_4em3_bs16"}:
    COMPLETED_CHECKPOINTS = TIMESTEP_DDITNORM_4EM3_CHECKPOINTS
    if "BDLM_COMPLETED_VALIDATE_RUN_VOLUME" not in os.environ:
        RUN_VOLUME_NAME = "bdlm-87m-dditnorm-timestep-4em3-bs16-20260622"
    if "BDLM_COMPLETED_VALIDATE_RESULT_ROOT" not in os.environ:
        RESULT_ROOT = "validation/dditnorm_timestep_4em3_max256"


def _local_secret_dict() -> dict[str, str]:
    values: dict[str, str] = {}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        token_path = Path(os.path.expanduser("~/.cache/huggingface/token"))
        if token_path.exists():
            hf_token = token_path.read_text(encoding="utf-8").strip()
    if hf_token:
        values["HF_TOKEN"] = hf_token
        values["HUGGING_FACE_HUB_TOKEN"] = hf_token
        values["HF_HUB_DISABLE_XET"] = "1"
    wandb_key = os.environ.get("WANDB_API_KEY")
    if not wandb_key:
        try:
            auth = netrc.netrc(os.path.expanduser("~/.netrc")).authenticators("api.wandb.ai")
            if auth is not None:
                wandb_key = auth[2]
        except Exception:
            wandb_key = None
    if wandb_key:
        values["WANDB_API_KEY"] = wandb_key
    return values


secrets = _local_secret_dict()
app = modal.App(os.environ.get("BDLM_COMPLETED_VALIDATE_APP_NAME", "bdlm-87m-completed-dclm-full-validation"))
cache_volume = modal.Volume.from_name("bdlm-cache", create_if_missing=True)
run_volume = modal.Volume.from_name(RUN_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .run_commands(
        "python -m pip install --upgrade pip setuptools wheel packaging ninja numpy",
        "python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.9.1",
        "python -m pip install transformers==5.6.2 datasets==2.21.0 wandb==0.19.11 einops==0.8.1",
        env={"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.0"},
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": REMOTE_REPO,
            "BLOCK_DIFFUSION_DISABLE_FLA_IMPORT": "1",
            "BLOCK_DIFFUSION_DISABLE_FLA_COMPILE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_DISABLE_XET": "1",
            "HUGGINGFACE_HUB_CACHE": f"{CACHE_MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{CACHE_MOUNT}/hf/datasets",
            "TRANSFORMERS_CACHE": f"{CACHE_MOUNT}/hf/transformers",
            "TMPDIR": f"{CACHE_MOUNT}/tmp",
            "TRITON_CACHE_DIR": f"{CACHE_MOUNT}/triton",
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "8.0",
            "BDLM_EVAL_NELBO_BATCH_SIZE": "1",
            "BDLM_EVAL_NELBO_TIME_SAMPLES": "1",
            "BDLM_EVAL_NELBO_DOCUMENT_MODE": "packed_stream",
        }
    )
    .add_local_dir(NATIVE_PKGS, remote_path=REMOTE_SITE_PACKAGES, copy=True)
    .run_commands(
        "python -c \"import causal_conv1d, causal_conv1d_cuda, selective_scan_cuda, mamba_ssm; "
        "print('native mamba imports ok', mamba_ssm.__version__)\""
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path=REMOTE_REPO,
        ignore=[".git", ".modal_native_pkgs", "logs", "runs", "__pycache__", "*.pyc"],
    )
)


def _run_eval_command(cmd: list[str], out_path: Path, log_path: Path) -> dict[str, object]:
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            if "error" not in payload:
                print(json.dumps({"event": "eval_skip_existing", "out": str(out_path)}), flush=True)
                return payload
            print(json.dumps({"event": "eval_retry_existing_error", "out": str(out_path)}), flush=True)
        except json.JSONDecodeError:
            pass
    print(json.dumps({"event": "eval_start", "cmd": cmd, "out": str(out_path)}), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=REMOTE_REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"eval failed rc={proc.returncode}; see {log_path}\n{proc.stdout[-4000:]}")
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "eval_done", "out": str(out_path)}), flush=True)
    return payload


def _run_eval_or_error(cmd: list[str], out_path: Path, log_path: Path) -> dict[str, object]:
    try:
        return _run_eval_command(cmd, out_path, log_path)
    except Exception as exc:
        payload = {
            "error": type(exc).__name__,
            "message": str(exc),
            "cmd": cmd,
            "log_path": str(log_path),
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"event": "eval_error", "out": str(out_path), "error": str(exc)}), flush=True)
        return payload


def _mean_accuracy(results: dict[str, object]) -> float | None:
    values = [
        float(payload["accuracy"])
        for payload in results.values()
        if isinstance(payload, dict) and "accuracy" in payload and "error" not in payload
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _metric(payload: object, key: str) -> float | None:
    if not isinstance(payload, dict) or "error" in payload:
        return None
    value = payload.get(key)
    if value is None and isinstance(payload.get("results"), list) and payload["results"]:
        first_result = payload["results"][0]
        if isinstance(first_result, dict):
            value = first_result.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@app.function(
    gpu="A100-80GB",
    image=image,
    timeout=24 * 60 * 60,
    volumes={CACHE_MOUNT: cache_volume, RUN_MOUNT: run_volume},
    secrets=[modal.Secret.from_dict(secrets)] if secrets else [],
)
def validate_checkpoint(
    tag: str,
    checkpoint_relpath: str,
    *,
    max_examples: int = MAX_EXAMPLES,
    result_root: str = RESULT_ROOT,
) -> dict[str, object]:
    checkpoint = Path(RUN_MOUNT) / checkpoint_relpath
    if not checkpoint.exists():
        raise FileNotFoundError(str(checkpoint))
    out_dir = Path(RUN_MOUNT) / result_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoint.txt").write_text(str(checkpoint) + "\n", encoding="utf-8")

    results: dict[str, object] = {
        "tag": tag,
        "checkpoint": str(checkpoint),
        "result_root": result_root,
        "max_examples": max_examples,
        "eval_context_tokens": EVAL_CONTEXT_TOKENS,
        "bd3lm_ppl_semantics": "diffusion_nelbo, nelbo_time_samples=1, auto MDLM/BDLM objective",
    }

    ppl: dict[str, object] = {}
    for dataset in BPB_DATASETS:
        ppl[dataset] = _run_eval_or_error(
            [
                sys.executable,
                "-m",
                "block_diffusion_cuda.eval_bpb",
                "--checkpoint",
                str(checkpoint),
                "--dataset",
                dataset,
                "--max-examples",
                str(max_examples),
                "--device",
                "cuda",
                "--precision",
                "bf16",
                "--tokenizer",
                "gpt2",
                "--diffusion-score-mode",
                "diffusion_nelbo",
                "--nelbo-time-samples",
                "1",
                "--bd3lm-validation-objective",
                "auto",
                "--max-context-tokens",
                str(EVAL_CONTEXT_TOKENS),
            ],
            out_dir / f"ppl_{dataset}.json",
            out_dir / f"ppl_{dataset}.log",
        )
    results["ppl"] = ppl
    c4_payload = ppl.get("c4_en", {})
    paloma_payload = ppl.get("paloma_c4_en", {})
    results["c4_en_ppl"] = _metric(c4_payload, "official_style_val_ppl")
    results["paloma_c4_en_ppl"] = _metric(paloma_payload, "official_style_val_ppl")
    results["c4_en_bpb"] = _metric(c4_payload, "marin_bits_per_byte")
    results["paloma_c4_en_bpb"] = _metric(paloma_payload, "marin_bits_per_byte")
    results["c4_en_bpb_fixed"] = _metric(c4_payload, "marin_bits_per_byte_fixed")
    results["paloma_c4_en_bpb_fixed"] = _metric(paloma_payload, "marin_bits_per_byte_fixed")
    results["c4_en_masked_accuracy"] = _metric(c4_payload, "masked_accuracy")
    results["paloma_c4_en_masked_accuracy"] = _metric(paloma_payload, "masked_accuracy")

    mcqa: dict[str, object] = {}
    for task in MCQA_TASKS:
        mcqa[task] = _run_eval_or_error(
            [
                sys.executable,
                "-m",
                "block_diffusion_cuda.eval_mcqa",
                "--checkpoint",
                str(checkpoint),
                "--task",
                task,
                "--split",
                "validation",
                "--max-examples",
                str(max_examples),
                "--device",
                "cuda",
                "--precision",
                "bf16",
                "--batch-size",
                "1",
                "--tokenizer",
                "gpt2",
            ],
            out_dir / f"mcqa_{task}.json",
            out_dir / f"mcqa_{task}.log",
        )
    results["mcqa"] = mcqa
    results["mcqa_average"] = _mean_accuracy(mcqa)
    results["mcqa_num_success"] = sum(1 for payload in mcqa.values() if isinstance(payload, dict) and "accuracy" in payload)
    results["mcqa_num_error"] = sum(1 for payload in mcqa.values() if isinstance(payload, dict) and "error" in payload)

    (out_dir / "quality_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    run_volume.commit()
    return results


@app.local_entrypoint()
def main(tags: str = "", max_examples: int = MAX_EXAMPLES, sync: bool = False) -> None:
    selected_tags = [tag for tag in tags.replace(",", " ").split() if tag] or list(COMPLETED_CHECKPOINTS)
    calls = {}
    results = {}
    for tag in selected_tags:
        checkpoint_relpath = COMPLETED_CHECKPOINTS[tag]
        if sync:
            results[tag] = validate_checkpoint.remote(
                tag,
                checkpoint_relpath,
                max_examples=max_examples,
                result_root=RESULT_ROOT,
            )
        else:
            calls[tag] = validate_checkpoint.spawn(
                tag,
                checkpoint_relpath,
                max_examples=max_examples,
                result_root=RESULT_ROOT,
            )
    print(
        json.dumps(
            {
                "event": "submitted",
                "volume": RUN_VOLUME_NAME,
                "result_root": RESULT_ROOT,
                "max_examples": max_examples,
                "tags": selected_tags,
                "call_ids": {tag: call.object_id for tag, call in calls.items()},
                "sync": sync,
                "results": results,
            },
            indent=2,
        ),
        flush=True,
    )
