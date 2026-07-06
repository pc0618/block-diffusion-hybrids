from __future__ import annotations

import json
import netrc
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_PKGS = REPO_ROOT / ".modal_native_pkgs"
REMOTE_REPO = "/root/repo"
REMOTE_SITE_PACKAGES = "/usr/local/lib/python3.11/site-packages"
CACHE_MOUNT = "/cache"
RUN_MOUNT = "/runs"

GPU_TYPE = os.environ.get("BDLM_TIME_GPU", "A100-80GB")
NPROC_PER_NODE = int(os.environ.get("BDLM_TIME_NPROC_PER_NODE", "1"))
ZERO_STAGE = int(os.environ.get("BDLM_TIME_ZERO_STAGE", "0"))
MODAL_GPU_REQUEST = GPU_TYPE
if NPROC_PER_NODE > 1 and ":" not in GPU_TYPE:
    MODAL_GPU_REQUEST = f"{GPU_TYPE}:{NPROC_PER_NODE}"
TORCH_CUDA_ARCH_LIST = os.environ.get(
    "BDLM_TIME_TORCH_CUDA_ARCH_LIST",
    "8.0" if "A100" in GPU_TYPE else "9.0",
)
DEFAULT_NATIVE_BACKEND = "source-sm90" if GPU_TYPE.upper().startswith(("H100", "H200", "B200", "B300")) else "source-sm80"
NATIVE_BACKEND = os.environ.get("BDLM_TIME_NATIVE_BACKEND", DEFAULT_NATIVE_BACKEND)
NATIVE_BUILD_JOBS = os.environ.get("BDLM_TIME_NATIVE_BUILD_JOBS", "8")
NATIVE_SOURCE_SMS = {"80", "90"}
NATIVE_SOURCE_SM = NATIVE_BACKEND.removeprefix("source-sm") if NATIVE_BACKEND.startswith("source-sm") else ""
RUN_VOLUME_NAME = os.environ.get("BDLM_TIME_VOLUME", "bdlm-87m-baseline-time-estimates")
TRAIN_SEQ_LEN = int(os.environ.get("BDLM_TIME_TRAIN_SEQ_LEN", "8192"))
DEFAULT_ROPE_MAX_SEQ_LEN = 262_144
BDLM_ATTENTION_BLOCK_SIZE = int(
    os.environ.get("BDLM_TIME_ATTENTION_BLOCK_SIZE", os.environ.get("BDLM_TIME_BLOCK_SIZE", "256"))
)
BDLM_MAMBA_BLOCK_SIZE = int(
    os.environ.get("BDLM_TIME_MAMBA_BLOCK_SIZE", os.environ.get("BDLM_TIME_BLOCK_SIZE", "256"))
)
DIFFUSION_STEPS = int(os.environ.get("BDLM_TIME_DIFFUSION_STEPS", "16"))
TRAINING_OBJECTIVE = os.environ.get("BDLM_TIME_TRAINING_OBJECTIVE", "masked_ce").strip()
BD3LM_SAMPLING_EPS = float(os.environ.get("BDLM_TIME_BD3LM_SAMPLING_EPS", "1e-3"))
USE_TIMESTEP_CONDITIONING = os.environ.get("BDLM_TIME_USE_TIMESTEP_CONDITIONING", "1").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
ADALN_SHIFT_CAP = float(os.environ.get("BDLM_TIME_ADALN_SHIFT_CAP", "0"))
ADALN_SCALE_CAP = float(os.environ.get("BDLM_TIME_ADALN_SCALE_CAP", "0"))
ADALN_GATE_CAP = float(os.environ.get("BDLM_TIME_ADALN_GATE_CAP", "0"))
EFFECTIVE_BATCH = int(os.environ.get("BDLM_TIME_EFFECTIVE_BATCH", "16"))
GRAD_ACCUM_OVERRIDE = os.environ.get("BDLM_TIME_GRAD_ACCUM_OVERRIDE", "").strip()
STEPS_DEFAULT = int(os.environ.get("BDLM_TIME_STEPS", "6"))
WARMUP_STEPS = int(os.environ.get("BDLM_TIME_WARMUP_STEPS", "2"))
TARGET_TOKENS = int(os.environ.get("BDLM_TIME_TARGET_TOKENS", str(2_500_000_000)))
DATASET = os.environ.get("BDLM_TIME_DATASET", "toy")
DEFAULT_HF_DATASET = "mlfoundations/dclm-baseline-1.0-parquet" if DATASET == "dclm" else "HuggingFaceFW/fineweb-edu"
DEFAULT_HF_DATASET_CONFIG = "" if DATASET == "dclm" else "sample-10BT"
HF_DATASET = os.environ.get("BDLM_TIME_HF_DATASET", DEFAULT_HF_DATASET)
HF_DATASET_CONFIG = os.environ.get("BDLM_TIME_HF_DATASET_CONFIG", DEFAULT_HF_DATASET_CONFIG)
HF_SPLIT = os.environ.get("BDLM_TIME_HF_SPLIT", "train")
HF_TEXT_FIELD = os.environ.get("BDLM_TIME_HF_TEXT_FIELD", "text")
TOY_SIZE = int(os.environ.get("BDLM_TIME_TOY_SIZE", "512"))
STREAMING = os.environ.get("BDLM_TIME_STREAMING", "1").lower() not in {"0", "false", "no", "off"}
MODEL_MAX_SEQ_LEN = int(os.environ.get("BDLM_TIME_MAX_SEQ_LEN", str(DEFAULT_ROPE_MAX_SEQ_LEN)))
# Keep Modal training loads single-process by default. Multi-worker streaming
# workers can hit multiprocessing socket limitations on the current runtime.
NUM_WORKERS = int(os.environ.get("BDLM_TIME_NUM_WORKERS", "0"))
FUSED_ADAMW = os.environ.get("BDLM_TIME_FUSED_ADAMW", "1").lower() not in {"0", "false", "no", "off"}
# The 87M BDLM Mamba sweep defaults to the memory-safe packed all-block
# implementation: build one packed prefix-cache object for every all-block row
# and consume it directly in the denoiser. Activation checkpointing remains
# available as an explicit memory fallback, but the default is the faster
# no-checkpoint path validated by the 4x A100 smokes.
DEFAULT_ACTIVATION_CHECKPOINTING = os.environ.get(
    "BDLM_TIME_ACTIVATION_CHECKPOINTING",
    "0",
).lower() not in {"0", "false", "no", "off"}
DEFAULT_DIRECT_PACKED_ALL_BLOCK_PREFIX = os.environ.get(
    "BDLM_TIME_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX",
    "0",
).lower() in {"0", "false", "no", "off"}
SAVE_EVERY = int(os.environ.get("BDLM_TIME_SAVE_EVERY", "500"))
EVAL_EVERY = int(os.environ.get("BDLM_TIME_EVAL_EVERY", "0"))
VOLUME_COMMIT_EVERY_SECONDS = float(os.environ.get("BDLM_TIME_VOLUME_COMMIT_EVERY_SECONDS", "300"))
TRAIN_LR_WARMUP_STEPS = int(os.environ.get("BDLM_TIME_TRAIN_LR_WARMUP_STEPS", "2000"))
WANDB_MODE = os.environ.get("BDLM_TIME_WANDB_MODE", os.environ.get("WANDB_MODE", "online"))
WANDB_ENTITY = os.environ.get("BDLM_TIME_WANDB_ENTITY", os.environ.get("WANDB_ENTITY", "marin-community"))
WANDB_DETERMINISTIC_RUN_ID = os.environ.get(
    "BDLM_TIME_WANDB_DETERMINISTIC_RUN_ID",
    os.environ.get("BDLM_WANDB_DETERMINISTIC_RUN_ID", "1"),
)
STARTUP_JITTER_MAX_SECONDS = float(os.environ.get("BDLM_TIME_STARTUP_JITTER_MAX_SECONDS", "90"))
TRANSIENT_RETRY_ATTEMPTS = int(os.environ.get("BDLM_TIME_TRANSIENT_RETRY_ATTEMPTS", "3"))
TRANSIENT_RETRY_BASE_SLEEP_SECONDS = float(os.environ.get("BDLM_TIME_TRANSIENT_RETRY_BASE_SLEEP_SECONDS", "180"))
FUNCTION_TIMEOUT_SECONDS = min(
    int(os.environ.get("BDLM_TIME_FUNCTION_TIMEOUT_SECONDS", str(24 * 60 * 60))),
    24 * 60 * 60,
)
BS_CANDIDATES = tuple(
    int(value)
    for value in os.environ.get("BDLM_TIME_BS_CANDIDATES", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16").replace(",", " ").split()
    if value
)
BS_SELECTION = os.environ.get("BDLM_TIME_BS_SELECTION", "auto").strip().lower()
BS_FASTEST_MAX_STEPS = int(os.environ.get("BDLM_TIME_BS_FASTEST_MAX_STEPS", "50"))
BS_CEILING_SWEEP = os.environ.get("BDLM_TIME_BS_CEILING_SWEEP", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DEFAULT_LRS = tuple(
    value
    for value in os.environ.get("BDLM_TIME_LRS", "5e-4 1e-3 2e-3 4e-3 8e-3").replace(",", " ").split()
    if value
)
DEFAULT_WANDB_PROJECT = (
    "175m-dllm-runs" if "175m" in RUN_VOLUME_NAME.lower() else "block-diffusion-87m-baseline-time-estimates"
)
WANDB_PROJECT = os.environ.get("BDLM_TIME_WANDB_PROJECT", DEFAULT_WANDB_PROJECT)
RUN_NAME_SUFFIX = os.environ.get("BDLM_TIME_RUN_NAME_SUFFIX", "").strip()


def _optional_name_suffix() -> str:
    if not RUN_NAME_SUFFIX:
        return ""
    return RUN_NAME_SUFFIX if RUN_NAME_SUFFIX.startswith("-") else f"-{RUN_NAME_SUFFIX}"

TRAINING_OPTIMIZATION_ENV = {
    # Keep whole-model torch.compile off in the command line, but allow the
    # local fused FlexAttention wrapper and fixed-shape hybrid kernels to use
    # their established compiled paths.
    "BLOCK_DIFFUSION_MAMBA_BACKEND": "mamba2",
    "BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA": "1",
    "BLOCK_DIFFUSION_LOG_MAMBA_BACKEND": os.environ.get("BLOCK_DIFFUSION_LOG_MAMBA_BACKEND", "0"),
    "BLOCK_DIFFUSION_DISABLE_FLA_IMPORT": os.environ.get("BLOCK_DIFFUSION_DISABLE_FLA_IMPORT", "1"),
    "BLOCK_DIFFUSION_DISABLE_FLA_COMPILE": os.environ.get("BDLM_TIME_DISABLE_FLA_COMPILE", "1"),
    "BLOCK_DIFFUSION_DISABLE_COMPILED_FLEX_ATTENTION": os.environ.get(
        "BDLM_TIME_DISABLE_COMPILED_FLEX_ATTENTION",
        "0",
    ),
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION": os.environ.get(
        "BDLM_TIME_COMPILE_MAMBA_BLOCK_CONTINUATION",
        "0",
    ),
    "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS": os.environ.get(
        "BDLM_TIME_COMPILE_MAMBA_BLOCK_CUDAGRAPHS",
        "0",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPHS",
        "0",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_WARMUP_ITERS": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_WARMUP_ITERS",
        "1",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_TARGETS": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_TARGETS",
        "layers",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_DISABLE_AUTOCAST_DURING_CAPTURE": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_DISABLE_AUTOCAST_DURING_CAPTURE",
        "1",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_STRICT": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_STRICT",
        "0",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_UNSAFE_TARGETS": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_UNSAFE_TARGETS",
        "lm_head",
    ),
    "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_ALLOW_UNSAFE": os.environ.get(
        "BDLM_TIME_TRAIN_PARTIAL_CUDAGRAPH_ALLOW_UNSAFE",
        "0",
    ),
    "BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE": "0",
    "BLOCK_DIFFUSION_ENABLE_EXACT_PACKED_MAMBA_LITE_ALL_BLOCK": "1",
    "BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY": "1",
    "BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS": os.environ.get("BDLM_TIME_LM_HEAD_CHUNK_ROWS", "512"),
    "BLOCK_DIFFUSION_USE_TILED_LINEAR_CE": os.environ.get("BDLM_TIME_USE_TILED_LINEAR_CE", "1"),
    "BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK": os.environ.get(
        "BDLM_TIME_TILED_CE_TOKEN_BLOCK",
        os.environ.get("BLOCK_DIFFUSION_TILED_CE_TOKEN_BLOCK", "1024"),
    ),
    "BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK": os.environ.get(
        "BDLM_TIME_TILED_CE_VOCAB_BLOCK",
        os.environ.get("BLOCK_DIFFUSION_TILED_CE_VOCAB_BLOCK", "8192"),
    ),
    "BLOCK_DIFFUSION_HYBRID_ATTENTION_QUERY_CHUNK_TOKENS": os.environ.get(
        "BDLM_TIME_ATTENTION_QUERY_CHUNK_TOKENS",
        "1024",
    ),
    "BLOCK_DIFFUSION_ATTENTION_PACKED_BATCH_CHUNK": os.environ.get(
        "BDLM_TIME_ATTENTION_PACKED_BATCH_CHUNK",
        "64",
    ),
    "BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK": os.environ.get(
        "BDLM_TIME_BASELINE_ALL_BLOCK_ROW_CHUNK",
        os.environ.get("BLOCK_DIFFUSION_BASELINE_ALL_BLOCK_ROW_CHUNK", "64"),
    ),
    "BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK": os.environ.get(
        "BDLM_TIME_BASELINE_FULL_SEQUENCE_ROW_CHUNK",
        os.environ.get("BLOCK_DIFFUSION_BASELINE_FULL_SEQUENCE_ROW_CHUNK", "auto"),
    ),
    "BLOCK_DIFFUSION_HYBRID_ATTENTION_PACKED_BATCH_CHUNK": os.environ.get(
        "BDLM_TIME_ATTENTION_PACKED_BATCH_CHUNK",
        "64",
    ),
    "BLOCK_DIFFUSION_PACKED_BACKWARD_BLOCK_CHUNK": os.environ.get(
        "BDLM_TIME_PACKED_BACKWARD_BLOCK_CHUNK",
        "32",
    ),
    "BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK": os.environ.get(
        "BDLM_TIME_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK",
        os.environ.get("BDLM_TIME_PACKED_BACKWARD_BLOCK_CHUNK", "32"),
    ),
    "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX": os.environ.get(
        "BDLM_TIME_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX",
        "0",
    ),
    "BLOCK_DIFFUSION_MAMBA_PACKED_BATCH_CHUNK": os.environ.get(
        "BDLM_TIME_MAMBA_PACKED_BATCH_CHUNK",
        "0",
    ),
    "BLOCK_DIFFUSION_MAMBA_PREFILL_CHUNK_TOKENS": os.environ.get(
        "BDLM_TIME_MAMBA_PREFILL_CHUNK_TOKENS",
        "0",
    ),
    "BLOCK_DIFFUSION_MAMBA_BOUNDARY_SCAN_CHUNK_SIZE": os.environ.get(
        "BDLM_TIME_MAMBA_BOUNDARY_SCAN_CHUNK_SIZE",
        "0",
    ),
    "BLOCK_DIFFUSION_FULL_SCAN_MAMBA_BOUNDARY_GROUP_BLOCKS": os.environ.get(
        "BDLM_TIME_FULL_SCAN_MAMBA_BOUNDARY_GROUP_BLOCKS",
        "64",
    ),
    "BLOCK_DIFFUSION_FULL_BIDIR_ALL_BLOCK_CHUNK_SIZE": os.environ.get(
        "BDLM_TIME_FULL_BIDIR_ALL_BLOCK_CHUNK_SIZE",
        "8",
    ),
    "BLOCK_DIFFUSION_FULL_BIDIR_ALL_BLOCK_CHUNK_BLOCKS": os.environ.get(
        "BDLM_TIME_FULL_BIDIR_ALL_BLOCK_CHUNK_BLOCKS",
        "2",
    ),
    "BLOCK_DIFFUSION_ENABLE_TF32": "1",
    "BLOCK_DIFFUSION_FLOAT32_MATMUL_PRECISION": "high",
    "BLOCK_DIFFUSION_CUDNN_BENCHMARK": "1",
    # ZeRO-2 overlap can trip DeepSpeed's gradient partition epilogue when our
    # all-block objective performs multiple streamed backward calls per optimizer
    # step. Keep it off for this launcher unless explicitly re-enabled.
    "BLOCK_DIFFUSION_DEEPSPEED_OVERLAP_COMM": os.environ.get("BDLM_TIME_DEEPSPEED_OVERLAP_COMM", "0"),
    # DeepSpeed 0.18.x can also leave ZeRO-2 contiguous-gradient partition
    # buffers unset for these streamed/large-accumulation runs, causing
    # independent_gradient_partition_epilogue to crash with NoneType iteration.
    "BLOCK_DIFFUSION_DEEPSPEED_CONTIGUOUS_GRADIENTS": os.environ.get(
        "BDLM_TIME_DEEPSPEED_CONTIGUOUS_GRADIENTS",
        "0",
    ),
    "BLOCK_DIFFUSION_ANCHOR_ALL_TRAINABLE_PARAMS": os.environ.get(
        "BDLM_TIME_ANCHOR_ALL_TRAINABLE_PARAMS",
        "0",
    ),
}


def _runtime_training_optimization_env() -> dict[str, str]:
    return {key: os.environ.get(key, value) for key, value in TRAINING_OPTIMIZATION_ENV.items()}


def _truthy_env_value(value: str) -> bool:
    return value.lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class ScaleSpec:
    key: str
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
    lr: str = "7.5e-4"


MAMBA_CHUNK_SIZE_OVERRIDE = int(os.environ.get("BDLM_TIME_MAMBA_CHUNK_SIZE", "0") or "0")


def _mamba_chunk_size(default: int) -> int:
    return MAMBA_CHUNK_SIZE_OVERRIDE if MAMBA_CHUNK_SIZE_OVERRIDE > 0 else default


SCALES = {
    "1x": ScaleSpec("1x", d_model=448, n_heads=8, n_layers=12, mamba_d_state=64, mamba_chunk_size=_mamba_chunk_size(128)),
    "2x": ScaleSpec("2x", d_model=640, n_heads=10, n_layers=16, mamba_d_state=96, mamba_chunk_size=_mamba_chunk_size(128)),
    # 4x is the even-head 350M geometry used by the paper-facing A100 runs.
    # Keep Mamba chunk size at 128 to match the latest throughput
    # probes; smaller chunks create more saved boundary state and can turn a
    # passing smoke into a production OOM.
    # 8x keeps 64-dim heads and lands in the requested 700M class.
    "4x": ScaleSpec("4x", d_model=896, n_heads=14, n_layers=18, mamba_d_state=128, mamba_chunk_size=_mamba_chunk_size(128)),
    "8x": ScaleSpec("8x", d_model=1152, n_heads=18, n_layers=24, mamba_d_state=128, mamba_chunk_size=_mamba_chunk_size(128)),
}

# The shared 4x geometry is an attention-clean 350M preset, but the Mamba
# partial-backward row has extra recurrent/state projections and lands near
# 400M with d_model=896. Keep the public scale selector as "4x" while using a
# row-specific 350M-class geometry for this architecture.
ROW_SCALE_OVERRIDES = {
    ("4x", "bdlm_mamba2_h"): ScaleSpec(
        "4x-mamba350",
        d_model=832,
        n_heads=16,
        n_layers=18,
        mamba_d_state=128,
        mamba_chunk_size=_mamba_chunk_size(128),
    ),
}


def _scale_for_row(scale_key: str, row: "RowSpec") -> ScaleSpec:
    return ROW_SCALE_OVERRIDES.get((scale_key, row.key), SCALES[scale_key])

ROWS = {
    "full_attention": RowSpec(
        "full_attention",
        "Full-sequence DDiT attention",
        "ddit_attention",
        "full_sequence",
    ),
    "full_diffumamba_h": RowSpec(
        "full_diffumamba_h",
        "Full-sequence DiffuMamba-H",
        "diffumamba_h",
        "full_sequence",
    ),
    "bdlm_attention": RowSpec(
        "bdlm_attention",
        "BDLM DDiT attention",
        "ddit_attention",
        "bdlm",
    ),
    "bdlm_mamba2_h": RowSpec(
        "bdlm_mamba2_h",
        "BDLM Mamba2-H",
        "diffumamba_h_partial_bwd",
        "bdlm",
    ),
}

# Aliases only: this keeps `rows=all` from duplicating canonical rows while
# making the fully bidirectional BDLM Mamba control explicit in run commands.
ROW_ALIASES = {
    "full_ddit_attention": "full_attention",
    "bdlm_ddit_attention": "bdlm_attention",
    "full_diffumamba_h_full_bidir": "full_diffumamba_h",
    "bdlm_mamba2_h_partial_bwd_exact": "bdlm_mamba2_h",
    "bdlm_mamba2_h_gradient_cache": "bdlm_mamba2_h",
}

ACTIVE_ROW_KEYS = list(ROWS)


def _row_lineage(row: RowSpec) -> dict[str, object]:
    if row.mode == "full_sequence":
        lineage = "external_full_sequence_training_baseline"
    elif row.key == "bdlm_attention":
        lineage = "bdlm_training_baseline"
    elif row.key == "bdlm_mamba2_h":
        lineage = "ours_partial_bwd_exact_cache_training_candidate"
    else:
        lineage = "training_candidate"

    return {
        "lineage": lineage,
        "official_reference_objective": "mdlm" if row.mode == "full_sequence" else "bdlm",
        "official_reference_objective_semantics": (
            "MDLM/full-sequence diffusion objective: the full validation/training sequence is one diffusion block."
            if row.mode == "full_sequence"
            else "BDLM/block diffusion objective: all current-block denoising rows use clean-prefix/noisy-current-block semantics."
        ),
        "official_reference_codebase_semantics": (
            "When BDLM_TIME_TRAINING_OBJECTIVE=bd3lm, this launcher uses the upstream BD3LM/MDLM "
            "log-linear continuous-time objective semantics inside block_diffusion_cuda.train while "
            "retaining this repo's Mamba, packed-cache, and chunked-loss implementations."
        ),
        "uses_exact_cacheable_block_diffusion_architecture": row.variant
        in {
            "diffumamba_h_partial_bwd",
        },
        "uses_packed_all_block_training": row.mode == "bdlm"
        and row.variant == "diffumamba_h_partial_bwd",
        "uses_vectorized_all_block_training": row.mode == "bdlm"
        and row.variant
        in {
            "ddit_attention",
            "diffumamba_h",
            "diffumamba_h_partial_bwd",
        },
        "uses_partial_backward_exact_cache": row.variant == "diffumamba_h_partial_bwd",
        "uses_block_latent_reuse_objective_or_head": False,
        "uses_optimized_chunked_cached_mamba_continuation": row.variant == "diffumamba_h_partial_bwd",
    }


TRAINING_CUDA_GRAPH_FEASIBILITY = {
    key: {
        "supported": False,
        "experimental_partial_targets_available": key
        in {
            "full_attention",
            "full_diffumamba_h",
            "bdlm_attention",
            "bdlm_mamba2_h",
        },
        "reason": (
            "Whole-training-step CUDA graph capture is still unsupported. "
            "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS=1 exposes experimental partial "
            "training-backward capture targets selected by BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_TARGETS "
            "(layers, lm_head), but Modal A100 smokes on the current PyTorch/CUDA stack "
            "fail with cudaErrorStreamCaptureImplicit even for lm_head captures. "
            "Known-unsafe targets are skipped unless BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPH_ALLOW_UNSAFE=1. "
            "Keep explicit training CUDA graphs disabled for production sweeps. "
            "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS only controls TorchInductor cudagraphs "
            "inside the local compiled Mamba continuation helper."
        ),
    }
    for key in ROWS
}


def _local_secret_dict() -> dict[str, str]:
    values: dict[str, str] = {}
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
        values["WANDB_ENTITY"] = WANDB_ENTITY

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        token_path = Path(os.path.expanduser("~/.cache/huggingface/token"))
        if token_path.exists():
            hf_token = token_path.read_text(encoding="utf-8").strip()
    if hf_token:
        values["HF_TOKEN"] = hf_token
        values["HUGGING_FACE_HUB_TOKEN"] = hf_token
    return values


secrets = _local_secret_dict()
app = modal.App(os.environ.get("BDLM_TIME_APP_NAME", "bdlm-87m-baseline-time-estimates"))
cache_volume = modal.Volume.from_name("bdlm-cache", create_if_missing=True)
run_volume = modal.Volume.from_name(RUN_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "curl")
    .run_commands(
        "python -m pip install --upgrade pip setuptools wheel packaging ninja numpy",
        "python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.9.1",
        "python -m pip install transformers==5.6.2 datasets==4.8.4 wandb==0.19.11 einops==0.8.1 zstandard==0.23.0",
        env={"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST},
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": REMOTE_REPO,
            "WANDB_MODE": WANDB_MODE,
            "WANDB_ENTITY": WANDB_ENTITY,
            "BDLM_TIME_GPU": GPU_TYPE,
            "BDLM_TIME_NPROC_PER_NODE": str(NPROC_PER_NODE),
            "BDLM_TIME_ZERO_STAGE": str(ZERO_STAGE),
            "BDLM_TIME_TRAIN_SEQ_LEN": str(TRAIN_SEQ_LEN),
            "BDLM_TIME_BLOCK_SIZE": str(BDLM_MAMBA_BLOCK_SIZE),
            "BDLM_TIME_ATTENTION_BLOCK_SIZE": str(BDLM_ATTENTION_BLOCK_SIZE),
            "BDLM_TIME_MAMBA_BLOCK_SIZE": str(BDLM_MAMBA_BLOCK_SIZE),
            "BDLM_TIME_DIFFUSION_STEPS": str(DIFFUSION_STEPS),
            "BDLM_TIME_TRAINING_OBJECTIVE": TRAINING_OBJECTIVE,
            "BDLM_TIME_BD3LM_SAMPLING_EPS": str(BD3LM_SAMPLING_EPS),
            "BDLM_TIME_USE_TIMESTEP_CONDITIONING": "1" if USE_TIMESTEP_CONDITIONING else "0",
            "BDLM_TIME_ADALN_SHIFT_CAP": str(ADALN_SHIFT_CAP),
            "BDLM_TIME_ADALN_SCALE_CAP": str(ADALN_SCALE_CAP),
            "BDLM_TIME_ADALN_GATE_CAP": str(ADALN_GATE_CAP),
            "BDLM_TIME_EFFECTIVE_BATCH": str(EFFECTIVE_BATCH),
            "BDLM_TIME_GRAD_ACCUM_OVERRIDE": GRAD_ACCUM_OVERRIDE,
            "BDLM_TIME_WARMUP_STEPS": str(WARMUP_STEPS),
            "BDLM_TIME_DATASET": DATASET,
            "BDLM_TIME_HF_DATASET": HF_DATASET,
            "BDLM_TIME_HF_DATASET_CONFIG": HF_DATASET_CONFIG,
            "BDLM_TIME_HF_SPLIT": HF_SPLIT,
            "BDLM_TIME_HF_TEXT_FIELD": HF_TEXT_FIELD,
            "BDLM_TIME_STREAMING": "1" if STREAMING else "0",
            "BDLM_TIME_MAX_SEQ_LEN": str(MODEL_MAX_SEQ_LEN),
            "BDLM_TIME_NUM_WORKERS": str(NUM_WORKERS),
            "BDLM_TIME_FUSED_ADAMW": "1" if FUSED_ADAMW else "0",
            "BDLM_TIME_BS_CANDIDATES": " ".join(str(value) for value in BS_CANDIDATES),
            "BDLM_TIME_BS_SELECTION": BS_SELECTION,
            "BDLM_TIME_BS_FASTEST_MAX_STEPS": str(BS_FASTEST_MAX_STEPS),
            "BDLM_TIME_SAVE_EVERY": str(SAVE_EVERY),
            "BDLM_TIME_EVAL_EVERY": str(EVAL_EVERY),
            "BDLM_TIME_TRAIN_LR_WARMUP_STEPS": str(TRAIN_LR_WARMUP_STEPS),
            "BDLM_TIME_WANDB_PROJECT": WANDB_PROJECT,
            "BDLM_TIME_WANDB_MODE": WANDB_MODE,
            "BDLM_TIME_WANDB_ENTITY": WANDB_ENTITY,
            "BDLM_TIME_WANDB_DETERMINISTIC_RUN_ID": WANDB_DETERMINISTIC_RUN_ID,
            "BDLM_WANDB_RUN_ID": os.environ.get("BDLM_WANDB_RUN_ID", ""),
            "WANDB_RUN_ID": os.environ.get("WANDB_RUN_ID")
            or os.environ.get("BDLM_WANDB_RUN_ID", ""),
            "BDLM_STARTUP_DEBUG": os.environ.get("BDLM_STARTUP_DEBUG", ""),
            "BDLM_TIME_STARTUP_JITTER_MAX_SECONDS": str(STARTUP_JITTER_MAX_SECONDS),
            "BDLM_TIME_TRANSIENT_RETRY_ATTEMPTS": str(TRANSIENT_RETRY_ATTEMPTS),
            "BDLM_TIME_TRANSIENT_RETRY_BASE_SLEEP_SECONDS": str(TRANSIENT_RETRY_BASE_SLEEP_SECONDS),
            "BDLM_TIME_COMPILE_MAMBA_BLOCK_CONTINUATION": TRAINING_OPTIMIZATION_ENV[
                "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION"
            ],
            "BDLM_TIME_COMPILE_MAMBA_BLOCK_CUDAGRAPHS": TRAINING_OPTIMIZATION_ENV[
                "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS"
            ],
            **TRAINING_OPTIMIZATION_ENV,
            "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST,
            "CUDA_HOME": "/usr/local/cuda",
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_DISABLE_XET": "1",
            "HUGGINGFACE_HUB_CACHE": f"{CACHE_MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{CACHE_MOUNT}/hf/datasets",
            "TRANSFORMERS_CACHE": f"{CACHE_MOUNT}/hf/transformers",
            "WANDB_DIR": f"{CACHE_MOUNT}/wandb",
            "BDLM_WANDB_FILE_STREAM_TRANSMIT_INTERVAL": os.environ.get(
                "BDLM_WANDB_FILE_STREAM_TRANSMIT_INTERVAL",
                "30",
            ),
            "TMPDIR": f"{CACHE_MOUNT}/tmp",
            "TRITON_CACHE_DIR": f"{CACHE_MOUNT}/triton",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

if ZERO_STAGE:
    image = image.run_commands(
        "DS_BUILD_OPS=0 python -m pip install deepspeed==0.18.2",
        env={"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST, "DS_BUILD_OPS": "0"},
    )

if NATIVE_BACKEND == "local":
    if not NATIVE_PKGS.exists():
        raise FileNotFoundError(
            f"{NATIVE_PKGS} does not exist; unset BDLM_TIME_NATIVE_BACKEND or use source-sm80/source-sm90"
        )
    image = image.add_local_dir(NATIVE_PKGS, remote_path=REMOTE_SITE_PACKAGES, copy=True)
elif NATIVE_BACKEND.startswith("source-sm") and NATIVE_SOURCE_SM in NATIVE_SOURCE_SMS:
    image = image.run_commands(
        "python -m pip install pybind11",
        f"rm -rf /tmp/causal-sm{NATIVE_SOURCE_SM} && mkdir -p /tmp/causal-sm{NATIVE_SOURCE_SM} && "
        "curl -L https://files.pythonhosted.org/packages/63/15/ec51d77a2df03ee93410f8ee97fceeb7181da213813c51243e9dd6d7e144/causal_conv1d-1.6.1.tar.gz "
        f"-o /tmp/causal-sm{NATIVE_SOURCE_SM}/causal_conv1d.tgz && "
        f"tar -xzf /tmp/causal-sm{NATIVE_SOURCE_SM}/causal_conv1d.tgz -C /tmp/causal-sm{NATIVE_SOURCE_SM} && "
        f"python -c \"from pathlib import Path; p=Path('/tmp/causal-sm{NATIVE_SOURCE_SM}/causal_conv1d-1.6.1/setup.py'); "
        "t=p.read_text(); s=t.index('        if bare_metal_version <= Version(\\\"12.9\\\"):', t.index('    else:', t.index('if not SKIP_CUDA_BUILD:'))); "
        f"e=t.index('    # HACK:', s); t=t[:s]+'        cc_flag.extend([\\\"-gencode\\\", \\\"arch=compute_{NATIVE_SOURCE_SM},code=sm_{NATIVE_SOURCE_SM}\\\"])\\\\n\\\\n'+t[e:]; "
        "t=t.replace('                    \\\"--ptxas-options=-v\\\",\\\\n', ''); p.write_text(t)\" && "
        f"cd /tmp/causal-sm{NATIVE_SOURCE_SM}/causal_conv1d-1.6.1 && "
        "CAUSAL_CONV1D_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_CXX11_ABI=TRUE python -m pip install --no-build-isolation --no-cache-dir .",
        f"rm -rf /tmp/mamba-sm{NATIVE_SOURCE_SM} && mkdir -p /tmp/mamba-sm{NATIVE_SOURCE_SM} && "
        "curl -L https://files.pythonhosted.org/packages/34/67/ec89aa703da194a813e35d2ea2de8f74a7ce6991a120a29f3a0c5e30d4b9/mamba_ssm-2.3.1.tar.gz "
        f"-o /tmp/mamba-sm{NATIVE_SOURCE_SM}/mamba_ssm.tgz && "
        f"tar -xzf /tmp/mamba-sm{NATIVE_SOURCE_SM}/mamba_ssm.tgz -C /tmp/mamba-sm{NATIVE_SOURCE_SM} && "
        f"python -c \"from pathlib import Path; p=Path('/tmp/mamba-sm{NATIVE_SOURCE_SM}/mamba_ssm-2.3.1/setup.py'); "
        "t=p.read_text(); s=t.index('        if bare_metal_version <= Version(\\\"12.9\\\"):', t.index('    else:', t.index('if not SKIP_CUDA_BUILD:'))); "
        f"e=t.index('    # HACK:', s); t=t[:s]+'        cc_flag.extend([\\\"-gencode\\\", \\\"arch=compute_{NATIVE_SOURCE_SM},code=sm_{NATIVE_SOURCE_SM}\\\"])\\\\n\\\\n'+t[e:]; "
        "t=t.replace('                    \\\"--ptxas-options=-v\\\",\\\\n', ''); p.write_text(t)\" && "
        f"cd /tmp/mamba-sm{NATIVE_SOURCE_SM}/mamba_ssm-2.3.1 && "
        "MAMBA_FORCE_BUILD=TRUE MAMBA_FORCE_CXX11_ABI=TRUE python -m pip install --no-build-isolation --no-cache-dir .",
        "python -c \"from pathlib import Path; p=Path('/usr/local/lib/python3.11/site-packages/mamba_ssm/modules/mamba2.py'); t=p.read_text(); old='            xBC.transpose(1, 2),\\n'; new='            xBC.transpose(1, 2).contiguous(),\\n'; p.write_text(t.replace(old, new, 1)); print(f'patched {p}')\"",
        env={
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST,
            "CC": "gcc",
            "CXX": "g++",
            "MAX_JOBS": NATIVE_BUILD_JOBS,
            "CMAKE_BUILD_PARALLEL_LEVEL": NATIVE_BUILD_JOBS,
            "CAUSAL_CONV1D_FORCE_BUILD": "TRUE",
            "CAUSAL_CONV1D_FORCE_CXX11_ABI": "TRUE",
            "MAMBA_FORCE_BUILD": "TRUE",
            "MAMBA_FORCE_CXX11_ABI": "TRUE",
            "TMPDIR": "/tmp",
        },
    )
else:
    raise ValueError(f"unknown BDLM_TIME_NATIVE_BACKEND={NATIVE_BACKEND!r}")

image = (
    image.run_commands(
        "python -c \"import causal_conv1d, causal_conv1d_cuda, selective_scan_cuda, mamba_ssm; "
        "from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined; "
        "print('native mamba2 imports ok', mamba_ssm.__version__)\""
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path=REMOTE_REPO,
        ignore=[".git", ".modal_native_pkgs", ".DS_Store", "logs", "runs", "wandb", "__pycache__", "*.pyc"],
    )
)


def _parse_keys(value: str, choices: dict[str, object], aliases: dict[str, str] | None = None) -> list[str]:
    if value.strip().lower() in {"", "all"}:
        if choices is ROWS:
            return list(ACTIVE_ROW_KEYS)
        return list(choices)
    aliases = aliases or {}
    requested = [item.strip() for item in value.replace(",", " ").split() if item.strip()]
    keys = [aliases.get(item, item) for item in requested]
    missing = sorted(set(keys).difference(choices))
    if missing:
        raise ValueError(f"unknown key(s): {missing}")
    deduped: list[str] = []
    for key in keys:
        if key not in deduped:
            deduped.append(key)
    return deduped


def _parse_lrs(value: str) -> list[str | None]:
    if not value.strip():
        return list(DEFAULT_LRS) or [None]
    lrs = [item.strip() for item in value.replace(",", " ").split() if item.strip()]
    if not lrs:
        return [None]
    return lrs


def _lr_for_name(lr: str | None, row: RowSpec) -> str:
    return (lr or row.lr).replace(".", "p").replace("+", "").replace("-", "m")


def _aux_weight_for_name(weight: float) -> str:
    return f"{weight:g}".replace(".", "p").replace("+", "").replace("-", "m")


def _parse_aux_weights(value: str) -> list[float]:
    if not value.strip():
        return [0.0]
    return [float(item) for item in value.replace(",", " ").split() if item.strip()]


def _grad_accum(batch_size: int) -> int:
    if BS_CEILING_SWEEP:
        return int(GRAD_ACCUM_OVERRIDE or "1")
    if GRAD_ACCUM_OVERRIDE:
        value = int(GRAD_ACCUM_OVERRIDE)
        if value <= 0:
            raise ValueError("BDLM_TIME_GRAD_ACCUM_OVERRIDE must be positive")
        return value
    denominator = NPROC_PER_NODE * batch_size
    if EFFECTIVE_BATCH % denominator:
        raise ValueError(
            f"nproc_per_node={NPROC_PER_NODE} * batch size {batch_size} does not divide "
            f"effective batch {EFFECTIVE_BATCH}"
        )
    return EFFECTIVE_BATCH // denominator


def _valid_bs_candidates() -> tuple[int, ...]:
    if BS_CEILING_SWEEP:
        return tuple(batch_size for batch_size in BS_CANDIDATES if batch_size > 0)
    if GRAD_ACCUM_OVERRIDE:
        return tuple(batch_size for batch_size in BS_CANDIDATES if batch_size > 0)
    return tuple(batch_size for batch_size in BS_CANDIDATES if EFFECTIVE_BATCH % (NPROC_PER_NODE * batch_size) == 0)


def _resolve_bs_selection_policy(steps: int) -> str:
    if BS_SELECTION in {"first", "first_success", "first-success"}:
        return "first_success"
    if BS_SELECTION in {"fastest", "throughput", "autotune"}:
        return "fastest"
    if BS_SELECTION != "auto":
        raise ValueError(
            "BDLM_TIME_BS_SELECTION must be auto, first_success, or fastest; "
            f"got {BS_SELECTION!r}"
        )
    return "fastest" if steps <= BS_FASTEST_MAX_STEPS else "first_success"


def _attempt_throughput_score(result: dict[str, object]) -> float:
    throughput = result.get("throughput")
    if not isinstance(throughput, dict):
        return float("-inf")
    value = throughput.get("mean_step_effective_tokens_per_second")
    if value is None:
        value = throughput.get("mean_effective_tokens_per_second")
    if value is None:
        return float("-inf")
    return float(value)


def _row_block_size(row: RowSpec) -> int:
    if row.mode == "full_sequence":
        return TRAIN_SEQ_LEN
    block_size = (
        BDLM_ATTENTION_BLOCK_SIZE
        if row.variant == "ddit_attention"
        else BDLM_MAMBA_BLOCK_SIZE
    )
    if TRAIN_SEQ_LEN % block_size != 0:
        raise ValueError(
            f"BDLM_TIME_TRAIN_SEQ_LEN={TRAIN_SEQ_LEN} must be divisible by "
            f"block_size={block_size} for row={row.key}"
        )
    return block_size


def _effective_batch_for_candidate(batch_size: int | None = None) -> int:
    if batch_size is not None and (GRAD_ACCUM_OVERRIDE or BS_CEILING_SWEEP):
        return NPROC_PER_NODE * batch_size * _grad_accum(batch_size)
    return EFFECTIVE_BATCH


def _tokens_per_step(batch_size: int | None = None) -> int:
    return _effective_batch_for_candidate(batch_size) * TRAIN_SEQ_LEN


def _actual_train_tokens(steps: int, batch_size: int | None = None) -> int:
    return steps * _tokens_per_step(batch_size)


def _resolve_steps(steps: int, target_tokens: int, token_rounding: str) -> tuple[int, int]:
    if steps > 0:
        return steps, _actual_train_tokens(steps)
    tokens_per_step = _tokens_per_step()
    quotient, remainder = divmod(target_tokens, tokens_per_step)
    if token_rounding == "exact":
        if remainder:
            raise ValueError(
                f"target_tokens={target_tokens} is not divisible by tokens_per_step={tokens_per_step}; "
                "choose a divisible budget or use --token-rounding nearest|floor|ceil"
            )
        resolved_steps = quotient
    elif token_rounding == "floor":
        resolved_steps = quotient
    elif token_rounding == "ceil":
        resolved_steps = quotient + (1 if remainder else 0)
    elif token_rounding == "nearest":
        resolved_steps = quotient + (1 if remainder >= tokens_per_step / 2 else 0)
    else:
        raise ValueError(f"unknown token_rounding={token_rounding!r}")
    resolved_steps = max(1, resolved_steps)
    return resolved_steps, _actual_train_tokens(resolved_steps)


def _token_plan(steps: int, target_tokens: int, token_rounding: str) -> dict[str, int | str]:
    resolved_steps, actual_train_tokens = _resolve_steps(steps, target_tokens, token_rounding)
    return {
        "requested_steps": steps,
        "resolved_steps": resolved_steps,
        "token_rounding": token_rounding,
        "train_seq_len": TRAIN_SEQ_LEN,
        "effective_batch": EFFECTIVE_BATCH,
        "tokens_per_step": _tokens_per_step(),
        "target_tokens": target_tokens,
        "actual_train_tokens": actual_train_tokens,
        "target_token_difference": actual_train_tokens - target_tokens,
    }


def _step_logs(stdout: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in stdout.splitlines():
        if not line.startswith('{"step"'):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _mean(values: list[float]) -> float | None:
    return None if not values else sum(values) / len(values)


def _throughput(logs: list[dict[str, object]], *, target_tokens: int) -> dict[str, object]:
    measured = [row for row in logs if int(row.get("step", -1)) >= WARMUP_STEPS]
    if not measured:
        measured = logs[-1:]
    eff_values = [float(row["effective_tokens_per_second"]) for row in measured if row.get("effective_tokens_per_second")]
    micro_values = [float(row["microbatch_tokens_per_second"]) for row in measured if row.get("microbatch_tokens_per_second")]
    eff_mfu_values = [float(row["effective_estimated_mfu"]) for row in measured if row.get("effective_estimated_mfu")]
    micro_mfu_values = [float(row["microbatch_estimated_mfu"]) for row in measured if row.get("microbatch_estimated_mfu")]
    flops_per_token_values = [
        float(row["estimated_flops_per_token"]) for row in measured if row.get("estimated_flops_per_token")
    ]
    elapsed_by_step: dict[int, float] = {}
    processed_by_step: dict[int, float] = {}
    for row in logs:
        try:
            step = int(row["step"])
            processed = float(row["effective_tokens_processed"])
        except (KeyError, TypeError, ValueError):
            continue
        elapsed = row.get("elapsed_seconds")
        if elapsed is None and row.get("effective_tokens_per_second"):
            tps = float(row["effective_tokens_per_second"])
            if tps > 0:
                elapsed = processed / tps
        if elapsed is None:
            continue
        elapsed_by_step[step] = float(elapsed)
        processed_by_step[step] = processed
    measured_steps = {int(row.get("step", -1)) for row in measured}
    step_eff_values: list[float] = []
    for step in sorted(measured_steps):
        prev_step = step - 1
        if step not in elapsed_by_step or prev_step not in elapsed_by_step:
            continue
        interval_elapsed = elapsed_by_step[step] - elapsed_by_step[prev_step]
        interval_tokens = processed_by_step[step] - processed_by_step[prev_step]
        if interval_elapsed > 0 and interval_tokens > 0:
            step_eff_values.append(interval_tokens / interval_elapsed)
    eff_tps = _mean(eff_values)
    step_eff_tps = _mean(step_eff_values)
    return {
        "warmup_steps": WARMUP_STEPS,
        "measured_steps": len(measured),
        "mean_effective_tokens_per_second": eff_tps,
        "mean_step_effective_tokens_per_second": step_eff_tps,
        "last_step_effective_tokens_per_second": None if not step_eff_values else step_eff_values[-1],
        "mean_microbatch_tokens_per_second": _mean(micro_values),
        "mean_effective_estimated_mfu": _mean(eff_mfu_values),
        "mean_microbatch_estimated_mfu": _mean(micro_mfu_values),
        "mean_estimated_flops_per_token": _mean(flops_per_token_values),
        "target_tokens": target_tokens,
        "estimated_hours_for_target_tokens": None if not eff_tps else target_tokens / eff_tps / 3600.0,
        "peak_cuda_allocated_gb": max(
            (float(row["peak_cuda_allocated_gb"]) for row in logs if row.get("peak_cuda_allocated_gb") is not None),
            default=None,
        ),
        "peak_cuda_reserved_gb": max(
            (float(row["peak_cuda_reserved_gb"]) for row in logs if row.get("peak_cuda_reserved_gb") is not None),
            default=None,
        ),
    }


def _command(
    row: RowSpec,
    scale: ScaleSpec,
    batch_size: int,
    steps: int,
    activation_checkpointing: bool,
    *,
    lr: str | None = None,
) -> list[str]:
    block_size = _row_block_size(row)
    window_blocks = 1 if row.mode == "full_sequence" else TRAIN_SEQ_LEN // block_size
    train_lr = lr or row.lr
    if NPROC_PER_NODE > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(NPROC_PER_NODE),
            "-m",
            "block_diffusion_cuda.train",
        ]
    else:
        cmd = [sys.executable, "-m", "block_diffusion_cuda.train"]
    cmd.extend(
        [
        "--variant",
        row.variant,
        "--dataset",
        DATASET,
        "--tokenizer",
        "gpt2",
        "--device",
        "cuda",
        "--precision",
        "bf16",
        "--no-compile",
        "--ddp" if NPROC_PER_NODE > 1 else "--no-ddp",
        "--zero-stage",
        str(ZERO_STAGE),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(_grad_accum(batch_size)),
        "--steps",
        str(steps),
        "--block-size",
        str(block_size),
        "--window-blocks",
        str(window_blocks),
        "--train-seq-len",
        str(TRAIN_SEQ_LEN),
        "--max-seq-len-override",
        str(MODEL_MAX_SEQ_LEN),
        "--diffusion-steps",
        str(DIFFUSION_STEPS),
        "--training-objective",
        TRAINING_OBJECTIVE,
        "--bd3lm-sampling-eps",
        str(BD3LM_SAMPLING_EPS),
        "--use-timestep-conditioning" if USE_TIMESTEP_CONDITIONING else "--no-use-timestep-conditioning",
        "--adaln-shift-cap",
        str(ADALN_SHIFT_CAP),
        "--adaln-scale-cap",
        str(ADALN_SCALE_CAP),
        "--adaln-gate-cap",
        str(ADALN_GATE_CAP),
        "--position-encoding",
        "rope",
        "--rope-theta",
        "10000.0",
        "--d-model",
        str(scale.d_model),
        "--n-heads",
        str(scale.n_heads),
        "--n-layers",
        str(scale.n_layers),
        "--mlp-ratio",
        "4.0",
        "--mamba-d-state",
        str(scale.mamba_d_state),
        "--mamba-d-conv",
        "4",
        "--mamba-expand",
        "2",
        "--mamba-chunk-size",
        str(scale.mamba_chunk_size),
        "--lr",
        train_lr,
        "--min-lr",
        "1e-6",
        "--weight-decay",
        "0.1",
        "--warmup-steps",
        str(TRAIN_LR_WARMUP_STEPS),
        "--grad-clip",
        "1.0",
        "--num-workers",
        str(NUM_WORKERS),
        "--log-every",
        "1",
        "--eval-every",
        str(EVAL_EVERY),
        "--save-every",
        str(SAVE_EVERY),
        "--check-finite",
        "--wandb-project",
        WANDB_PROJECT,
        ]
    )
    cmd.append("--fused-adamw" if FUSED_ADAMW else "--no-fused-adamw")
    if DATASET == "toy":
        cmd.extend(["--toy-size", str(TOY_SIZE)])
    if DATASET in {"hf", "fineweb", "fineweb_edu", "dclm"}:
        cmd.extend(["--hf-dataset", HF_DATASET])
        if HF_DATASET_CONFIG:
            cmd.extend(["--hf-dataset-config", HF_DATASET_CONFIG])
        cmd.extend(
            [
                "--hf-split",
                HF_SPLIT,
                "--hf-text-field",
                HF_TEXT_FIELD,
            ]
        )
    cmd.append("--streaming" if STREAMING else "--no-streaming")
    if activation_checkpointing:
        cmd.extend(["--activation-checkpointing", "--activation-checkpoint-every", "1"])
    else:
        cmd.append("--no-activation-checkpointing")
    if row.mode == "bdlm":
        cmd.extend(["--all-block-objective", "--hybrid-all-block-prefix-cache-training-v0"])
        if row.variant == "ddit_attention":
            cmd.append("--baseline-all-block-timestep-conditioning")
    return cmd


def _latest_resume_checkpoint(out_dir: Path, variant: str) -> tuple[Path | None, int]:
    ckpt_dir = out_dir / variant
    best_path: Path | None = None
    best_step = 0
    for path in ckpt_dir.glob("step-*.pt"):
        try:
            step = int(path.stem.removeprefix("step-"))
        except ValueError:
            continue
        if step > best_step:
            best_step = step
            best_path = path
    return best_path, best_step


def _commit_visible_checkpoints(
    out_dir: Path,
    variant: str,
    *,
    last_committed_step: int,
    last_commit_time: float,
    force: bool = False,
) -> tuple[int, float]:
    checkpoint_path, checkpoint_step = _latest_resume_checkpoint(out_dir, variant)
    now = time.time()
    should_commit = checkpoint_step > last_committed_step
    should_commit = should_commit or (force and checkpoint_step > 0)
    should_commit = should_commit or (
        VOLUME_COMMIT_EVERY_SECONDS > 0.0
        and now - last_commit_time >= VOLUME_COMMIT_EVERY_SECONDS
    )
    if not should_commit:
        return last_committed_step, last_commit_time
    run_volume.commit()
    committed_step = max(last_committed_step, checkpoint_step)
    print(
        json.dumps(
            {
                "event": "volume_committed",
                "path": str(out_dir),
                "variant": variant,
                "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
                "checkpoint_step": checkpoint_step,
            }
        ),
        flush=True,
    )
    return committed_step, now


def _assert_attempt_token_invariants(
    result: dict[str, object],
    *,
    expected_steps: int,
    expected_train_tokens: int,
    expected_effective_batch: int | None = None,
    expected_tokens_per_step: int | None = None,
) -> None:
    if expected_effective_batch is None:
        expected_effective_batch = EFFECTIVE_BATCH
    if expected_tokens_per_step is None:
        expected_tokens_per_step = expected_effective_batch * TRAIN_SEQ_LEN
    fields = {
        "steps": expected_steps,
        "effective_batch": expected_effective_batch,
        "train_seq_len": TRAIN_SEQ_LEN,
        "tokens_per_step": expected_tokens_per_step,
        "actual_train_tokens": expected_train_tokens,
    }
    mismatches = {
        key: {"expected": expected, "actual": result.get(key)}
        for key, expected in fields.items()
        if result.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"token accounting invariant failed for {result.get('row_key')}: {mismatches}")


def _stable_jitter_seconds(*parts: object, max_seconds: float) -> float:
    if max_seconds <= 0:
        return 0.0
    text = "|".join(str(part) for part in parts)
    checksum = sum((idx + 1) * byte for idx, byte in enumerate(text.encode("utf-8")))
    return float(checksum % max(1, int(max_seconds) + 1))


def _is_transient_startup_failure(result: dict[str, object]) -> bool:
    if result.get("ok"):
        return False
    tail = str(result.get("tail", ""))
    transient_needles = (
        "429 Too Many Requests",
        "rate limit",
        "Retry after",
        "failed to upsert bucket",
        "wandb.errors.errors.CommError",
        "Internal Server Error",
        "502 Bad Gateway",
        "503 Service Unavailable",
        "504 Gateway Timeout",
        "ReadTimeout",
        "ConnectionError",
        "Connection reset",
        "Temporary failure in name resolution",
    )
    return any(needle in tail for needle in transient_needles)


def _run_attempt(
    row: RowSpec,
    scale: ScaleSpec,
    *,
    batch_size: int,
    steps: int,
    activation_checkpointing: bool,
    lr: str | None,
    target_tokens: int,
) -> dict[str, object]:
    lr_tag = _lr_for_name(lr, row)
    run_name = (
        f"{scale.key}-{row.key}-seq{TRAIN_SEQ_LEN}-bs{batch_size}-ga{_grad_accum(batch_size)}"
        f"-lr{lr_tag}"
    )
    if NPROC_PER_NODE > 1 or ZERO_STAGE > 0:
        run_name += f"-np{NPROC_PER_NODE}-zero{ZERO_STAGE}"
    if not activation_checkpointing:
        run_name += "-nockpt"
    if not USE_TIMESTEP_CONDITIONING:
        run_name += "-notimestep"
    elif ADALN_SHIFT_CAP > 0.0 or ADALN_SCALE_CAP > 0.0 or ADALN_GATE_CAP > 0.0:
        run_name += (
            f"-boundedadaln-s{_aux_weight_for_name(ADALN_SHIFT_CAP)}"
            f"-c{_aux_weight_for_name(ADALN_SCALE_CAP)}"
            f"-g{_aux_weight_for_name(ADALN_GATE_CAP)}"
        )
    run_name += f"-steps{steps}"
    run_name += _optional_name_suffix()
    out_dir = Path(RUN_MOUNT) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(CACHE_MOUNT, "tmp").mkdir(parents=True, exist_ok=True)
    Path(CACHE_MOUNT, "triton").mkdir(parents=True, exist_ok=True)
    cmd = _command(
        row,
        scale,
        batch_size,
        steps,
        activation_checkpointing,
        lr=lr,
    )
    resume_checkpoint, resume_step = _latest_resume_checkpoint(out_dir, row.variant)
    if resume_checkpoint is not None and resume_step <= steps:
        cmd.extend(["--resume-checkpoint", str(resume_checkpoint)])
    cmd.extend(["--wandb-run-name", run_name, "--out-dir", str(out_dir)])
    block_size = _row_block_size(row)
    window_blocks = 1 if row.mode == "full_sequence" else TRAIN_SEQ_LEN // block_size
    log_path = out_dir / "train.log"
    stdout_parts: list[str] = []
    last_committed_step = resume_step
    last_commit_time = time.time()
    log_mode = "a" if resume_checkpoint is not None else "w"
    with log_path.open(log_mode, encoding="utf-8") as log_file:
        if resume_checkpoint is not None:
            log_file.write(
                json.dumps(
                    {
                        "event": "resume_log_append",
                        "resume_checkpoint": str(resume_checkpoint),
                        "resume_step": resume_step,
                    }
                )
                + "\n"
            )
        log_file.write(json.dumps({"event": "command", "cmd": cmd}) + "\n")
        proc_env = {
            **os.environ,
            "WANDB_MODE": WANDB_MODE,
            "WANDB_ENTITY": WANDB_ENTITY,
            "WANDB_RESUME": "allow",
            "BDLM_WANDB_DETERMINISTIC_RUN_ID": WANDB_DETERMINISTIC_RUN_ID,
            "BLOCK_DIFFUSION_ALLOW_MODEL_ONLY_RESUME_ON_OPTIMIZER_FAILURE": os.environ.get(
                "BLOCK_DIFFUSION_ALLOW_MODEL_ONLY_RESUME_ON_OPTIMIZER_FAILURE",
                "0",
            ),
        }
        proc = subprocess.Popen(
            cmd,
            cwd=REMOTE_REPO,
            env=proc_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            stdout_parts.append(line)
            log_file.write(line)
            log_file.flush()
            print(f"[{scale.key} {row.key} bs={batch_size}] {line}", end="", flush=True)
            checkpoint_event = False
            try:
                record = json.loads(line)
                checkpoint_event = record.get("event") == "checkpoint_saved"
            except json.JSONDecodeError:
                checkpoint_event = False
            last_committed_step, last_commit_time = _commit_visible_checkpoints(
                out_dir,
                row.variant,
                last_committed_step=last_committed_step,
                last_commit_time=last_commit_time,
                force=checkpoint_event,
            )
        returncode = proc.wait()
    last_committed_step, last_commit_time = _commit_visible_checkpoints(
        out_dir,
        row.variant,
        last_committed_step=last_committed_step,
        last_commit_time=last_commit_time,
        force=True,
    )
    stdout = "".join(stdout_parts)
    logs = _step_logs(stdout)
    runtime_optimization_env = _runtime_training_optimization_env()
    result = {
        "ok": returncode == 0,
        "returncode": returncode,
        "scale": scale.key,
        "row_key": row.key,
        "label": row.label,
        "variant": row.variant,
        "mode": row.mode,
        **_row_lineage(row),
        "train_seq_len": TRAIN_SEQ_LEN,
        "block_size": block_size,
        "window_blocks": window_blocks,
        "batch_size": batch_size,
        "grad_accum": _grad_accum(batch_size),
        "effective_batch": _effective_batch_for_candidate(batch_size),
        "steps": steps,
        "diffusion_steps": DIFFUSION_STEPS,
        "training_objective": TRAINING_OBJECTIVE,
        "bd3lm_sampling_eps": BD3LM_SAMPLING_EPS,
        "use_timestep_conditioning": USE_TIMESTEP_CONDITIONING,
        "lr": lr or row.lr,
        "tokens_per_step": _tokens_per_step(batch_size),
        "actual_train_tokens": _actual_train_tokens(steps, batch_size),
        "target_tokens": target_tokens,
        "target_token_difference": _actual_train_tokens(steps, batch_size) - target_tokens,
        "activation_checkpointing": activation_checkpointing,
        "direct_packed_all_block_prefix": runtime_optimization_env[
            "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX"
        ].lower()
        in {"0", "false", "no", "off"},
        "auto_resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
        "auto_resume_step": resume_step,
        "training_optimization_env": runtime_optimization_env,
        "compile_policy": {
            "whole_model_torch_compile": False,
            "local_mamba_block_continuation_torch_compile": runtime_optimization_env[
                "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION"
            ],
            "local_mamba_block_continuation_torchinductor_cudagraphs": runtime_optimization_env[
                "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS"
            ],
            "layer_level_training_partial_cuda_graphs": runtime_optimization_env[
                "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"
            ],
            "full_training_step_cuda_graph": False,
        },
        "save_every": SAVE_EVERY,
        "eval_every": EVAL_EVERY,
        "wandb_mode": WANDB_MODE,
        "wandb_project": WANDB_PROJECT,
        "wandb_deterministic_run_id": WANDB_DETERMINISTIC_RUN_ID,
        "model": {
            "d_model": scale.d_model,
            "n_heads": scale.n_heads,
            "n_layers": scale.n_layers,
            "mamba_d_state": scale.mamba_d_state,
            "mamba_chunk_size": scale.mamba_chunk_size,
        },
        "throughput": _throughput(logs, target_tokens=target_tokens),
        "last_log": logs[-1] if logs else None,
        "log_path": str(log_path),
        "tail": stdout[-4000:],
    }
    _assert_attempt_token_invariants(
        result,
        expected_steps=steps,
        expected_train_tokens=_actual_train_tokens(steps, batch_size),
        expected_effective_batch=_effective_batch_for_candidate(batch_size),
        expected_tokens_per_step=_tokens_per_step(batch_size),
    )
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    run_volume.commit()
    return result


@app.function(
    gpu=MODAL_GPU_REQUEST,
    image=image,
    timeout=FUNCTION_TIMEOUT_SECONDS,
    volumes={CACHE_MOUNT: cache_volume, RUN_MOUNT: run_volume},
    secrets=[modal.Secret.from_dict(secrets)] if secrets else [],
)
def run_timing_row(
    scale_key: str,
    row_key: str,
    *,
    lr: str | None = None,
    steps: int = STEPS_DEFAULT,
    target_tokens: int = TARGET_TOKENS,
    activation_checkpointing: bool = DEFAULT_ACTIVATION_CHECKPOINTING,
) -> dict[str, object]:
    row = ROWS[row_key]
    scale = _scale_for_row(scale_key, row)
    startup_jitter = _stable_jitter_seconds(
        scale_key,
        row_key,
        lr or row.lr,
        max_seconds=STARTUP_JITTER_MAX_SECONDS,
    )
    if startup_jitter > 0:
        print(
            json.dumps(
                {
                    "event": "startup_jitter",
                    "seconds": startup_jitter,
                    "row_key": row_key,
                    "lr": lr or row.lr,
                }
            ),
            flush=True,
        )
        time.sleep(startup_jitter)
    attempts = []
    selected = None
    selection_policy = _resolve_bs_selection_policy(steps)
    for batch_size in _valid_bs_candidates():
        for retry_idx in range(max(1, TRANSIENT_RETRY_ATTEMPTS + 1)):
            result = _run_attempt(
                row,
                scale,
                batch_size=batch_size,
                steps=steps,
                activation_checkpointing=activation_checkpointing,
                lr=lr,
                target_tokens=target_tokens,
            )
            result["transient_retry_index"] = retry_idx
            attempts.append(result)
            _assert_attempt_token_invariants(
                result,
                expected_steps=steps,
                expected_train_tokens=_actual_train_tokens(steps, batch_size),
                expected_effective_batch=_effective_batch_for_candidate(batch_size),
                expected_tokens_per_step=_tokens_per_step(batch_size),
            )
            print(json.dumps({"event": "attempt_done", **result}, default=str), flush=True)
            if result["ok"]:
                if selected is None:
                    selected = result
                elif selection_policy == "fastest" and _attempt_throughput_score(result) > _attempt_throughput_score(selected):
                    selected = result
                break
            if not _is_transient_startup_failure(result) or retry_idx >= TRANSIENT_RETRY_ATTEMPTS:
                break
            sleep_seconds = TRANSIENT_RETRY_BASE_SLEEP_SECONDS * (2**retry_idx)
            sleep_seconds += _stable_jitter_seconds(
                scale_key,
                row_key,
                lr or row.lr,
                retry_idx,
                max_seconds=max(0.0, STARTUP_JITTER_MAX_SECONDS),
            )
            print(
                json.dumps(
                    {
                        "event": "transient_attempt_retry_scheduled",
                        "row_key": row_key,
                        "lr": lr or row.lr,
                        "batch_size": batch_size,
                        "retry_index": retry_idx + 1,
                        "sleep_seconds": sleep_seconds,
                    }
                ),
                flush=True,
            )
            time.sleep(sleep_seconds)
        if selected is not None and selection_policy == "first_success":
            break
    payload = {
        "scale": scale_key,
        "effective_scale": scale.key,
        "row_key": row_key,
        "lr": lr or row.lr,
        "steps": steps,
        "bs_selection_policy": selection_policy,
        "bs_candidates": _valid_bs_candidates(),
        "tokens_per_step": _tokens_per_step(selected["batch_size"]) if selected else None,
        "actual_train_tokens": _actual_train_tokens(steps, selected["batch_size"]) if selected else None,
        "target_tokens": target_tokens,
        "target_token_difference": (
            _actual_train_tokens(steps, selected["batch_size"]) - target_tokens if selected else None
        ),
        "model_d_model": scale.d_model,
        "model_n_heads": scale.n_heads,
        "model_n_layers": scale.n_layers,
        "model_mamba_d_state": scale.mamba_d_state,
        "model_mamba_chunk_size": scale.mamba_chunk_size,
        "selected": selected,
        "attempts": attempts,
    }
    out_dir = Path(RUN_MOUNT) / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_name = f"{scale_key}-{row_key}-lr{_lr_for_name(lr, row)}"
    summary_name += _optional_name_suffix()
    (out_dir / f"{summary_name}.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    run_volume.commit()
    return payload


@app.function(
    image=image,
    cpu=1,
    memory=4096,
    timeout=min(86_400, FUNCTION_TIMEOUT_SECONDS + 3600),
    volumes={"/cache": cache_volume, RUN_MOUNT: run_volume},
    secrets=[modal.Secret.from_dict(secrets)] if secrets else [],
)
def run_timing_suite(
    scale_keys: list[str],
    row_keys: list[str],
    lr_values: list[str | None],
    steps: int,
    target_tokens: int,
    activation_checkpointing: bool,
) -> dict[str, object]:
    calls = {
        f"{scale_key}:{row_key}:lr{_lr_for_name(lr, ROWS[row_key])}": run_timing_row.spawn(
            scale_key,
            row_key,
            lr=lr,
            steps=steps,
            target_tokens=target_tokens,
            activation_checkpointing=activation_checkpointing,
        )
        for scale_key in scale_keys
        for row_key in row_keys
        for lr in lr_values
    }
    call_ids = {key: getattr(call, "object_id", None) for key, call in calls.items()}
    print(json.dumps({"event": "suite_submitted", "calls": call_ids}, sort_keys=True), flush=True)
    results = {}
    for key, call in calls.items():
        print(json.dumps({"event": "suite_waiting", "key": key, "call_id": getattr(call, "object_id", None)}), flush=True)
        try:
            results[key] = call.get()
        except Exception as exc:  # pragma: no cover - Modal boundary
            results[key] = {"ok": False, "status": "exception", "error": repr(exc)}
        print(json.dumps({"event": "suite_result", "key": key, "result": results[key]}, default=str), flush=True)
    return {"calls": call_ids, "results": results}


def _planned_runs(
    scale_keys: list[str],
    row_keys: list[str],
    lrs: list[str | None],
    steps: int,
    activation_checkpointing: bool,
    target_tokens: int,
) -> list[dict[str, object]]:
    planned: list[dict[str, object]] = []
    for scale_key in scale_keys:
        for row_key in row_keys:
            row = ROWS[row_key]
            scale = _scale_for_row(scale_key, row)
            for lr in lrs:
                candidate_batch_size = _valid_bs_candidates()[0]
                command = _command(
                    row,
                    scale,
                    candidate_batch_size,
                    steps,
                    activation_checkpointing,
                    lr=lr,
                )
                command[0] = "/usr/local/bin/python"
                planned.append(
                    {
                        "scale": scale_key,
                        "effective_scale": scale.key,
                        "row": row_key,
                        "label": row.label,
                        "variant": row.variant,
                        "mode": row.mode,
                        **_row_lineage(row),
                        "lr": lr or row.lr,
                        "candidate_batch_size": candidate_batch_size,
                        "candidate_grad_accum": _grad_accum(candidate_batch_size),
                        "bs_selection_policy": _resolve_bs_selection_policy(steps),
                        "bs_candidates": _valid_bs_candidates(),
                        "steps": steps,
                        "use_timestep_conditioning": USE_TIMESTEP_CONDITIONING,
                        "tokens_per_step": _tokens_per_step(candidate_batch_size),
                        "actual_train_tokens": _actual_train_tokens(steps, candidate_batch_size),
                        "target_tokens": target_tokens,
                        "target_token_difference": _actual_train_tokens(steps, candidate_batch_size)
                        - target_tokens,
                        "train_seq_len": TRAIN_SEQ_LEN,
                        "model_max_seq_len": MODEL_MAX_SEQ_LEN,
                        "model_d_model": scale.d_model,
                        "model_n_heads": scale.n_heads,
                        "model_n_layers": scale.n_layers,
                        "model_mamba_d_state": scale.mamba_d_state,
                        "model_mamba_chunk_size": scale.mamba_chunk_size,
                        "effective_batch": _effective_batch_for_candidate(candidate_batch_size),
                        "activation_checkpointing": activation_checkpointing,
                        "direct_packed_all_block_prefix": DEFAULT_DIRECT_PACKED_ALL_BLOCK_PREFIX,
                        "save_every": SAVE_EVERY,
                        "eval_every": EVAL_EVERY,
                        "wandb_mode": WANDB_MODE,
                        "wandb_project": WANDB_PROJECT,
                        "wandb_deterministic_run_id": WANDB_DETERMINISTIC_RUN_ID,
                        "command": command,
                    }
                )
    return planned


def _assert_planned_token_invariants(
    planned: list[dict[str, object]],
    *,
    expected_steps: int,
    expected_train_tokens: int,
) -> None:
    if GRAD_ACCUM_OVERRIDE:
        return
    mismatches = []
    for item in planned:
        for key, expected in (
            ("steps", expected_steps),
            ("effective_batch", EFFECTIVE_BATCH),
            ("train_seq_len", TRAIN_SEQ_LEN),
            ("tokens_per_step", _tokens_per_step()),
            ("actual_train_tokens", expected_train_tokens),
        ):
            if item.get(key) != expected:
                mismatches.append(
                    {
                        "scale": item.get("scale"),
                        "row": item.get("row"),
                        "lr": item.get("lr"),
                        "field": key,
                        "expected": expected,
                        "actual": item.get(key),
                    }
                )
    if mismatches:
        raise RuntimeError(f"planned token accounting invariant failed: {mismatches}")


@app.local_entrypoint()
def main(
    submit: bool = False,
    wait: bool = False,
    scales: str = "1x,4x,8x",
    rows: str = "all",
    lrs: str = "",
    steps: int = STEPS_DEFAULT,
    target_tokens: int = TARGET_TOKENS,
    token_rounding: str = "ceil",
    activation_checkpointing: bool = DEFAULT_ACTIVATION_CHECKPOINTING,
) -> None:
    scale_keys = _parse_keys(scales, SCALES)
    row_keys = _parse_keys(rows, ROWS, ROW_ALIASES)
    lr_values = _parse_lrs(lrs)
    token_plan = _token_plan(steps, target_tokens, token_rounding)
    resolved_steps = int(token_plan["resolved_steps"])
    actual_train_tokens = int(token_plan["actual_train_tokens"])
    planned = _planned_runs(
        scale_keys,
        row_keys,
        lr_values,
        resolved_steps,
        activation_checkpointing,
        target_tokens,
    )
    _assert_planned_token_invariants(
        planned,
        expected_steps=resolved_steps,
        expected_train_tokens=actual_train_tokens,
    )
    if submit and WANDB_MODE.lower() not in {"disabled", "offline", "dryrun"} and "WANDB_API_KEY" not in secrets:
        raise RuntimeError("WANDB_MODE is enabled but no WANDB_API_KEY is available locally for the Modal secret")
    if not submit:
        print(
            json.dumps(
                {
                    "event": "noop",
                    "message": "pass --submit to launch timing rows",
                    "gpu": GPU_TYPE,
                    "scales": scale_keys,
                    "rows": row_keys,
                    "lrs": lr_values,
                    **token_plan,
                    "dataset": DATASET,
                    "hf_dataset": HF_DATASET if DATASET in {"hf", "fineweb", "fineweb_edu", "dclm"} else None,
                    "hf_dataset_config": HF_DATASET_CONFIG if DATASET in {"hf", "fineweb", "fineweb_edu", "dclm"} else None,
                    "streaming": STREAMING,
                    "model_max_seq_len": MODEL_MAX_SEQ_LEN,
                    "diffusion_steps": DIFFUSION_STEPS,
                    "training_objective": TRAINING_OBJECTIVE,
                    "bd3lm_sampling_eps": BD3LM_SAMPLING_EPS,
                    "use_timestep_conditioning": USE_TIMESTEP_CONDITIONING,
                    "bs_candidates": BS_CANDIDATES,
                    "valid_bs_candidates": _valid_bs_candidates(),
                    "bs_selection": BS_SELECTION,
                    "bs_ceiling_sweep": BS_CEILING_SWEEP,
                    "resolved_bs_selection_policy": _resolve_bs_selection_policy(resolved_steps),
                    "bs_fastest_max_steps": BS_FASTEST_MAX_STEPS,
                    "function_timeout_seconds": FUNCTION_TIMEOUT_SECONDS,
                    "native_backend": NATIVE_BACKEND,
                    "wandb_project": WANDB_PROJECT,
                    "wandb_mode": WANDB_MODE,
                    "wandb_entity": WANDB_ENTITY,
                    "save_every": SAVE_EVERY,
                    "eval_every": EVAL_EVERY,
                    "torch_compile": False,
                    "compile_policy": {
                        "whole_model_torch_compile": False,
                        "local_mamba_block_continuation_torch_compile": TRAINING_OPTIMIZATION_ENV[
                            "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION"
                        ],
                        "local_mamba_block_continuation_torchinductor_cudagraphs": TRAINING_OPTIMIZATION_ENV[
                            "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS"
                        ],
                        "layer_level_training_partial_cuda_graphs": TRAINING_OPTIMIZATION_ENV[
                            "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"
                        ],
                        "full_training_step_cuda_graph": False,
                    },
                    "training_cuda_graphs": _truthy_env_value(
                        TRAINING_OPTIMIZATION_ENV["BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"]
                    ),
                    "training_cuda_graph_feasibility": {
                        key: TRAINING_CUDA_GRAPH_FEASIBILITY[key] for key in row_keys
                    },
                "lineage_policy": {
                    key: _row_lineage(ROWS[key]) for key in row_keys
                },
                "fused_adamw": FUSED_ADAMW,
                "num_workers": NUM_WORKERS,
                "default_training_optimizations": {
                    "activation_checkpointing": DEFAULT_ACTIVATION_CHECKPOINTING,
                    "direct_packed_all_block_prefix": DEFAULT_DIRECT_PACKED_ALL_BLOCK_PREFIX,
                    "packed_prefix_disable_env": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX"
                    ],
                    "packed_all_block_backward_block_chunk": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK"
                    ],
                },
                "training_optimization_env": TRAINING_OPTIMIZATION_ENV,
                "planned_run_count": len(planned),
                "planned_runs": planned,
            },
                indent=2,
            ),
            flush=True,
        )
        return

    use_remote_orchestrator = os.environ.get("BDLM_TIME_REMOTE_ORCHESTRATOR", "1").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if use_remote_orchestrator:
        call = run_timing_suite.spawn(
            scale_keys,
            row_keys,
            lr_values,
            resolved_steps,
            target_tokens,
            activation_checkpointing,
        )
        print(
            json.dumps(
                {
                    "event": "orchestrator_submitted",
                    "call_id": getattr(call, "object_id", None),
                    "gpu": GPU_TYPE,
                    "volume": RUN_VOLUME_NAME,
                    "scales": scale_keys,
                    "rows": row_keys,
                    "lrs": lr_values,
                    "bs_candidates": BS_CANDIDATES,
                    "valid_bs_candidates": _valid_bs_candidates(),
                    "bs_ceiling_sweep": BS_CEILING_SWEEP,
                    **token_plan,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if wait:
            print(
                json.dumps({"event": "orchestrator_waiting", "call_id": getattr(call, "object_id", None)}),
                flush=True,
            )
            print(json.dumps({"event": "orchestrator_result", "result": call.get()}, default=str), flush=True)
        return

    calls = {
        f"{scale_key}:{row_key}:lr{_lr_for_name(lr, ROWS[row_key])}": run_timing_row.spawn(
            scale_key,
            row_key,
            lr=lr,
            steps=resolved_steps,
            target_tokens=target_tokens,
            activation_checkpointing=activation_checkpointing,
        )
        for scale_key in scale_keys
        for row_key in row_keys
        for lr in lr_values
    }
    print(
        json.dumps(
            {
                "event": "submitted",
                "gpu": GPU_TYPE,
                "volume": RUN_VOLUME_NAME,
                "scales": scale_keys,
                "rows": row_keys,
                "lrs": lr_values,
                **token_plan,
                "dataset": DATASET,
                "hf_dataset": HF_DATASET if DATASET in {"hf", "fineweb", "fineweb_edu", "dclm"} else None,
                "hf_dataset_config": HF_DATASET_CONFIG if DATASET in {"hf", "fineweb", "fineweb_edu", "dclm"} else None,
                "streaming": STREAMING,
                "model_max_seq_len": MODEL_MAX_SEQ_LEN,
                "diffusion_steps": DIFFUSION_STEPS,
                "training_objective": TRAINING_OBJECTIVE,
                "bd3lm_sampling_eps": BD3LM_SAMPLING_EPS,
                "use_timestep_conditioning": USE_TIMESTEP_CONDITIONING,
                "bs_candidates": BS_CANDIDATES,
                "valid_bs_candidates": _valid_bs_candidates(),
                "bs_selection": BS_SELECTION,
                "bs_ceiling_sweep": BS_CEILING_SWEEP,
                "resolved_bs_selection_policy": _resolve_bs_selection_policy(resolved_steps),
                "bs_fastest_max_steps": BS_FASTEST_MAX_STEPS,
                "function_timeout_seconds": FUNCTION_TIMEOUT_SECONDS,
                "native_backend": NATIVE_BACKEND,
                "wandb_project": WANDB_PROJECT,
                "wandb_mode": WANDB_MODE,
                "wandb_entity": WANDB_ENTITY,
                "save_every": SAVE_EVERY,
                "eval_every": EVAL_EVERY,
                "torch_compile": False,
                "compile_policy": {
                    "whole_model_torch_compile": False,
                    "local_mamba_block_continuation_torch_compile": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CONTINUATION"
                    ],
                    "local_mamba_block_continuation_torchinductor_cudagraphs": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_COMPILE_MAMBA_BLOCK_CUDAGRAPHS"
                    ],
                    "layer_level_training_partial_cuda_graphs": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"
                    ],
                    "full_training_step_cuda_graph": False,
                },
                "training_cuda_graphs": _truthy_env_value(
                    TRAINING_OPTIMIZATION_ENV["BLOCK_DIFFUSION_TRAIN_PARTIAL_CUDAGRAPHS"]
                ),
                "training_cuda_graph_feasibility": {
                    key: TRAINING_CUDA_GRAPH_FEASIBILITY[key] for key in row_keys
                },
                "lineage_policy": {
                    key: _row_lineage(ROWS[key]) for key in row_keys
                },
                "fused_adamw": FUSED_ADAMW,
                "num_workers": NUM_WORKERS,
                "default_training_optimizations": {
                    "activation_checkpointing": DEFAULT_ACTIVATION_CHECKPOINTING,
                    "direct_packed_all_block_prefix": DEFAULT_DIRECT_PACKED_ALL_BLOCK_PREFIX,
                    "packed_prefix_disable_env": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_DISABLE_DIRECT_PACKED_ALL_BLOCK_PREFIX"
                    ],
                    "packed_all_block_backward_block_chunk": TRAINING_OPTIMIZATION_ENV[
                        "BLOCK_DIFFUSION_PACKED_ALL_BLOCK_BACKWARD_BLOCK_CHUNK"
                    ],
                },
                "training_optimization_env": TRAINING_OPTIMIZATION_ENV,
                "calls": {key: getattr(call, "object_id", None) for key, call in calls.items()},
            },
            indent=2,
        ),
        flush=True,
    )
    if not wait:
        submit_grace_seconds = float(os.environ.get("BDLM_TIME_SUBMIT_GRACE_SECONDS", "0") or "0")
        if submit_grace_seconds > 0:
            time.sleep(submit_grace_seconds)
        return
    results = {}
    for key, call in calls.items():
        print(json.dumps({"event": "waiting", "key": key, "call_id": getattr(call, "object_id", None)}), flush=True)
        results[key] = call.get()
    print(json.dumps({"event": "complete", "results": results}, indent=2, default=str), flush=True)
