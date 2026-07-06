from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/repo"
CACHE_MOUNT = "/cache"
RESULTS_MOUNT = "/results"
NATIVE_PKGS = REPO_ROOT / ".modal_native_pkgs"
REMOTE_SITE_PACKAGES = "/usr/local/lib/python3.11/site-packages"
GPU_TYPE = os.environ.get("BDLM_REPRO_GPU", "H100")
USE_MAMBA3_IMAGE = os.environ.get("BDLM_REPRO_USE_MAMBA3", "0").lower() in {"1", "true", "yes", "on"}
TORCH_CUDA_ARCH_LIST = os.environ.get(
    "BDLM_REPRO_TORCH_CUDA_ARCH_LIST",
    "8.0" if GPU_TYPE.startswith("A100") else "9.0",
)
MAMBA3_SKIP_LEGACY_CUDA_BUILD = os.environ.get(
    "BDLM_REPRO_MAMBA3_SKIP_LEGACY_CUDA_BUILD",
    "1",
).lower() in {"1", "true", "yes", "on"}
RESULTS_VOLUME_NAME = os.environ.get(
    "BDLM_REPRO_RESULTS_VOLUME",
    "bdlm-diffumamba-paper-a100-repro" if GPU_TYPE.startswith("A100") else "bdlm-diffumamba-paper-h100-repro",
)
APP_NAME = os.environ.get(
    "BDLM_REPRO_APP_NAME",
    "bdlm-diffumamba-paper-a100-repro" if GPU_TYPE.startswith("A100") else "bdlm-diffumamba-paper-h100-repro",
)


def _shell_exports(env: dict[str, str]) -> str:
    return " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())


_NATIVE_MAMBA_PATCH_SCRIPT = r"""
import re
import tarfile
import urllib.request
from pathlib import Path

root = Path("/tmp/native_src")
root.mkdir(parents=True, exist_ok=True)
sources = {
    "causal_conv1d-1.6.1": "https://files.pythonhosted.org/packages/source/c/causal-conv1d/causal_conv1d-1.6.1.tar.gz",
    "mamba_ssm-2.3.0": "https://files.pythonhosted.org/packages/source/m/mamba-ssm/mamba_ssm-2.3.0.tar.gz",
}
for dirname, url in sources.items():
    archive = root / f"{dirname}.tar.gz"
    urllib.request.urlretrieve(url, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(root)
    setup = root / dirname / "setup.py"
    text = setup.read_text()
    text = re.sub(
        r'        if bare_metal_version <= Version\("12\.9"\):.*?        if bare_metal_version >= Version\("13\.0"\):.*?            cc_flag\.append\("arch=compute_121,code=sm_121"\)\n',
        '        cc_flag.extend(["-gencode", "arch=compute_90,code=sm_90"])\n',
        text,
        flags=re.S,
    )
    text = text.replace('                    "--ptxas-options=-v",\n', "")
    setup.write_text(text)
    print(f"patched {setup}")
"""

_NATIVE_MAMBA_PATCH_B64 = base64.b64encode(_NATIVE_MAMBA_PATCH_SCRIPT.encode("utf-8")).decode("ascii")

BUILD_NATIVE_MAMBA_H100 = " && ".join(
    [
        "python -c "
        + shlex.quote(
            "import base64; "
            f"open('/tmp/patch_native_mamba.py','wb').write(base64.b64decode('{_NATIVE_MAMBA_PATCH_B64}'))"
        ),
        "python /tmp/patch_native_mamba.py",
        "TMPDIR=/tmp CC=gcc CXX=g++ CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 "
        "python -m pip install --no-build-isolation --no-cache-dir "
        "/tmp/native_src/causal_conv1d-1.6.1 /tmp/native_src/mamba_ssm-2.3.0 "
        ">/tmp/native_build.log 2>&1 || (tail -240 /tmp/native_build.log; false)",
    ]
)

BUILD_NATIVE_MAMBA3 = " && ".join(
    [
        "TMPDIR=/tmp python -m pip install --ignore-installed --no-cache-dir "
        "pip setuptools wheel packaging ninja",
        "TMPDIR=/tmp python -m pip install --no-cache-dir "
        "nvidia-cutlass-dsl quack-kernels tilelang==0.1.8 'apache-tvm-ffi<=0.1.9'",
        "rm -rf /tmp/mamba3-src /usr/local/lib/python3.11/site-packages/mamba_ssm "
        "/usr/local/lib/python3.11/site-packages/mamba_ssm-*.dist-info "
        "/usr/local/lib/python3.11/site-packages/mamba_ssm-*.egg-info && "
        "git clone --depth 1 https://github.com/state-spaces/mamba.git /tmp/mamba3-src "
        ">/tmp/native_mamba3_build.log 2>&1 && "
        "cp -a /tmp/mamba3-src/mamba_ssm /usr/local/lib/python3.11/site-packages/ "
        "|| (tail -240 /tmp/native_mamba3_build.log; false)",
        "python -c "
        + shlex.quote(
            "from pathlib import Path; "
            "p=Path('/usr/local/lib/python3.11/site-packages/mamba_ssm/__init__.py'); "
            "p.write_text("
            "\"__version__ = '2.3.1'\\n\""
            "\"try:\\n    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn\\n\""
            "\"except Exception:\\n    selective_scan_fn = None\\n    mamba_inner_fn = None\\n\""
            "\"try:\\n    from mamba_ssm.modules.mamba_simple import Mamba\\n\""
            "\"except Exception:\\n    Mamba = None\\n\""
            "\"try:\\n    from mamba_ssm.modules.mamba2 import Mamba2\\n\""
            "\"except Exception:\\n    Mamba2 = None\\n\""
            "\"from mamba_ssm.modules.mamba3 import Mamba3\\n\""
            ")"
        ),
        "python -c "
        + shlex.quote(
            "from mamba_ssm import Mamba3; "
            "from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined; "
            "print('mamba3 import ok', Mamba3, mamba3_siso_combined)"
        ),
        "rm -rf /cache",
    ]
)


app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name("bdlm-cache", create_if_missing=True)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .run_commands(
        "python -m pip install --upgrade pip setuptools wheel packaging ninja numpy",
        "python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.9.1",
        f"{_shell_exports({'CUDA_HOME': '/usr/local/cuda', 'TORCH_CUDA_ARCH_LIST': TORCH_CUDA_ARCH_LIST})} "
        "python -m pip install transformers==5.6.2 datasets==4.8.4 einops==0.8.1",
        f"{_shell_exports({'CUDA_HOME': '/usr/local/cuda', 'TORCH_CUDA_ARCH_LIST': TORCH_CUDA_ARCH_LIST})} "
        "python -m pip install git+https://github.com/fla-org/flash-linear-attention.git",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": REMOTE_REPO,
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_DISABLE_XET": "1",
            "HUGGINGFACE_HUB_CACHE": f"{CACHE_MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{CACHE_MOUNT}/hf/datasets",
            "TRANSFORMERS_CACHE": f"{CACHE_MOUNT}/hf/transformers",
            "TMPDIR": f"{CACHE_MOUNT}/tmp",
            "TRITON_CACHE_DIR": f"{CACHE_MOUNT}/triton",
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA": "1",
            "BLOCK_DIFFUSION_LOG_MAMBA_BACKEND": "1",
            "BLOCK_DIFFUSION_ENABLE_TF32": "1",
            "BLOCK_DIFFUSION_FLOAT32_MATMUL_PRECISION": "high",
            "BLOCK_DIFFUSION_CUDNN_BENCHMARK": "1",
        }
    )
)
if USE_MAMBA3_IMAGE:
    image = image.run_commands(BUILD_NATIVE_MAMBA3)
elif TORCH_CUDA_ARCH_LIST == "9.0":
    image = image.run_commands(BUILD_NATIVE_MAMBA_H100)
else:
    image = image.add_local_dir(NATIVE_PKGS, remote_path=REMOTE_SITE_PACKAGES, copy=True)

image = image.add_local_dir(
    REPO_ROOT,
    remote_path=REMOTE_REPO,
    ignore=[".git", ".venv", ".modal_launcher_venv", "__pycache__", "*.pyc", "logs", "runs"],
)


MODEL_SIZES = {
    # DiffuMamba paper Table 5, 1.3B-ish throughput setting.
    # The Mamba variants use ModelConfig.effective_mlp_ratio(), which halves
    # the FFN expansion relative to the attention baseline.
    "paper_1p3b": {
        "d_model": 1920,
        "n_heads": 32,
        "gdn_heads": 32,
        "n_layers": 24,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 256,
    },
    "1p4b": {
        "d_model": 2048,
        "n_heads": 32,
        "gdn_heads": 32,
        "n_layers": 24,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 256,
    },
    "paper_3b": {
        "d_model": 2560,
        "n_heads": 40,
        "gdn_heads": 40,
        "n_layers": 36,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "paper_1b": {
        "d_model": 1792,
        "n_heads": 28,
        "gdn_heads": 28,
        "n_layers": 24,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "500m": {
        "d_model": 1024,
        "n_heads": 16,
        "gdn_heads": 16,
        "n_layers": 21,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "9x": {
        "d_model": 1280,
        "n_heads": 20,
        "gdn_heads": 20,
        "n_layers": 22,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "350m": {
        "d_model": 896,
        "n_heads": 14,
        "gdn_heads": 14,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
    "700m": {
        "d_model": 1152,
        "n_heads": 18,
        "gdn_heads": 18,
        "n_layers": 24,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "8x": {
        "d_model": 1152,
        "n_heads": 18,
        "gdn_heads": 18,
        "n_layers": 24,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "4x": {
        "d_model": 896,
        "n_heads": 14,
        "gdn_heads": 14,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "100m": {
        "d_model": 512,
        "n_heads": 8,
        "gdn_heads": 8,
        "n_layers": 12,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "mamba3_micro": {
        "d_model": 128,
        "n_heads": 4,
        "gdn_heads": 4,
        "n_layers": 2,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 64,
    },
    "87m": {
        "d_model": 448,
        "n_heads": 8,
        "gdn_heads": 8,
        "n_layers": 12,
        "mlp_ratio": 4.0,
        "mamba_d_state": 64,
        "mamba_chunk_size": 128,
    },
    "smoke": {
        "d_model": 128,
        "n_heads": 4,
        "gdn_heads": 4,
        "n_layers": 2,
        "mlp_ratio": 4.0,
        "mamba_d_state": 16,
        "mamba_chunk_size": 64,
    },
}

# Match the paper-facing 350M training geometry used by
# scripts/modal_train_87m_baseline_time_estimates.py.  The shared 4x/350M
# geometry is attention-clean, while the partial-backward Mamba row uses a
# narrower row-specific 350M-class shape because its recurrent/state projections
# otherwise land closer to 400M parameters.
MODEL_SIZE_ROW_OVERRIDES = {
    ("350m", "bdlm_mamba2_h"): {
        "d_model": 832,
        "n_heads": 16,
        "gdn_heads": 16,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
    ("350m", "partial_bwd_mamba_exact_cache"): {
        "d_model": 832,
        "n_heads": 16,
        "gdn_heads": 16,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
    ("4x", "bdlm_mamba2_h"): {
        "d_model": 832,
        "n_heads": 16,
        "gdn_heads": 16,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
    ("4x", "partial_bwd_mamba_exact_cache"): {
        "d_model": 832,
        "n_heads": 16,
        "gdn_heads": 16,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
    # Benchmark-only compatibility row for reproducing the older A100
    # throughput artifacts that labeled the 896-wide hybrid as "350M" even
    # though its parameter count is closer to 400M. Do not use this as the
    # trained 350M quality row.
    ("350m", "partial_bwd_mamba_exact_cache_w896_398m"): {
        "d_model": 896,
        "n_heads": 14,
        "gdn_heads": 14,
        "n_layers": 18,
        "mlp_ratio": 4.0,
        "mamba_d_state": 128,
        "mamba_chunk_size": 128,
    },
}


def _model_spec_for_row(size: str, model_key: str) -> dict[str, int | float]:
    spec = dict(MODEL_SIZES[size])
    spec.update(MODEL_SIZE_ROW_OVERRIDES.get((size, model_key), {}))
    return spec

FULL_RECOMPUTE_VARIANTS = {
    "attention_diffusion_lm": "ddit_attention",
    "diffumamba_h": "diffumamba_h",
}

CACHED_VARIANTS = {
    "attention_bdlm": "ddit_attention_prefix_cache_v0",
}

OPENREVIEW_BLOCK_CACHE_VARIANTS = {
    "attention_bdlm": "ddit_attention_prefix_cache_v0",
}

PAPER_FULL_PREFIX_VARIANTS: dict[str, str] = {}

NAIVE_BLOCK_RECOMPUTE_VARIANTS = {
    # Exact timestep-conditioned block AR denoising with no prefix cache. This
    # is the control for a paper-style DiffuMamba-H architecture whose AdaLN
    # conditioning still touches the clean prefix at every denoising step.
    "diffumamba_h": "diffumamba_h",
}

FULL_PREFIX_RECOMPUTE_FAMILIES = {"paper_full_prefix", "naive_block_recompute"}
FIXED_WINDOW_FAMILIES = {"full_recompute", "cached_denoise_kernel", "naive_denoise_kernel"}


class CachedProbe(NamedTuple):
    variant: str
    compile_sample_cached_denoise: bool = False


INCREMENTAL_CACHED_PROBES = {
    "bdlm_mamba2_h": CachedProbe("diffumamba_h_partial_bwd"),
}

MAMBA_CACHEABLE_VARIANTS = {
    "diffumamba_h_partial_bwd",
}

MAMBA_FULL_RECOMPUTE_VARIANTS = {
    "diffumamba",
    "diffumamba_h",
}

MAMBA_VARIANTS = {
    *MAMBA_FULL_RECOMPUTE_VARIANTS,
    *MAMBA_CACHEABLE_VARIANTS,
}


def _uses_sample_sequence_cache_graphs(family: str, variant: str) -> bool:
    return family not in FULL_PREFIX_RECOMPUTE_FAMILIES and variant in MAMBA_CACHEABLE_VARIANTS


def _uses_stable_sample_sequence_cache_graphs(family: str, variant: str) -> bool:
    # Keep the stable padded-cache graph opt-in. The paper-facing A100 rows that
    # showed the strongest exact-cache margins used the per-block cached-denoise
    # CUDA graph without padding the Mamba cache to the maximum sequence length.
    return False

PREFIX_CACHE_FASTPATH_VARIANTS = {
    "ddit_attention_prefix_cache_v0",
    *MAMBA_CACHEABLE_VARIANTS,
}

CACHED_DENOISE_KERNEL_VARIANTS = {
    **CACHED_VARIANTS,
    **{key: probe.variant for key, probe in INCREMENTAL_CACHED_PROBES.items()},
}


def _lineage_for_row(family: str, model_key: str, variant: str) -> dict[str, object]:
    if family == "full_recompute":
        lineage = "external_full_sequence_replication"
    elif family == "paper_full_prefix":
        lineage = "openreview_unmodified_full_prefix_control"
    elif family == "naive_block_recompute":
        lineage = "naive_timestep_conditioned_block_recompute"
    elif family == "naive_denoise_kernel":
        lineage = "naive_timestep_conditioned_denoise_kernel"
    elif family == "openreview_block_cache":
        lineage = "openreview_block_cache_replication"
    elif family in {"simple_block_cache", "append_block_cache", "rebuild_block_cache"}:
        lineage = "our_cacheable_block_cache_adaptation"
    elif family == "cached_denoise_kernel":
        lineage = "cached_denoise_kernel_ablation"
    elif model_key in {"bdlm_mamba2_h", "partial_bwd_mamba_exact_cache"}:
        lineage = "ours_bdlm_mamba2_h_prefix_cache"
    elif model_key == "mamba_lite_head_reuse":
        lineage = "ours_block_latent_reuse"
    else:
        lineage = "ours_optimized_cached_probe"

    uses_prefix_cache_fastpath = family != "full_recompute" and variant in PREFIX_CACHE_FASTPATH_VARIANTS
    uses_mamba_cached_continuation = family != "full_recompute" and variant in MAMBA_CACHEABLE_VARIANTS
    uses_naive_timestep_conditioned_prefix = family in {
        "paper_full_prefix",
        "naive_block_recompute",
        "naive_denoise_kernel",
    }
    return {
        "lineage": lineage,
        "is_external_paper_full_sequence_replication": family == "full_recompute",
        "is_openreview_block_cache_replication": family == "openreview_block_cache",
        "is_unmodified_full_prefix_control": family == "paper_full_prefix",
        "uses_exact_cacheable_block_diffusion_architecture": (
            uses_prefix_cache_fastpath and family != "openreview_block_cache"
        ),
        "uses_adaln_prefix_timestep_decomposition": uses_prefix_cache_fastpath,
        "uses_naive_timestep_conditioned_prefix": uses_naive_timestep_conditioned_prefix,
        "uses_optimized_chunked_cached_mamba_continuation": uses_mamba_cached_continuation,
        "uses_partial_backward_exact_cache": variant == "diffumamba_h_partial_bwd",
        "uses_packed_all_block_training": False,
        "lineage_note": (
            "full-sequence recompute paper replication"
            if family == "full_recompute"
            else "unmodified timestep-conditioned full-prefix block denoising; no prefix cache"
            if family == "paper_full_prefix"
            else "exact timestep-conditioned prefix recompute; no prefix cache and no sample cached-denoise CUDA graph"
            if family == "naive_block_recompute"
            else "fixed-shape full-recompute denoise kernel; no prefix cache"
            if family == "naive_denoise_kernel"
            else "OpenReview-style block-cache inference; generated prefix representations are frozen across blocks"
            if family == "openreview_block_cache"
            else "inference-only row; packed all-block training is not used by this launcher"
        ),
    }


def _validate_family_variant_boundary(family: str, model_key: str, variant: str) -> None:
    if family == "full_recompute":
        if variant in PREFIX_CACHE_FASTPATH_VARIANTS:
            raise ValueError(
                f"full_recompute paper replication cannot use cacheable variant {variant!r}"
            )
        return

    if family in {"paper_full_prefix", "naive_block_recompute", "naive_denoise_kernel"}:
        if variant in PREFIX_CACHE_FASTPATH_VARIANTS:
            raise ValueError(f"{family} cannot use cacheable variant {variant!r}")
        return

    if family == "openreview_block_cache":
        if variant == "diffumamba_h_partial_bwd":
            raise ValueError(f"{family} cannot use optimized prefix-cache variant {variant!r}")
        if model_key in INCREMENTAL_CACHED_PROBES:
            raise ValueError(f"{family} cannot include optimized probe model key {model_key!r}")
        return

    if family in {"simple_block_cache", "append_block_cache", "rebuild_block_cache"}:
        if variant == "diffumamba_h_partial_bwd":
            raise ValueError(
                f"{family} paper-adjacent block-cache rows cannot use optimized probe variant {variant!r}"
            )
        if model_key in INCREMENTAL_CACHED_PROBES:
            raise ValueError(f"{family} cannot include optimized probe model key {model_key!r}")


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def _parse_prompt_output_pairs(value: str) -> list[tuple[int, int]] | None:
    if not value.strip():
        return None
    pairs: list[tuple[int, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"prompt/output pair must have form prompt:output, got {item!r}")
        prompt_text, output_text = item.split(":", 1)
        prompt_len = int(prompt_text)
        output_len = int(output_text)
        if prompt_len < 0 or output_len <= 0:
            raise ValueError(f"invalid prompt/output pair {item!r}")
        pairs.append((prompt_len, output_len))
    return pairs


def _normalize_model_keys(family: str, model_keys: list[str] | None) -> list[str] | None:
    if model_keys is None:
        return None
    if family == "full_recompute":
        return ["attention_diffusion_lm" if key == "diffutran_proxy" else key for key in model_keys]
    if family == "paper_full_prefix":
        aliases = {
            "diffutran_proxy": "attention_full_prefix",
            "attention_bdlm": "attention_full_prefix",
            "attention_diffusion_lm": "attention_full_prefix",
            "diffumamba_h": "diffumamba_h_full_prefix",
        }
        return [aliases.get(key, key) for key in model_keys]
    if family in {"naive_block_recompute", "naive_denoise_kernel"}:
        return model_keys
    if family in {
        "openreview_block_cache",
        "simple_block_cache",
        "append_block_cache",
        "rebuild_block_cache",
        "cached_denoise_kernel",
    }:
        normalized = ["attention_bdlm" if key == "diffutran_proxy" else key for key in model_keys]
    else:
        normalized = model_keys
    return normalized


def _variants_for_family(family: str) -> dict[str, str]:
    if family == "full_recompute":
        return FULL_RECOMPUTE_VARIANTS
    if family == "paper_full_prefix":
        return PAPER_FULL_PREFIX_VARIANTS
    if family in {"naive_block_recompute", "naive_denoise_kernel"}:
        return NAIVE_BLOCK_RECOMPUTE_VARIANTS
    if family == "openreview_block_cache":
        return OPENREVIEW_BLOCK_CACHE_VARIANTS
    if family in {"simple_block_cache", "append_block_cache", "rebuild_block_cache"}:
        return CACHED_VARIANTS
    if family == "optimized_cached_probe":
        return {key: probe.variant for key, probe in INCREMENTAL_CACHED_PROBES.items()}
    if family == "cached_denoise_kernel":
        return CACHED_DENOISE_KERNEL_VARIANTS
    raise ValueError(f"unknown family {family!r}")


def _select_model_keys_for_family(family: str, model_keys: list[str] | None) -> list[str] | None:
    normalized = _normalize_model_keys(family, model_keys)
    if normalized is None:
        return None
    variants = _variants_for_family(family)
    selected = [key for key in normalized if key in variants]
    if not selected:
        raise ValueError(f"none of the requested model keys apply to {family}: {normalized}")
    return selected


def _run_json(cmd: list[str], *, env_overrides: dict[str, str] | None = None) -> dict[str, object]:
    child_env = os.environ.copy()
    if env_overrides:
        child_env.update(env_overrides)
    print(json.dumps({"event": "command_start", "cmd": cmd, "env_overrides": env_overrides or {}}), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=REMOTE_REPO,
        env=child_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "benchmark failed\n"
            f"cmd={' '.join(cmd)}\n"
            f"returncode={proc.returncode}\n"
            f"stdout_tail={proc.stdout[-4000:]}\n"
            f"stderr_tail={proc.stderr[-4000:]}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _common_cmd(
    *,
    variant: str,
    model_key: str,
    seq_len: int,
    block_size: int,
    diffusion_steps: int,
    max_seq_len: int,
    size: str,
    gdn_impl: str,
    mamba_chunk_size_override: int | None,
    mamba_backend: str,
    warmup_runs: int,
    measure_runs: int,
    model_parallel_devices: str,
    prompt_len: int = 0,
    output_len: int | None = None,
) -> list[str]:
    spec = _model_spec_for_row(size, model_key)
    mamba_chunk_size = mamba_chunk_size_override or spec["mamba_chunk_size"]
    if mamba_chunk_size_override is None and variant in MAMBA_CACHEABLE_VARIANTS:
        # The proven A100 exact-cache rows in issue #37 used a larger native
        # Mamba chunk-scan tile. Keep it as the default for cached inference;
        # callers can still override this with --mamba-chunk-size.
        mamba_chunk_size = max(mamba_chunk_size, 512)
    cmd = [
        sys.executable,
        "-m",
        "block_diffusion_cuda.bench_bdlm_infer",
        "--variant",
        variant,
        "--seq-len",
        str(seq_len),
        "--prompt-len",
        str(prompt_len),
        "--batch-size",
        "1",
        "--diffusion-steps",
        str(diffusion_steps),
        "--block-size",
        str(block_size),
        "--position-encoding",
        "rope",
        "--rope-theta",
        "10000.0",
        "--max-seq-len-override",
        str(max_seq_len),
        "--d-model",
        str(spec["d_model"]),
        "--n-heads",
        str(spec["n_heads"]),
        "--n-layers",
        str(spec["n_layers"]),
        "--mlp-ratio",
        str(spec["mlp_ratio"]),
        "--mamba-d-state",
        str(spec["mamba_d_state"]),
        "--mamba-chunk-size",
        str(mamba_chunk_size),
        "--mamba-backend",
        mamba_backend,
        "--device",
        "cuda",
        "--precision",
        "bf16",
        "--warmup-runs",
        str(warmup_runs),
        "--measure-runs",
        str(measure_runs),
    ]
    if model_parallel_devices:
        cmd.extend(["--model-parallel-devices", model_parallel_devices])
    if output_len is not None:
        cmd.extend(["--output-len", str(output_len)])
    return cmd


def _summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    by_key: dict[tuple[str, int, int, int, str], dict[str, object]] = {}
    for row in rows:
        if not row.get("ok"):
            continue
        key = (
            str(row["family"]),
            int(row["p"]),
            int(row.get("prompt_len") or 0),
            int(row["seq_len"]),
            str(row["model_key"]),
        )
        by_key[key] = row

    ratios: list[dict[str, object]] = []
    for row in rows:
        if not row.get("ok") or row["model_key"] in {
            "attention_diffusion_lm",
            "attention_bdlm",
            "attention_full_prefix",
        }:
            continue
        if row["family"] == "full_recompute":
            base_key = "attention_diffusion_lm"
        elif row["family"] == "paper_full_prefix":
            base_key = "attention_full_prefix"
        else:
            base_key = "attention_bdlm"
        base = by_key.get(
            (
                str(row["family"]),
                int(row["p"]),
                int(row.get("prompt_len") or 0),
                int(row["seq_len"]),
                base_key,
            )
        )
        if base is None or not base.get("ok"):
            continue
        row_tps = float(row["result"]["tokens_per_second"])
        base_tps = float(base["result"]["tokens_per_second"])
        ratios.append(
            {
                "family": row["family"],
                "p": row["p"],
                "prompt_len": row.get("prompt_len", 0),
                "seq_len": row["seq_len"],
                "output_len": row.get("output_len"),
                "model_key": row["model_key"],
                "tokens_per_second": row_tps,
                "baseline_tokens_per_second": base_tps,
                "speedup": row_tps / max(base_tps, 1e-12),
            }
        )
    return {"ratios": ratios}


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=60 * 60 * 24,
    volumes={CACHE_MOUNT: cache_volume, RESULTS_MOUNT: results_volume},
)
def run_family(
    family: str,
    run_id: str,
    lengths: list[int],
    prompt_output_pairs: list[tuple[int, int]] | None,
    p_values: list[int],
    size: str,
    sample_block_size: int,
    benchmark_max_seq_len: int | None,
    gdn_impl: str,
    mamba_chunk_size_override: int | None,
    mamba_backend: str,
    warmup_runs: int,
    measure_runs: int,
    cuda_graphs: bool,
    model_keys: list[str] | None,
    stage_profile: bool,
    profile_inference: bool,
    sample_cached_denoise_cudagraphs: bool,
    sample_cached_denoise_stable_cudagraphs: bool,
    compile_sample_cached_denoise: bool,
    compile_denoiser: bool,
    attention_append_key_tile_threshold: int,
    attention_append_key_tile_tokens: int,
    attention_prealloc_append_cache: bool,
    model_parallel_devices: str,
) -> dict[str, object]:
    allowed_families = {
        "full_recompute",
        "simple_block_cache",
        "optimized_cached_probe",
    }
    if family not in allowed_families:
        raise ValueError(f"unknown family {family!r}")
    if size not in MODEL_SIZES:
        raise ValueError(f"unknown model size {size!r}")
    if sample_block_size <= 0:
        raise ValueError(f"sample_block_size must be positive, got {sample_block_size}")
    model_keys = _normalize_model_keys(family, model_keys)
    sample_pairs = prompt_output_pairs or [(0, seq_len) for seq_len in lengths]
    family_max_seq_len = (
        benchmark_max_seq_len
        if benchmark_max_seq_len > 0
        else 0
    )
    rows: list[dict[str, object]] = []
    out_dir = Path(RESULTS_MOUNT) / run_id / family
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in p_values:
        work_items = (
            [(0, seq_len) for seq_len in lengths]
            if family in FIXED_WINDOW_FAMILIES
            else sample_pairs
        )
        for prompt_len, seq_len in work_items:
            variants = _variants_for_family(family)
            if model_keys:
                missing = sorted(set(model_keys).difference(variants))
                if missing:
                    raise ValueError(f"unknown model key(s) for {family}: {missing}")
                variants = {key: variants[key] for key in model_keys}
            for model_key, variant in variants.items():
                _validate_family_variant_boundary(family, model_key, variant)
                lineage = _lineage_for_row(family, model_key, variant)
                max_seq_len = family_max_seq_len if family_max_seq_len > 0 else prompt_len + seq_len
                env_overrides: dict[str, str] = {}
                if attention_append_key_tile_threshold >= 0:
                    env_overrides["BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_THRESHOLD"] = str(
                        attention_append_key_tile_threshold
                    )
                if attention_append_key_tile_tokens > 0:
                    env_overrides["BLOCK_DIFFUSION_ATTENTION_APPEND_KEY_TILE_TOKENS"] = str(
                        attention_append_key_tile_tokens
                    )
                if attention_prealloc_append_cache:
                    env_overrides["BLOCK_DIFFUSION_ATTENTION_PREALLOC_APPEND_CACHE"] = "1"
                use_mamba_sample_cache_graphs = _uses_sample_sequence_cache_graphs(family, variant)
                if variant in MAMBA_VARIANTS:
                    env_overrides["BLOCK_DIFFUSION_REQUIRE_NATIVE_MAMBA"] = "1"
                    env_overrides["BLOCK_DIFFUSION_LOG_MAMBA_BACKEND"] = "1"
                if family != "full_recompute" and variant in MAMBA_CACHEABLE_VARIANTS:
                    env_overrides["BLOCK_DIFFUSION_MAMBA_ASSUME_CACHE_READONLY"] = "1"
                    env_overrides["BLOCK_DIFFUSION_MAMBA_PREFILL_CHUNK_TOKENS"] = "65536"
                    env_overrides["BLOCK_DIFFUSION_CHUNKED_LM_HEAD_ROWS"] = "32768"
                use_sample_cache_cudagraph = False
                use_stable_sample_cache_cudagraph = False
                if family == "full_recompute":
                    block_size = seq_len
                    diffusion_steps = max(1, seq_len // p)
                    cmd = _common_cmd(
                        variant=variant,
                        seq_len=seq_len,
                        block_size=block_size,
                        diffusion_steps=diffusion_steps,
                        max_seq_len=max_seq_len,
                        size=size,
                        model_key=model_key,
                        gdn_impl=gdn_impl,
                        mamba_chunk_size_override=mamba_chunk_size_override,
                        mamba_backend=mamba_backend,
                        warmup_runs=warmup_runs,
                        measure_runs=measure_runs,
                        model_parallel_devices=model_parallel_devices,
                    )
                    cmd.extend(["--mode", "denoise_block"])
                    if compile_denoiser:
                        cmd.append("--compile-denoiser")
                    elif cuda_graphs:
                        cmd.append("--cuda-graphs")
                    if profile_inference:
                        profile_dir = out_dir / "profiles" / f"{family}-{model_key}-p{p}-prompt{prompt_len}-out{seq_len}"
                        cmd.extend(
                            ["--profile-dir", str(profile_dir), "--profile-row-limit", "80", "--profile-skip-trace"]
                        )
                elif family == "naive_denoise_kernel":
                    block_size = min(sample_block_size, seq_len)
                    if seq_len <= block_size:
                        continue
                    diffusion_steps = max(1, block_size // p)
                    cmd = _common_cmd(
                        variant=variant,
                        seq_len=seq_len,
                        block_size=block_size,
                        diffusion_steps=diffusion_steps,
                        max_seq_len=max_seq_len,
                        size=size,
                        model_key=model_key,
                        gdn_impl=gdn_impl,
                        mamba_chunk_size_override=mamba_chunk_size_override,
                        mamba_backend=mamba_backend,
                        warmup_runs=warmup_runs,
                        measure_runs=measure_runs,
                        model_parallel_devices=model_parallel_devices,
                    )
                    cmd.extend(["--mode", "denoise_block"])
                    if cuda_graphs:
                        cmd.append("--cuda-graphs")
                    if profile_inference:
                        profile_dir = out_dir / "profiles" / f"{family}-{model_key}-p{p}-prompt{prompt_len}-out{seq_len}"
                        cmd.extend(
                            ["--profile-dir", str(profile_dir), "--profile-row-limit", "80", "--profile-skip-trace"]
                        )
                elif family == "cached_denoise_kernel":
                    block_size = min(sample_block_size, seq_len)
                    if seq_len <= block_size:
                        continue
                    diffusion_steps = max(1, block_size // p)
                    cmd = _common_cmd(
                        variant=variant,
                        seq_len=seq_len,
                        block_size=block_size,
                        diffusion_steps=diffusion_steps,
                        max_seq_len=max_seq_len,
                        size=size,
                        model_key=model_key,
                        gdn_impl=gdn_impl,
                        mamba_chunk_size_override=mamba_chunk_size_override,
                        mamba_backend=mamba_backend,
                        warmup_runs=warmup_runs,
                        measure_runs=measure_runs,
                        model_parallel_devices=model_parallel_devices,
                    )
                    cmd.extend(["--mode", "denoise_block", "--optimized-inference"])
                    if cuda_graphs:
                        cmd.append("--cuda-graphs")
                    if profile_inference:
                        profile_dir = out_dir / "profiles" / f"{family}-{model_key}-p{p}-prompt{prompt_len}-out{seq_len}"
                        cmd.extend(
                            ["--profile-dir", str(profile_dir), "--profile-row-limit", "80", "--profile-skip-trace"]
                        )
                else:
                    block_size = min(sample_block_size, seq_len)
                    if seq_len % block_size != 0:
                        continue
                    diffusion_steps = max(1, block_size // p)
                    cmd = _common_cmd(
                        variant=variant,
                        seq_len=seq_len,
                        block_size=block_size,
                        diffusion_steps=diffusion_steps,
                        max_seq_len=max_seq_len,
                        size=size,
                        model_key=model_key,
                        gdn_impl=gdn_impl,
                        mamba_chunk_size_override=mamba_chunk_size_override,
                        mamba_backend=mamba_backend,
                        warmup_runs=warmup_runs,
                        measure_runs=measure_runs,
                        model_parallel_devices=model_parallel_devices,
                        prompt_len=prompt_len,
                        output_len=seq_len,
                    )
                    cmd.extend(["--mode", "sample_sequence"])
                    if family not in FULL_PREFIX_RECOMPUTE_FAMILIES:
                        cmd.append("--optimized-inference")
                    use_sample_cache_cudagraph = (
                        family not in FULL_PREFIX_RECOMPUTE_FAMILIES
                        and (sample_cached_denoise_cudagraphs or use_mamba_sample_cache_graphs)
                    )
                    use_stable_sample_cache_cudagraph = (
                        sample_cached_denoise_stable_cudagraphs
                        or _uses_stable_sample_sequence_cache_graphs(family, variant)
                    ) and variant in MAMBA_CACHEABLE_VARIANTS
                    if use_sample_cache_cudagraph:
                        env_overrides["BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_CUDAGRAPH"] = "1"
                    if use_stable_sample_cache_cudagraph:
                        env_overrides["BLOCK_DIFFUSION_SAMPLE_CACHE_DENOISE_STABLE_CUDAGRAPH"] = "1"
                    if family not in FULL_PREFIX_RECOMPUTE_FAMILIES and compile_sample_cached_denoise:
                        env_overrides["BLOCK_DIFFUSION_COMPILE_SAMPLE_CACHED_DENOISE"] = "1"
                    if stage_profile:
                        cmd.append("--stage-profile")
                    if profile_inference:
                        profile_dir = out_dir / "profiles" / f"{family}-{model_key}-p{p}-prompt{prompt_len}-out{seq_len}"
                        cmd.extend(
                            ["--profile-dir", str(profile_dir), "--profile-row-limit", "80", "--profile-skip-trace"]
                        )
                    if family == "rebuild_block_cache":
                        # Fast-dLLM-style control: rebuild the prefix cache after
                        # each generated block instead of appending cache state.
                        env_overrides["BLOCK_DIFFUSION_REBUILD_PREFIX_CACHE_EACH_BLOCK"] = "1"
                    if family == "optimized_cached_probe" and INCREMENTAL_CACHED_PROBES[model_key].compile_sample_cached_denoise:
                        cmd.append("--compile-sample-cached-denoise")

                started = time.time()
                row: dict[str, object] = {
                    "run_id": run_id,
                    "family": family,
                    "model_key": model_key,
                    "variant": variant,
                    "init": "random",
                    "size": size,
                    "effective_model_spec": _model_spec_for_row(size, model_key),
                    "seq_len": seq_len,
                    "prompt_len": prompt_len,
                    "output_len": seq_len
                    if family not in FIXED_WINDOW_FAMILIES
                    else None,
                    "p": p,
                    "block_size": block_size,
                    "diffusion_steps": diffusion_steps,
                    "warmup_runs": warmup_runs,
                    "measure_runs": measure_runs,
                    "cuda_graphs": cuda_graphs
                    if family in FIXED_WINDOW_FAMILIES
                    else False,
                    "stage_profile": stage_profile
                    if family not in FIXED_WINDOW_FAMILIES
                    else False,
                    "profile_inference": profile_inference,
                    "sample_cached_denoise_cudagraphs": use_sample_cache_cudagraph,
                    "sample_cached_denoise_stable_cudagraphs": use_stable_sample_cache_cudagraph,
                    "compile_sample_cached_denoise": compile_sample_cached_denoise
                    if family
                    not in {*FIXED_WINDOW_FAMILIES, *FULL_PREFIX_RECOMPUTE_FAMILIES}
                    else False,
                    "compile_denoiser": compile_denoiser if family == "full_recompute" else False,
                    **lineage,
                    "env_overrides": env_overrides,
                    "cmd": cmd,
                    "started_at": started,
                }
                try:
                    row["result"] = _run_json(cmd, env_overrides=env_overrides)
                    row["ok"] = True
                except Exception as exc:
                    row["ok"] = False
                    row["error"] = str(exc)[-8000:]
                row["finished_at"] = time.time()
                rows.append(row)
                row_path = out_dir / f"{family}-{model_key}-p{p}-prompt{prompt_len}-out{seq_len}.json"
                row_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                results_volume.commit()
                print(json.dumps({"event": "row_done", "path": str(row_path), "ok": row["ok"]}), flush=True)

    summary = {
        "run_id": run_id,
        "family": family,
        "size": size,
        "lengths": lengths,
        "prompt_output_pairs": sample_pairs,
        "p_values": p_values,
        "sample_block_size": sample_block_size,
        "benchmark_max_seq_len": benchmark_max_seq_len,
        "gdn_impl": gdn_impl,
        "mamba_chunk_size_override": mamba_chunk_size_override,
        "mamba_backend": mamba_backend,
        "warmup_runs": warmup_runs,
        "measure_runs": measure_runs,
        "cuda_graphs": cuda_graphs
        if family in FIXED_WINDOW_FAMILIES
        else False,
        "model_keys": model_keys,
        "stage_profile": stage_profile,
        "profile_inference": profile_inference,
        "sample_cached_denoise_cudagraphs": sample_cached_denoise_cudagraphs,
        "sample_cached_denoise_stable_cudagraphs": sample_cached_denoise_stable_cudagraphs,
        "compile_sample_cached_denoise": compile_sample_cached_denoise,
        "compile_denoiser": compile_denoiser,
        "attention_append_key_tile_threshold": attention_append_key_tile_threshold,
        "attention_append_key_tile_tokens": attention_append_key_tile_tokens,
        "attention_prealloc_append_cache": attention_prealloc_append_cache,
        "model_parallel_devices": model_parallel_devices,
        "lineage_policy": {
            "full_recompute": "external full-sequence DiffuTran/DiffuMamba replication; no prefix cache, no partial backward, no reuse head",
            "paper_full_prefix": "unmodified timestep-conditioned block generation; full prefix recompute at every denoise step",
            "naive_block_recompute": "exact timestep-conditioned block generation; full prefix recompute at every denoise step",
            "naive_denoise_kernel": "fixed-shape full-recompute denoise kernel for timestep-conditioned block baseline",
            "openreview_block_cache": "OpenReview Figure 2(c,d)-style block cache; frozen generated-prefix cache across blocks",
            "simple_block_cache": "native cacheable BDLM block decoding; no post-hoc conversion of a full-sequence denoiser",
            "append_block_cache": "native cacheable BDLM append-cache decoding; no post-hoc conversion of a full-sequence denoiser",
            "rebuild_block_cache": "native cacheable BDLM rebuild-cache decoding; no post-hoc conversion of a full-sequence denoiser",
            "optimized_cached_probe": "native optimized BDLM variants, including partial-bwd exact cache and block latent reuse",
            "cached_denoise_kernel": "cached denoise kernel ablation; row lineage fields identify optimized features",
        },
        "rows": rows,
        **_summarize(rows),
    }
    summary_name = "summary.json"
    if model_keys is not None and len(model_keys) == 1 and len(sample_pairs) == 1 and len(p_values) == 1:
        prompt_len, output_len = sample_pairs[0]
        summary_name = f"summary-{model_keys[0]}-p{p_values[0]}-prompt{prompt_len}-out{output_len}.json"
    (out_dir / summary_name).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    results_volume.commit()
    return summary


@app.local_entrypoint()
def main(
    submit: bool = False,
    wait: bool = True,
    size: str = "paper_1p3b",
    lengths: str = "64,128,256,512,1024,2048,4096,8192,16384,32768,65536",
    p_values: str = "8,16",
    families: str = "full_recompute,simple_block_cache",
    model_keys: str = "",
    prompt_output_pairs: str = "",
    sample_block_size: int = 32,
    gdn_impl: str = "fla",
    mamba_chunk_size: int = 0,
    mamba_backend: str = "auto",
    stage_profile: bool = False,
    profile_inference: bool = False,
    sample_cached_denoise_cudagraphs: bool = False,
    sample_cached_denoise_stable_cudagraphs: bool = False,
    compile_sample_cached_denoise: bool = False,
    compile_denoiser: bool = False,
    attention_append_key_tile_threshold: int = -1,
    attention_append_key_tile_tokens: int = 0,
    attention_prealloc_append_cache: bool = True,
    parallel_rows: bool = False,
    shared_max_seq_len: bool = False,
    benchmark_max_seq_len: int = 0,
    warmup_runs: int = 1,
    measure_runs: int = 1,
    cuda_graphs: bool = True,
    model_parallel_devices: str = "",
) -> None:
    if not submit:
        print(
            json.dumps(
                {
                    "event": "noop",
                    "message": "pass --submit to launch two concurrent H100 reproduction jobs",
                    "size": size,
                    "lengths": lengths,
                    "p_values": p_values,
                    "families": families,
                    "model_keys": model_keys,
                    "prompt_output_pairs": prompt_output_pairs,
                    "sample_block_size": sample_block_size,
                    "gdn_impl": gdn_impl,
                    "mamba_chunk_size": mamba_chunk_size,
                    "mamba_backend": mamba_backend,
                    "stage_profile": stage_profile,
                    "profile_inference": profile_inference,
                    "sample_cached_denoise_cudagraphs": sample_cached_denoise_cudagraphs,
                    "sample_cached_denoise_stable_cudagraphs": sample_cached_denoise_stable_cudagraphs,
                    "compile_sample_cached_denoise": compile_sample_cached_denoise,
                    "compile_denoiser": compile_denoiser,
                    "attention_append_key_tile_threshold": attention_append_key_tile_threshold,
                    "attention_append_key_tile_tokens": attention_append_key_tile_tokens,
                    "attention_prealloc_append_cache": attention_prealloc_append_cache,
                    "parallel_rows": parallel_rows,
                    "shared_max_seq_len": shared_max_seq_len,
                    "benchmark_max_seq_len": benchmark_max_seq_len,
                    "warmup_runs": warmup_runs,
                    "measure_runs": measure_runs,
                    "cuda_graphs": cuda_graphs,
                    "model_parallel_devices": model_parallel_devices,
                },
                indent=2,
            ),
            flush=True,
        )
        return
    if not wait and os.environ.get("BDLM_REPRO_ALLOW_NOWAIT", "0").lower() not in {"1", "true", "yes", "on"}:
        print(
            json.dumps(
                {
                    "event": "forcing_wait",
                    "message": (
                        "Submitted Modal function calls are waited by default so the app stays alive "
                        "until row JSON is persisted. Set BDLM_REPRO_ALLOW_NOWAIT=1 to opt into "
                        "fire-and-forget submission."
                    ),
                }
            ),
            flush=True,
        )
        wait = True

    gpu_slug = "a100" if GPU_TYPE.startswith("A100") else "h100"
    run_id = f"{time.strftime(f'diffumamba-paper-{gpu_slug}-repro-%Y%m%d-%H%M%S')}-{os.getpid()}"
    seq_lens = _parse_csv_ints(lengths)
    parsed_prompt_output_pairs = _parse_prompt_output_pairs(prompt_output_pairs)
    p_list = _parse_csv_ints(p_values)
    family_list = [item.strip() for item in families.split(",") if item.strip()]
    model_key_list = [item.strip() for item in model_keys.split(",") if item.strip()] or None
    computed_benchmark_max_seq_len = max(
        max(seq_lens),
        max((prompt_len + output_len) for prompt_len, output_len in parsed_prompt_output_pairs)
        if parsed_prompt_output_pairs
        else 0,
    )
    if benchmark_max_seq_len <= 0:
        benchmark_max_seq_len = computed_benchmark_max_seq_len
    elif benchmark_max_seq_len < computed_benchmark_max_seq_len:
        raise ValueError(
            f"benchmark_max_seq_len={benchmark_max_seq_len} is smaller than requested "
            f"max prompt/output length {computed_benchmark_max_seq_len}"
        )
    mamba_chunk_size_override = mamba_chunk_size if mamba_chunk_size > 0 else None
    calls = {}
    if parallel_rows:
        for family in family_list:
            family_model_keys = _select_model_keys_for_family(family, model_key_list)
            variants = _variants_for_family(family)
            selected_keys = family_model_keys or list(variants)
            missing = sorted(set(selected_keys).difference(variants))
            if missing:
                raise ValueError(f"unknown model key(s) for {family}: {missing}")
            work_items = (
                [(0, seq_len) for seq_len in seq_lens]
                if family in FIXED_WINDOW_FAMILIES
                else (parsed_prompt_output_pairs or [(0, seq_len) for seq_len in seq_lens])
            )
            for prompt_len, seq_len in work_items:
                for p in p_list:
                    for model_key in selected_keys:
                        call_key = f"{family}:{model_key}:p{p}:prompt{prompt_len}:out{seq_len}"
                        row_max_seq_len = (
                            benchmark_max_seq_len if shared_max_seq_len else max(seq_len, prompt_len + seq_len)
                        )
                        calls[call_key] = run_family.spawn(
                            family,
                            run_id,
                            [seq_len],
                            [(prompt_len, seq_len)]
                            if family not in FIXED_WINDOW_FAMILIES
                            else None,
                            [p],
                            size,
                            sample_block_size,
                            row_max_seq_len,
                            gdn_impl,
                            mamba_chunk_size_override,
                            mamba_backend,
                            warmup_runs,
                            measure_runs,
                            cuda_graphs,
                            [model_key],
                            stage_profile,
                            profile_inference,
                            sample_cached_denoise_cudagraphs,
                            sample_cached_denoise_stable_cudagraphs,
                            compile_sample_cached_denoise,
                            compile_denoiser,
                            attention_append_key_tile_threshold,
                            attention_append_key_tile_tokens,
                            attention_prealloc_append_cache,
                            model_parallel_devices,
                        )
    else:
        calls = {
            family: run_family.spawn(
                family,
                run_id,
                seq_lens,
                parsed_prompt_output_pairs
                if family not in FIXED_WINDOW_FAMILIES
                else None,
                p_list,
                size,
                sample_block_size,
                            benchmark_max_seq_len if shared_max_seq_len else 0,
                gdn_impl,
                mamba_chunk_size_override,
                mamba_backend,
                warmup_runs,
                measure_runs,
                cuda_graphs,
                _select_model_keys_for_family(family, model_key_list),
                stage_profile,
                profile_inference,
                sample_cached_denoise_cudagraphs,
                sample_cached_denoise_stable_cudagraphs,
                compile_sample_cached_denoise,
                compile_denoiser,
                attention_append_key_tile_threshold,
                attention_append_key_tile_tokens,
                attention_prealloc_append_cache,
                model_parallel_devices,
            )
            for family in family_list
        }
    print(
        json.dumps(
            {
                "event": "submitted",
                "run_id": run_id,
                "results_volume": RESULTS_VOLUME_NAME,
                "size": size,
                "lengths": seq_lens,
                "prompt_output_pairs": parsed_prompt_output_pairs,
                "benchmark_max_seq_len": benchmark_max_seq_len,
                "p_values": p_list,
                "families": family_list,
                "model_keys": model_key_list,
                "sample_block_size": sample_block_size,
                "gdn_impl": gdn_impl,
                "mamba_chunk_size_override": mamba_chunk_size_override,
                "mamba_backend": mamba_backend,
                "stage_profile": stage_profile,
                "profile_inference": profile_inference,
                "sample_cached_denoise_cudagraphs": sample_cached_denoise_cudagraphs,
                "sample_cached_denoise_stable_cudagraphs": sample_cached_denoise_stable_cudagraphs,
                "compile_sample_cached_denoise": compile_sample_cached_denoise,
                "compile_denoiser": compile_denoiser,
                "attention_append_key_tile_threshold": attention_append_key_tile_threshold,
                "attention_append_key_tile_tokens": attention_append_key_tile_tokens,
                "attention_prealloc_append_cache": attention_prealloc_append_cache,
                "parallel_rows": parallel_rows,
                "shared_max_seq_len": shared_max_seq_len,
                "benchmark_max_seq_len": benchmark_max_seq_len,
                "warmup_runs": warmup_runs,
                "measure_runs": measure_runs,
                "cuda_graphs": cuda_graphs,
                "model_parallel_devices": model_parallel_devices,
                "calls": {family: getattr(call, "object_id", None) for family, call in calls.items()},
            },
            indent=2,
        ),
        flush=True,
    )
    if not wait:
        return
    results = {}
    for family, call in calls.items():
        print(json.dumps({"event": "waiting", "family": family, "call_id": getattr(call, "object_id", None)}), flush=True)
        results[family] = call.get()
    print(json.dumps({"event": "complete", "results": results}, indent=2, sort_keys=True), flush=True)
