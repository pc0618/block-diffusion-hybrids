# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TrainingObjective = Literal["masked_ce", "bd3lm"]
Variant = Literal[
    "ddit_attention",
    "ddit_attention_prefix_cache_v0",
    "diffumamba_h_partial_bwd",
    "diffumamba",
    "diffumamba_h",
]
DatasetKind = Literal["toy", "text", "hf", "fineweb", "fineweb_edu", "dclm"]
GdnImpl = Literal["auto", "naive", "fla"]
Precision = Literal["auto", "fp32", "fp16", "bf16"]
PositionEncoding = Literal["absolute", "rope"]


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and diffusion settings shared by training and inference."""

    vocab_size: int = 50_257
    mask_token_id: int = 50_257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    block_size: int = 128
    window_blocks: int = 8
    max_seq_len_override: int | None = None
    diffusion_steps: int = 8
    variant: Variant = "ddit_attention"
    attention_period: int = 4
    gdn_heads: int = 12
    gdn_impl: GdnImpl = "auto"
    gdn_value_multiplier: float = 1.0
    noise_aware_writes: bool = False
    activation_checkpointing: bool = False
    activation_checkpoint_every: int = 1
    active_state_loss_weight: float = 0.1
    active_budget_loss_weight: float = 0.01
    prefix_invariance_loss_weight: float = 0.0
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_chunk_size: int = 256
    timestep_embed_dim: int = 256
    use_timestep_conditioning: bool = True
    training_objective: TrainingObjective = "masked_ce"
    bd3lm_sampling_eps: float = 1e-3
    adaln_shift_cap: float = 0.0
    adaln_scale_cap: float = 0.0
    adaln_gate_cap: float = 0.0
    position_encoding: PositionEncoding = "absolute"
    rope_theta: float = 10_000.0
    all_block_objective: bool = False
    baseline_all_block_timestep_conditioning: bool = False
    hybrid_all_block_prefix_cache_training_v0: bool = False
    hybrid_all_block_chunk_size: int = 0
    hybrid_all_block_prefix_scan_chunk_blocks: int = 0

    def effective_attention_period(self) -> int:
        """Return the mixer cadence used by the current variant."""
        if self.variant in {
            "diffumamba_h",
            "diffumamba_h_partial_bwd",
        }:
            return 5
        return self.attention_period

    def uses_paper_hybrid_schedule(self, layer_idx: int) -> bool:
        """Return whether a layer should use attention for the 1:5 hybrid variants.

        The paper inserts one attention block every five Mamba blocks and starts
        with attention. That yields layers 0, 6, 12, ... using attention.
        """
        return layer_idx % (self.effective_attention_period() + 1) == 0

    def effective_mlp_ratio(self) -> float:
        """Return the variant-adjusted MLP ratio.

        DiffuMamba and DiffuMamba-H halve the MLP expansion relative to the
        attention-only baseline to keep parameter budgets comparable.
        """
        if self.variant in {
            "diffumamba",
            "diffumamba_h",
            "diffumamba_h_partial_bwd",
        }:
            return self.mlp_ratio * 0.5
        return self.mlp_ratio

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.block_size * self.window_blocks

    @property
    def max_context_tokens(self) -> int:
        return self.max_seq_len - self.block_size


@dataclass(frozen=True)
class DataConfig:
    """Dataset/tokenization settings for the training entrypoint."""

    dataset: DatasetKind = "toy"
    tokenizer: str = "auto"
    text_file: str | None = None
    hf_dataset: str | None = None
    hf_dataset_config: str | None = None
    hf_split: str = "train"
    hf_text_field: str = "text"
    max_examples: int | None = None
    streaming: bool = True
    shuffle_buffer: int = 10_000
    toy_size: int = 4096
    seed: int = 0
    seq_len_override: int | None = None


@dataclass(frozen=True)
class TrainConfig:
    """Optimizer, distributed, checkpointing, and logging settings."""

    out_dir: Path = Path("runs/block_diffusion_cuda")
    batch_size: int = 8
    grad_accum_steps: int = 1
    lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 2_000
    resume_lr_rewarmup_steps: int = 0
    resume_lr_rewarmup_start_factor: float = 1.0
    steps: int = 1_000
    log_every: int = 10
    eval_every: int = 0
    eval_batches: int = 32
    eval_max_examples: int = 1024
    save_every: int = 200
    save_final_checkpoint: bool = True
    sample_every: int = 0
    num_workers: int = 2
    grad_clip: float = 1.0
    check_finite: bool = True
    seed: int = 0
    device: str = "auto"
    compile: bool = True
    fused_adamw: bool = False
    bf16: bool = True
    precision: Precision = "auto"
    ddp: bool = True
    zero_stage: int = 0
    wandb_project: str | None = None
    wandb_run_name: str | None = None
    init_checkpoint: Path | None = None
    resume_checkpoint: Path | None = None
    init_checkpoint_step: int = 0
