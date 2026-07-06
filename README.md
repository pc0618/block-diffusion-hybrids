# Training Hybrid Block Diffusion Language Models with Partial Bidirectionality

This repository contains the code we used for the paper _Training Hybrid Block
Diffusion Language Models with Partial Bidirectionality_. We study whether the
long-context systems benefits of block diffusion can be combined with
Mamba-attention hybrids without giving up the native prefix-cache interface that
makes block diffusion attractive at inference time. DiffuMamba-H is a
full-sequence masked diffusion language model with hybrid attention and Mamba
layers introduced by Singh et al. (2026). Our main model, BDLM Mamba-H, keeps
the DiffuMamba-H hybrid schedule of interleaving attention and Mamba layers, but
changes the Mamba semantics for block diffusion: the forward Mamba state is a
prefix cache over completed blocks, while the reverse Mamba scan is restricted
to the active denoising block. This gives the model local bidirectional mixing
inside each generated block and a reusable prefix state across blocks.

In the paper, we show that BDLM Mamba-H reaches the best 87M validation
perplexity in our DCLM learning-rate sweep, stays competitive with BDLM
attention at 350M scale, and scales much more favorably for long-context cached
inference. At 65K generated tokens, BDLM Mamba-H reaches 19.7x the throughput of
full-sequence DiffuMamba-H. At 262K tokens, it reaches 3.7x the throughput of
BDLM attention.

## Acknowledgements

We gratefully acknowledge Modal Labs for generously supporting this work with a
Modal for Academics compute grant.

## Citation

The arXiv entry is forthcoming. For now, please cite the repository or use this
placeholder:

```bibtex
@misc{chaturvedi2026traininghybridbdlm,
  title        = {Training Hybrid Block Diffusion Language Models with Partial Bidirectionality},
  author       = {Chaturvedi, Pranshu and Shroff, Parth and Suresh, Tarun and Kang, Hangoo and Wen, Kaiyue},
  year         = {2026},
  eprint       = {ARXIV_ID_PLACEHOLDER},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url          = {https://arxiv.org/abs/ARXIV_ID_PLACEHOLDER}
}
```

## What Is In This Repo

We keep the release focused on the experiments in the paper:

- full-sequence masked diffusion baselines;
- BDLM attention with native block KV caching;
- full-sequence DiffuMamba-H;
- BDLM Mamba-H with partial bidirectionality and native Mamba prefix caching;
- memory-safe tiled linear cross-entropy for large-vocabulary training;
- Modal launchers for the 87M sweep, 350M scale-up, validation, and inference
  throughput runs;
- standalone scripts for local or cluster command generation.

The default recipe uses DCLM streaming document packing, GPT-2 tokenization,
8192-token training sequences, RoPE capacity 262144, block size 256 for BDLM
rows, 16 diffusion steps, BF16, ZeRO-2 for multi-GPU training, and tiled
cross-entropy enabled.

## Key Results

### 87M DCLM Sweep

We train four architectures over a five-learning-rate DCLM sweep at 87M scale.
Each run uses 19,074 optimizer steps, global batch 32, 8192-token sequences, and
5.00B DCLM tokens. We select each architecture by C4-en diffusion-NELBO
perplexity.

| Model | Best LR | C4 PPL | Paloma C4 PPL | MCQA |
| --- | ---: | ---: | ---: | ---: |
| BDLM Mamba-H | `8e-3` | **61.59** | **58.48** | 35.58 |
| BDLM attention | `4e-3` | 76.46 | 70.81 | 36.31 |
| Full-sequence DiffuMamba-H | `4e-3` | 83.73 | 80.42 | 37.32 |
| Full-sequence attention | `8e-3` | 87.64 | 83.25 | 35.03 |

The 87M sweep is the main validation result: BDLM Mamba-H gives the best C4 and
Paloma perplexity among the four architectures we train.

### 350M BDLM Scale-Up

We scale the two BDLM rows to roughly 350M parameters using a Complete(d)P-style
learning-rate transfer rule. Both models use no timestep conditioning,
8192-token training sequences, global batch 64, 2,000 warmup steps, and 17.65B
DCLM tokens.

| Model | Params | LR | C4 PPL | Paloma C4 PPL | MCQA |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDLM attention | 353.03M | `1.229e-3` | **36.97** | **36.14** | 41.28 |
| BDLM Mamba-H | 350.97M | `2.647e-3` | 38.24 | 36.81 | **43.29** |

At 350M, BDLM Mamba-H stays in the same validation-quality range as BDLM
attention while preserving the native long-context cache that drives the
inference result.

### Long-Context Inference

We measure inference throughput with randomly initialized 350M-class models,
batch size 1, block size 256 for BDLM rows, 16 denoising steps per block, BF16,
5 warmup iterations, and 15 measured iterations.

We report two ladders:

- all four architectures from 256 through 65K generated tokens;
- the native BDLM cached rows through 262K generated tokens.

The main systems result is that BDLM Mamba-H becomes increasingly favorable as
the context grows. It reaches 19.7x the throughput of full-sequence
DiffuMamba-H at 65K generated tokens and 3.7x the throughput of BDLM attention
at 262K generated tokens.

## Setup

Install the local dependencies needed for command generation and Modal
submission:

```bash
python -m pip install --upgrade pip
python -m pip install modal
modal setup
```

Set credentials before launching jobs. `WANDB_API_KEY` is used for training
logs. `HF_TOKEN` is used for gated evaluation datasets such as Paloma and may
also be needed for DCLM access.

```bash
export WANDB_API_KEY="<wandb-key>"
export HF_TOKEN="<hf-token>"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
```

The Modal scripts also try to read `~/.netrc` for W&B and
`~/.cache/huggingface/token` for Hugging Face if these variables are not set.

## Training

The main Modal training entrypoint is
`scripts/modal_train_87m_baseline_time_estimates.py`. We use `.spawn()` in the
submit wrappers so detached Modal apps keep running if the local client exits.

Paper-facing wrappers:

- `scripts/submit_paper_87m_no_timestep_sweep.sh`: four architectures x five
  learning rates at 87M;
- `scripts/submit_paper_87m_timestep_4e3.sh`: 87M timestep-conditioning
  comparison at LR `4e-3`;
- `scripts/submit_paper_350m_no_timestep_scaleup.sh`: 350M BDLM attention and
  BDLM Mamba-H scale-up rows.

Dry-run the 87M sweep:

```bash
bash scripts/submit_paper_87m_no_timestep_sweep.sh dry-run
```

Submit the 87M sweep:

```bash
bash scripts/submit_paper_87m_no_timestep_sweep.sh submit
```

Submit the 350M BDLM scale-up:

```bash
bash scripts/submit_paper_350m_no_timestep_scaleup.sh submit
```

## Validation

Use `scripts/modal_validate_completed_87m_dclm_suite.py` for the paper
validation suite. It evaluates C4/Paloma diffusion-NELBO perplexity, bits per
byte, masked accuracy, and pseudo-likelihood multiple-choice QA.

```bash
BDLM_COMPLETED_VALIDATE_RUN_VOLUME=bdlm-87m-dclm-release \
BDLM_COMPLETED_VALIDATE_RESULT_ROOT=validation/release_max256 \
modal run --detach scripts/modal_validate_completed_87m_dclm_suite.py \
  --max-examples 256
```

To validate selected runs:

```bash
modal run --detach scripts/modal_validate_completed_87m_dclm_suite.py \
  --tags bdlm_attention_lr4e-3,bdlm_mamba2_h_partial_bwd_exact_lr8e-3 \
  --max-examples 256
```

## Inference Throughput

Submit the A100 inference ladders used in the paper:

```bash
bash scripts/submit_paper_inference_a100.sh submit
```

This covers:

- all four architectures from 256 through 65K generated tokens;
- native BDLM cached rows from 131K through 262K generated tokens.

The underlying Modal entrypoint is
`scripts/modal_reproduce_diffumamba_paper_h100.py`. Despite the filename, it
supports both A100 and H100 execution.

For a local or cluster run, use the standalone benchmark:

```bash
python scripts/benchmark_paper_inference.py \
  --scale colm_350m \
  --models all \
  --lengths 256,512,1024,2048,4096,8192,16384,32768,65536 \
  --extended-block-lengths 131072,204800,262144 \
  --block-size 256 \
  --diffusion-steps 16 \
  --batch-size 1 \
  --precision bf16 \
  --warmup-runs 5 \
  --measure-runs 15 \
  --out-dir results/inference_throughput/colm_350m
```

## Standalone Training Commands

The standalone command generator is useful for debugging and for launching on a
non-Modal cluster.

Generate 87M training commands:

```bash
python scripts/train_paper_models.py \
  configs/training/87m_2gpu_dclm.json \
  --write-shell runs/paper_training/launch_87m_2gpu_dclm.sh \
  --metadata-json runs/paper_training/launch_87m_2gpu_dclm.json
```

Generate 350M training commands:

```bash
python scripts/train_paper_models.py \
  configs/training/350m_8gpu_dclm.json \
  --write-shell runs/paper_training/launch_350m_8gpu_dclm.sh \
  --metadata-json runs/paper_training/launch_350m_8gpu_dclm.json
```

## Code Map

- `block_diffusion_cuda/train.py`: training loop, distributed setup, and loss
  plumbing.
- `block_diffusion_cuda/model.py`: model definitions, attention masks, prefix
  cache construction, and cached block denoising.
- `block_diffusion_cuda/diffusion.py`: diffusion corruption, all-block
  objective construction, training losses, and sampling loops.
- `block_diffusion_cuda/layers.py`: attention, RoPE, Mamba mixers, and
  cache-aware mixer kernels.
- `block_diffusion_cuda/bd3lm_validation.py`: BD3LM/MDLM-compatible validation
  helpers.
- `block_diffusion_cuda/tiled_cross_entropy.py`: memory-safe final LM-head
  cross-entropy.
- `block_diffusion_cuda/bench_bdlm_infer.py`: inference benchmark runtime.
- `scripts/modal_train_87m_baseline_time_estimates.py`: Modal training
  launcher.
- `scripts/modal_validate_completed_87m_dclm_suite.py`: Modal validation
  launcher.
- `scripts/modal_reproduce_diffumamba_paper_h100.py`: Modal inference
  launcher.
- `configs/training/*.json`: standalone 87M and 350M training configs.
- `tests/`: regression tests for objectives, validation, cache behavior, and
  tiled CE.
