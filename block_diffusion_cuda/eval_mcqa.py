# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from .config import ModelConfig
from .data import _with_hf_retry
from .model import BlockDiffusionDenoiser
from .diffusion import BlockDiffusionObjective
from .train import resolve_device, resolve_precision

STANDARD_MCQA_TASKS = ("hellaswag", "piqa", "arc_easy", "arc_challenge", "boolq", "winogrande")
REASONING_MCQA_TASKS = (
    "mathqa",
    "aqua_rat",
    "bbh_boolean_expressions",
    "bbh_logical_deduction_three_objects",
    "bbh_date_understanding",
)
ALL_MCQA_TASKS = STANDARD_MCQA_TASKS + REASONING_MCQA_TASKS


def _model_config_from_mapping(raw: Any) -> ModelConfig:
    if isinstance(raw, ModelConfig):
        return raw
    if hasattr(raw, "__dataclass_fields__"):
        return ModelConfig(**asdict(raw))
    if isinstance(raw, dict):
        return ModelConfig(**raw)
    raise TypeError(f"unsupported model_config payload type: {type(raw).__name__}")


def _strip_state_dict_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = ("_orig_mod.", "module.", "_forward_module.")
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key.removeprefix(prefix)
                    changed = True
        cleaned[new_key] = value
    return cleaned


def _load_deepspeed_zero_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], ModelConfig]:
    try:
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    except Exception as exc:  # pragma: no cover - exercised in Modal where deepspeed is installed.
        raise RuntimeError(
            f"{path} looks like a DeepSpeed checkpoint directory, but deepspeed is unavailable"
        ) from exc

    checkpoint_dir = path.parent
    tag = path.name
    model_state_path = path / "mp_rank_00_model_states.pt"
    if not model_state_path.exists():
        raise FileNotFoundError(f"missing DeepSpeed model state file: {model_state_path}")
    model_state = torch.load(model_state_path, map_location="cpu", weights_only=False)
    client_state = model_state.get("client_state") if isinstance(model_state, dict) else None
    model_config = None
    if isinstance(client_state, dict) and client_state.get("model_config") is not None:
        model_config = _model_config_from_mapping(client_state["model_config"])
    if model_config is None:
        config_path = checkpoint_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"could not find model_config in DeepSpeed client_state and missing fallback config: {config_path}"
            )
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
        model_config = _model_config_from_mapping(config_payload["model"])

    state_dict = get_fp32_state_dict_from_zero_checkpoint(str(checkpoint_dir), tag=tag)
    state_dict = _strip_state_dict_prefixes(state_dict)
    return {key: value.to(device) for key, value in state_dict.items()}, model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MCQA tasks with block-diffusion pseudo-likelihood scoring.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--task",
        choices=ALL_MCQA_TASKS,
        required=True,
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-examples", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--tokenizer", default="gpt2")
    return parser.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> tuple[BlockDiffusionDenoiser, ModelConfig]:
    if path.is_dir():
        state_dict, model_config = _load_deepspeed_zero_checkpoint(path, device)
    else:
        payload = torch.load(path, map_location=device, weights_only=False)
        model_config = _model_config_from_mapping(payload["model_config"])
        state_dict = payload["model"]
    model = BlockDiffusionDenoiser(model_config).to(device)
    if os.environ.get("BLOCK_DIFFUSION_DEBUG_LOAD") == "1":
        print(
            json.dumps(
                {
                    "debug": "load_checkpoint",
                    "module_file": __file__,
                    "variant": model_config.variant,
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    state_dict = _strip_state_dict_prefixes(state_dict)
    model.load_state_dict(state_dict)
    model.eval()
    return model, model_config


def _load_dataset_with_fallback(
    path: str,
    config: str | None,
    split: str,
    *,
    default_split: str,
    fallback_splits: tuple[str, ...] = (),
):
    candidates: list[str] = []
    if split:
        candidates.append(split)
    candidates.append(default_split)
    candidates.extend(fallback_splits)
    unique_candidates = list(dict.fromkeys(item for item in candidates if item))
    last_error: Exception | None = None
    for candidate_split in unique_candidates:
        try:
            if config is None:
                return _with_hf_retry(
                    f"load_dataset({path}, split={candidate_split})",
                    lambda: load_dataset(path, split=candidate_split),
                )
            return _with_hf_retry(
                f"load_dataset({path}, {config}, split={candidate_split})",
                lambda: load_dataset(path, config, split=candidate_split),
            )
        except Exception as exc:
            last_error = exc
        try:
            if config is None:
                return _with_hf_retry(
                    f"load_dataset({path}, split={candidate_split}, trust_remote_code=True)",
                    lambda: load_dataset(path, split=candidate_split, trust_remote_code=True),
                )
            return _with_hf_retry(
                f"load_dataset({path}, {config}, split={candidate_split}, trust_remote_code=True)",
                lambda: load_dataset(path, config, split=candidate_split, trust_remote_code=True),
            )
        except TypeError:
            raise last_error
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"no dataset split candidates for {path!r}")


def _strip_choice_label(text: object) -> str:
    return re.sub(r"^\s*[A-Ea-e]\s*(?:\)|\.|:)\s*", "", str(text).strip()).strip()


def _parse_labeled_options(options: object) -> tuple[list[str], list[str]]:
    if isinstance(options, list):
        labels: list[str] = []
        texts: list[str] = []
        for idx, option in enumerate(options):
            option_text = str(option).strip()
            match = re.match(r"^\s*([A-Ea-e])\s*(?:\)|\.|:)\s*(.*)$", option_text)
            labels.append((match.group(1) if match else chr(ord("A") + idx)).upper())
            texts.append((match.group(2) if match else option_text).strip())
        return labels, texts

    option_text = str(options)
    matches = list(
        re.finditer(
            r"(?:^|[,;\n])\s*([A-Ea-e])\s*(?:\)|\.|:)\s*(.*?)(?=(?:[,;\n]\s*[A-Ea-e]\s*(?:\)|\.|:))|$)",
            option_text,
            flags=re.DOTALL,
        )
    )
    if matches:
        labels = [match.group(1).upper() for match in matches]
        texts = [match.group(2).strip(" ,;\n\t") for match in matches]
        if all(texts):
            return labels, texts

    parts = [part.strip() for part in re.split(r"\s*,\s*", option_text) if part.strip()]
    return [chr(ord("A") + idx) for idx in range(len(parts))], [_strip_choice_label(part) for part in parts]


def _target_letter(target: object, labels: list[str]) -> str:
    target_text = str(target).strip().upper()
    for label in labels:
        if re.search(rf"(?:\({re.escape(label)}\)|\b{re.escape(label)}\b)", target_text):
            return label
    if target_text:
        return target_text[0]
    raise ValueError("empty target")


def _build_reasoning_choices(choices: list[str]) -> list[str]:
    return [choice if choice[:1].isspace() else f" {choice}" for choice in choices]


def _parse_bbh_options(prompt: str) -> tuple[str, list[str], list[str]]:
    matches = list(
        re.finditer(
            r"(?m)^\s*(?:\(([A-Z])\)|([A-Z])[\).])\s+(.+?)\s*$",
            prompt,
        )
    )
    if not matches:
        return prompt.strip(), [], []
    labels = [(match.group(1) or match.group(2)).upper() for match in matches]
    choices = [match.group(3).strip() for match in matches]
    prompt_without_options = re.sub(
        r"(?m)^\s*(?:\([A-Z]\)|[A-Z][\).])\s+.+?\s*$",
        "",
        prompt,
    ).strip()
    return prompt_without_options or prompt.strip(), choices, labels


def task_dataset_and_choices(task: str, split: str):
    if task == "hellaswag":
        ds = _with_hf_retry("load_dataset(Rowan/hellaswag)", lambda: load_dataset("Rowan/hellaswag", split=split))

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt = row["ctx"].strip()
            choices = [ending.strip() for ending in row["endings"]]
            return prompt, choices, int(row["label"])

        return ds, build

    if task == "piqa":
        # `piqa` itself remains script-backed in newer `datasets` releases. This mirror is plain Arrow/Parquet and keeps
        # the original fields we need for multiple-choice scoring.
        ds = _with_hf_retry("load_dataset(gimmaru/piqa)", lambda: load_dataset("gimmaru/piqa", split=split))

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt = row["goal"].strip()
            choices = [row["sol1"].strip(), row["sol2"].strip()]
            return prompt, choices, int(row["label"])

        return ds, build

    if task in {"arc_easy", "arc_challenge"}:
        config = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = _with_hf_retry(
            f"load_dataset(allenai/ai2_arc, {config})",
            lambda: load_dataset("allenai/ai2_arc", config, split=split),
        )

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt = row["question"].strip()
            labels = row["choices"]["label"]
            texts = [choice.strip() for choice in row["choices"]["text"]]
            answer = row["answerKey"]
            answer_idx = labels.index(answer)
            return prompt, texts, answer_idx

        return ds, build

    if task == "boolq":
        ds = _with_hf_retry("load_dataset(google/boolq)", lambda: load_dataset("google/boolq", split=split))

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt = f"{row['passage'].strip()}\nQuestion: {row['question'].strip()}\nAnswer:"
            choices = [" no", " yes"]
            return prompt, choices, int(row["answer"])

        return ds, build

    if task == "winogrande":
        ds = _with_hf_retry(
            "load_dataset(allenai/winogrande, winogrande_xl)",
            lambda: load_dataset("allenai/winogrande", "winogrande_xl", split=split),
        )

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            sentence = row["sentence"]
            prefix, suffix = sentence.split("_")
            choices = [row["option1"] + suffix, row["option2"] + suffix]
            prompt = prefix
            return prompt, choices, int(row["answer"]) - 1

        return ds, build

    if task == "mathqa":
        ds = _load_dataset_with_fallback("math_qa", None, split, default_split="validation", fallback_splits=("test",))

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            labels, choices = _parse_labeled_options(row["options"])
            answer = str(row["correct"]).strip().upper()
            prompt = f"Problem: {str(row['Problem']).strip()}\nAnswer:"
            return prompt, _build_reasoning_choices(choices), labels.index(answer)

        return ds, build

    if task == "aqua_rat":
        ds = _load_dataset_with_fallback(
            "deepmind/aqua_rat",
            "raw",
            split,
            default_split="validation",
            fallback_splits=("test",),
        )

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            labels, choices = _parse_labeled_options(row["options"])
            answer = str(row["correct"]).strip().upper()
            prompt = f"Question: {str(row['question']).strip()}\nAnswer:"
            return prompt, _build_reasoning_choices(choices), labels.index(answer)

        return ds, build

    if task == "bbh_boolean_expressions":
        ds = _load_dataset_with_fallback(
            "lukaemon/bbh",
            "boolean_expressions",
            split,
            default_split="test",
            fallback_splits=("validation", "train"),
        )

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt = f"{str(row['input']).strip()}\nAnswer:"
            target = str(row["target"]).strip().lower()
            return prompt, [" false", " true"], int("true" in target)

        return ds, build

    if task in {"bbh_logical_deduction_three_objects", "bbh_date_understanding"}:
        config = task.removeprefix("bbh_")
        ds = _load_dataset_with_fallback(
            "lukaemon/bbh",
            config,
            split,
            default_split="test",
            fallback_splits=("validation", "train"),
        )

        def build(row: dict[str, Any]) -> tuple[str, list[str], int]:
            prompt, choices, labels = _parse_bbh_options(str(row["input"]))
            target = _target_letter(row["target"], labels or ["A", "B", "C", "D", "E"])
            if not choices:
                labels = ["A", "B", "C", "D", "E"]
                choices = labels
            return f"{prompt}\nAnswer:", _build_reasoning_choices(choices), labels.index(target)

        return ds, build

    raise ValueError(f"unsupported task {task}")


def blockwise_score(
    model: BlockDiffusionDenoiser,
    model_config: ModelConfig,
    *,
    prefix_tokens: list[int],
    target_tokens: list[int],
    device: torch.device,
    precision: str,
    diffusion_score_mode: str = "final_t0",
    score_seed: int = 0,
    max_context_tokens: int | None = None,
) -> float:
    if not target_tokens:
        return 0.0
    if diffusion_score_mode not in {"final_t0", "reverse_chain_argmax"}:
        raise ValueError(f"unsupported diffusion_score_mode {diffusion_score_mode!r}")
    autocast_enabled, autocast_dtype = resolve_precision(
        type("TrainLike", (), {"precision": precision, "bf16": precision in {"auto", "bf16"}})(),
        device,
    )
    total_logprob = 0.0
    mask_id = model_config.mask_token_id
    context = list(prefix_tokens)
    block_size = model_config.block_size
    effective_max_context_tokens = model_config.max_context_tokens
    if max_context_tokens is not None and max_context_tokens > 0:
        effective_max_context_tokens = min(effective_max_context_tokens, max_context_tokens)
    objective = BlockDiffusionObjective(model_config)
    generator = torch.Generator(device=device)
    generator.manual_seed(score_seed)

    with torch.inference_mode():
        for start in range(0, len(target_tokens), block_size):
            block = target_tokens[start : start + block_size]
            context_slice = context[-effective_max_context_tokens:]
            context_tensor = torch.tensor(context_slice, dtype=torch.long, device=device).unsqueeze(0)
            noisy = torch.full((1, len(block)), fill_value=mask_id, dtype=torch.long, device=device)
            final_logits = None
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                if diffusion_score_mode == "final_t0":
                    timesteps = torch.zeros(1, dtype=torch.long, device=device)
                    final_logits = model(context_tensor, noisy, timesteps)
                else:
                    current = noisy
                    for step in reversed(range(model_config.diffusion_steps)):
                        timesteps = torch.full((1,), step, dtype=torch.long, device=device)
                        logits = model(context_tensor, current, timesteps)
                        if step == 0:
                            final_logits = logits
                            break
                        sampled = torch.nan_to_num(
                            logits.float(),
                            nan=0.0,
                            posinf=1.0e4,
                            neginf=-1.0e4,
                        ).argmax(dim=-1)
                        next_t = torch.full((1,), step - 1, dtype=torch.float32, device=device)
                        remask_prob = objective.schedule.move_chance(
                            (next_t + 1.0) / float(model_config.diffusion_steps)
                        ).unsqueeze(-1)
                        remask = torch.rand(sampled.shape, generator=generator, device=device) < remask_prob
                        current = sampled.masked_fill(remask, mask_id)
            if final_logits is None:
                raise RuntimeError("diffusion scorer did not produce logits")
            block_targets = torch.tensor(block, dtype=torch.long, device=device).unsqueeze(0)
            score_logits = torch.nan_to_num(
                final_logits[:, : len(block), :].float(),
                nan=0.0,
                posinf=1.0e4,
                neginf=-1.0e4,
            )
            log_probs = F.log_softmax(score_logits, dim=-1)
            total_logprob += log_probs.gather(-1, block_targets.unsqueeze(-1)).sum().item()
            context.extend(block)
    return total_logprob


def _deterministic_remask_mask(*, batch: int, block_len: int, remask_prob: torch.Tensor, device: torch.device) -> torch.Tensor:
    positions = torch.arange(block_len, device=device, dtype=torch.long)
    # A fixed integer hash avoids always revealing the same contiguous suffix.
    hashed = (positions * 1103515245 + 12345).remainder(1_000_003).to(dtype=torch.float32) / 1_000_003.0
    return hashed.unsqueeze(0).expand(batch, -1) < remask_prob.to(device=device).view(batch, 1)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, model_config = load_checkpoint(args.checkpoint, device)
    dataset, builder = task_dataset_and_choices(args.task, args.split)

    correct = 0
    total = 0
    results: list[dict[str, Any]] = []
    for row in dataset:
        prompt, choices, label = builder(row)
        prefix_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        scores = []
        for choice in choices:
            choice_tokens = tokenizer(choice, add_special_tokens=False)["input_ids"]
            score = blockwise_score(
                model,
                model_config,
                prefix_tokens=prefix_tokens,
                target_tokens=choice_tokens,
                device=device,
                precision=args.precision,
            )
            scores.append(score)
        pred = max(range(len(scores)), key=lambda idx: scores[idx])
        correct += int(pred == label)
        total += 1
        results.append({"scores": scores, "pred": pred, "label": label})
        if total >= args.max_examples:
            break

    summary = {
        "task": args.task,
        "split": args.split,
        "max_examples": args.max_examples,
        "checkpoint": str(args.checkpoint),
        "accuracy": correct / max(total, 1),
        "num_examples": total,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
