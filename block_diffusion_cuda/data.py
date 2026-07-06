# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import os
import random
import sys
import time

import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .config import DataConfig, ModelConfig


def _startup_debug(event: str, **payload: object) -> None:
    if os.environ.get("BDLM_STARTUP_DEBUG", "") != "1":
        return
    record = {"event": event, **payload}
    print(record, file=sys.stderr, flush=True)


class PackedTokenDataset(Dataset[torch.Tensor]):
    def __init__(self, tokens: torch.Tensor, seq_len: int):
        if tokens.ndim != 1:
            raise ValueError("tokens must be 1D")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        usable = (tokens.numel() // seq_len) * seq_len
        if usable < seq_len:
            raise ValueError(f"need at least {seq_len} tokens, got {tokens.numel()}")
        self.tokens = tokens[:usable].view(-1, seq_len)

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tokens[idx]


class ToyTokenDataset(Dataset[torch.Tensor]):
    def __init__(self, *, size: int, seq_len: int, vocab_size: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(0, vocab_size, (size, seq_len), generator=generator)

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tokens[idx]


class StreamingTokenBlockDataset(IterableDataset[torch.Tensor]):
    def __init__(
        self,
        *,
        text_source: Callable[[], Iterable[str]],
        tokenizer: object,
        seq_len: int,
        eos_token_id: int,
        rank: int,
        world_size: int,
        max_examples: int | None,
    ):
        super().__init__()
        self.text_source = text_source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_token_id = eos_token_id
        self.rank = rank
        self.world_size = world_size
        self.max_examples = max_examples

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers
        shard_count = self.world_size * num_workers
        shard_index = self.rank * num_workers + worker_id

        buffer: list[int] = []
        seen = 0
        for example_index, text in enumerate(self.text_source()):
            if self.max_examples is not None and seen >= self.max_examples:
                break
            if example_index % shard_count != shard_index:
                continue
            if not isinstance(text, str) or not text:
                continue
            encoded = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            if not encoded:
                continue
            buffer.extend(encoded)
            buffer.append(self.eos_token_id)
            seen += 1
            while len(buffer) >= self.seq_len:
                sample = torch.tensor(buffer[: self.seq_len], dtype=torch.long)
                del buffer[: self.seq_len]
                yield sample


@dataclass(frozen=True)
class LoadedData:
    dataset: Dataset[torch.Tensor] | IterableDataset[torch.Tensor]
    tokenizer: object | None = None
    is_streaming: bool = False


def _load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


def _resolve_tokenizer_name(data_config: DataConfig) -> str:
    if data_config.tokenizer != "auto":
        return data_config.tokenizer
    if data_config.dataset in {"fineweb", "fineweb_edu", "dclm"}:
        return "gpt2"
    return "gpt2"


def _resolve_hf_dataset(data_config: DataConfig) -> tuple[str, str | None, str]:
    if data_config.dataset == "fineweb":
        return "HuggingFaceFW/fineweb", data_config.hf_dataset_config or "sample-10BT", "text"
    if data_config.dataset == "fineweb_edu":
        return "HuggingFaceFW/fineweb-edu", data_config.hf_dataset_config or "sample-10BT", "text"
    if data_config.dataset == "dclm":
        return (
            data_config.hf_dataset or "mlfoundations/dclm-baseline-1.0-parquet",
            data_config.hf_dataset_config,
            data_config.hf_text_field or "text",
        )
    if data_config.dataset == "hf":
        if data_config.hf_dataset is None:
            raise ValueError("hf dataset requires --hf-dataset")
        return data_config.hf_dataset, data_config.hf_dataset_config, data_config.hf_text_field
    raise ValueError(f"dataset {data_config.dataset!r} is not a Hugging Face dataset alias")


def _hf_retry_config() -> tuple[int, float, float]:
    attempts = int(os.environ.get("BDLM_HF_RETRY_ATTEMPTS", "12"))
    base_sleep = float(os.environ.get("BDLM_HF_RETRY_BASE_SLEEP_SECONDS", "5"))
    max_sleep = float(os.environ.get("BDLM_HF_RETRY_MAX_SLEEP_SECONDS", "300"))
    return max(1, attempts), max(0.0, base_sleep), max(base_sleep, max_sleep)


def _is_transient_hf_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}"
    lower = text.lower()
    patterns = (
        "429 too many requests",
        "too many requests",
        "rate limit",
        "retry-after",
        "retry after",
        "503 service unavailable",
        "500 internal server error",
        "502 bad gateway",
        "504 gateway timeout",
        "timeout",
        "timed out",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
        "internal error",
        "server error",
        "remote end closed connection",
        "max retries exceeded",
    )
    return any(pattern in lower for pattern in patterns)


def _with_hf_retry(label: str, fn: Callable[[], object]) -> object:
    attempts, base_sleep, max_sleep = _hf_retry_config()
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not _is_transient_hf_error(exc):
                raise
            sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1)))
            sleep_s *= random.uniform(0.75, 1.25)
            print(
                (
                    f"[hf-retry] transient Hugging Face failure in {label} "
                    f"attempt={attempt}/{attempts} sleep={sleep_s:.1f}s "
                    f"err={type(exc).__name__}: {exc}"
                ),
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"unreachable retry state for {label}")


def _build_streaming_dataset(
    *,
    data_config: DataConfig,
    model_config: ModelConfig,
    tokenizer: object,
    rank: int,
    world_size: int,
) -> LoadedData:
    _startup_debug("streaming_dataset_enter", rank=rank, world_size=world_size, dataset=data_config.dataset)
    t0 = time.time()
    from datasets import load_dataset
    _startup_debug("streaming_dataset_after_import_datasets", seconds=time.time() - t0)

    dataset_name, dataset_config, text_field = _resolve_hf_dataset(data_config)
    eos_token_id = tokenizer.eos_token_id or 0
    _startup_debug(
        "streaming_dataset_before_block_dataset",
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        text_field=text_field,
        eos_token_id=eos_token_id,
    )

    def build_stream():
        ds = _with_hf_retry(
            f"load_dataset({dataset_name}, streaming=True)",
            lambda: load_dataset(dataset_name, dataset_config, split=data_config.hf_split, streaming=True),
        )
        if data_config.shuffle_buffer > 0:
            ds = _with_hf_retry(
                f"shuffle({dataset_name}, buffer_size={data_config.shuffle_buffer})",
                lambda: ds.shuffle(seed=data_config.seed, buffer_size=data_config.shuffle_buffer),
            )
        return ds

    def text_source() -> Iterable[str]:
        resume_rows = 0
        consecutive_failures = 0
        backoff_s = 2.0
        while True:
            try:
                ds = build_stream()
                if resume_rows > 0:
                    if hasattr(ds, "skip"):
                        ds = ds.skip(resume_rows)
                    else:
                        iterator = iter(ds)
                        for _ in range(resume_rows):
                            next(iterator)
                        ds = iterator
                for row in ds:
                    resume_rows += 1
                    consecutive_failures = 0
                    backoff_s = 2.0
                    yield row[text_field]
                return
            except Exception as exc:
                if not _is_transient_hf_error(exc) or consecutive_failures >= 20:
                    raise
                consecutive_failures += 1
                print(
                    (
                        f"[stream-retry] transient HF streaming failure after row={resume_rows} "
                        f"retry={consecutive_failures} sleep={backoff_s:.1f}s err={type(exc).__name__}: {exc}"
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(backoff_s)
                backoff_s = min(backoff_s * 2.0, 60.0)

    dataset = StreamingTokenBlockDataset(
        text_source=text_source,
        tokenizer=tokenizer,
        seq_len=data_config.seq_len_override or model_config.max_seq_len,
        eos_token_id=eos_token_id,
        rank=rank,
        world_size=world_size,
        max_examples=data_config.max_examples,
    )
    _startup_debug("streaming_dataset_exit", seconds=time.time() - t0)
    return LoadedData(dataset=dataset, tokenizer=tokenizer, is_streaming=True)


def build_dataset(
    data_config: DataConfig,
    model_config: ModelConfig,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> LoadedData:
    _startup_debug(
        "build_dataset_enter",
        rank=rank,
        world_size=world_size,
        dataset=data_config.dataset,
        streaming=data_config.streaming,
    )
    seq_len = data_config.seq_len_override or model_config.max_seq_len
    if data_config.dataset == "toy":
        _startup_debug("build_dataset_toy", seq_len=seq_len, size=data_config.toy_size)
        return LoadedData(
            dataset=ToyTokenDataset(
                size=data_config.toy_size,
                seq_len=seq_len,
                vocab_size=model_config.vocab_size,
                seed=data_config.seed,
            )
        )

    t0 = time.time()
    _startup_debug("build_dataset_before_import_tokenizer")
    from transformers import AutoTokenizer
    _startup_debug("build_dataset_after_import_tokenizer", seconds=time.time() - t0)

    tokenizer_name = _resolve_tokenizer_name(data_config)
    t1 = time.time()
    _startup_debug("build_dataset_before_tokenizer_load", tokenizer_name=tokenizer_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    _startup_debug("build_dataset_after_tokenizer_load", seconds=time.time() - t1)
    # We tokenize raw documents and pack them ourselves, so the tokenizer's
    # built-in sequence limit warning is not useful here and adds noise.
    tokenizer.model_max_length = max(int(tokenizer.model_max_length), 1_000_000)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError(f"tokenizer {tokenizer_name!r} must expose an eos token or pad token")
        tokenizer.pad_token = tokenizer.eos_token
    if data_config.dataset in {"hf", "fineweb", "fineweb_edu", "dclm"} and data_config.streaming:
        _startup_debug("build_dataset_before_streaming_return")
        return _build_streaming_dataset(
            data_config=data_config,
            model_config=model_config,
            tokenizer=tokenizer,
            rank=rank,
            world_size=world_size,
        )

    texts: list[str]
    if data_config.dataset == "text":
        if data_config.text_file is None:
            raise ValueError("text dataset requires --text-file")
        texts = [_load_text_file(data_config.text_file)]
    elif data_config.dataset in {"hf", "fineweb", "fineweb_edu", "dclm"}:
        from datasets import load_dataset

        dataset_name, dataset_config, text_field = _resolve_hf_dataset(data_config)
        ds = _with_hf_retry(
            f"load_dataset({dataset_name}, streaming=False)",
            lambda: load_dataset(dataset_name, dataset_config, split=data_config.hf_split),
        )
        limit = data_config.max_examples or len(ds)
        texts = [ds[i][text_field] for i in range(min(limit, len(ds)))]
    else:
        raise ValueError(f"unsupported dataset kind {data_config.dataset!r}")

    token_ids: list[int] = []
    eos_id = tokenizer.eos_token_id or 0
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids.extend(encoded)
        token_ids.append(eos_id)

    tokens = torch.tensor(token_ids, dtype=torch.long)
    return LoadedData(dataset=PackedTokenDataset(tokens, seq_len), tokenizer=tokenizer, is_streaming=False)
