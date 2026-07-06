# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Planning utilities for block-parallel BDLM training.

This module intentionally does not implement a context-parallel attention
kernel.  It defines the block-worker and KV-owner schedule that such a kernel
must consume: active-block work is balanced with a dual-end assignment, while
clean-prefix K/V ownership remains sharded by context block.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Literal


ContextShardPolicy = Literal["round_robin", "contiguous"]


@dataclass(frozen=True)
class BlockParallelPlan:
    """A block-parallel schedule for one BDLM all-block training replica.

    `active_blocks_by_worker` assigns denoising losses L_b to block workers.
    `kv_blocks_by_context_rank` assigns clean-prefix K/V pages to context ranks.
    The two assignments are deliberately decoupled: a worker may compute an
    active block whose prefix K/V pages are owned by other context ranks.
    """

    num_blocks: int
    block_parallel_size: int
    context_parallel_size: int
    active_blocks_by_worker: tuple[tuple[int, ...], ...]
    kv_blocks_by_context_rank: tuple[tuple[int, ...], ...]

    @property
    def active_prefix_cost_by_worker(self) -> tuple[int, ...]:
        """Triangular prefix-read proxy for each block worker.

        Active block b reads b clean prefix blocks, so sum(block_index) is a
        simple architecture-independent load proxy.
        """

        return tuple(sum(blocks) for blocks in self.active_blocks_by_worker)

    @property
    def active_blocks_flat(self) -> tuple[int, ...]:
        return tuple(block for blocks in self.active_blocks_by_worker for block in blocks)

    @property
    def kv_blocks_flat(self) -> tuple[int, ...]:
        return tuple(block for blocks in self.kv_blocks_by_context_rank for block in blocks)

    @property
    def max_min_prefix_cost_gap(self) -> int:
        costs = self.active_prefix_cost_by_worker
        return max(costs) - min(costs) if costs else 0

    @property
    def kv_replication_factor(self) -> float:
        """Average physical copies per logical clean-prefix KV block.

        A context-parallel sharded cache should be exactly 1.0.  This property
        makes it easy to detect accidental replication in future schedulers.
        """

        if self.num_blocks == 0:
            return 0.0
        return len(self.kv_blocks_flat) / float(self.num_blocks)

    def validate(self) -> None:
        expected = tuple(range(self.num_blocks))
        if tuple(sorted(self.active_blocks_flat)) != expected:
            raise ValueError(
                "active block assignment must cover each block exactly once; "
                f"got {self.active_blocks_by_worker}"
            )
        if tuple(sorted(self.kv_blocks_flat)) != expected:
            raise ValueError(
                "KV block ownership must cover each block exactly once; "
                f"got {self.kv_blocks_by_context_rank}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "num_blocks": self.num_blocks,
            "block_parallel_size": self.block_parallel_size,
            "context_parallel_size": self.context_parallel_size,
            "active_blocks_by_worker": [list(blocks) for blocks in self.active_blocks_by_worker],
            "kv_blocks_by_context_rank": [list(blocks) for blocks in self.kv_blocks_by_context_rank],
            "active_prefix_cost_by_worker": list(self.active_prefix_cost_by_worker),
            "max_min_prefix_cost_gap": self.max_min_prefix_cost_gap,
            "kv_replication_factor": self.kv_replication_factor,
        }


def dual_end_block_order(num_blocks: int) -> tuple[int, ...]:
    """Return the block order 0, B-1, 1, B-2, ...

    Adjacent pairs have constant first-order prefix cost because block b has
    prefix length proportional to b.
    """

    if num_blocks < 0:
        raise ValueError("num_blocks must be non-negative")
    order: list[int] = []
    left = 0
    right = num_blocks - 1
    while left <= right:
        order.append(left)
        if left != right:
            order.append(right)
        left += 1
        right -= 1
    return tuple(order)


def assign_active_blocks_dual_end(num_blocks: int, num_workers: int) -> tuple[tuple[int, ...], ...]:
    """Assign active blocks with a DualPipe-style early/late pairing.

    The schedule treats (early, late) pairs as the scheduling unit.  Pair b and
    B-1-b has constant first-order prefix cost B-1, so round-robin pair
    placement gives exact balance whenever the number of pairs is divisible by
    the worker count.  Odd middle blocks are then placed greedily.
    """

    if num_workers <= 0:
        raise ValueError("num_workers must be positive")
    workers: list[list[int]] = [[] for _ in range(num_workers)]
    loads = [0 for _ in range(num_workers)]
    left = 0
    right = num_blocks - 1
    pair_index = 0
    while left < right:
        worker = pair_index % num_workers
        workers[worker].extend((left, right))
        loads[worker] += left + right
        left += 1
        right -= 1
        pair_index += 1
    if left == right:
        block = left
        worker = min(range(num_workers), key=lambda idx: (loads[idx], len(workers[idx]), idx))
        workers[worker].append(block)
        loads[worker] += block
    return tuple(tuple(blocks) for blocks in workers)


def assign_context_kv_blocks(
    num_blocks: int,
    context_parallel_size: int,
    *,
    policy: ContextShardPolicy = "round_robin",
) -> tuple[tuple[int, ...], ...]:
    """Assign clean-prefix KV ownership without replication."""

    if context_parallel_size <= 0:
        raise ValueError("context_parallel_size must be positive")
    owners: list[list[int]] = [[] for _ in range(context_parallel_size)]
    if policy == "round_robin":
        for block in range(num_blocks):
            owners[block % context_parallel_size].append(block)
    elif policy == "contiguous":
        base = num_blocks // context_parallel_size
        extra = num_blocks % context_parallel_size
        start = 0
        for rank in range(context_parallel_size):
            count = base + (1 if rank < extra else 0)
            owners[rank].extend(range(start, start + count))
            start += count
    else:
        raise ValueError(f"unsupported context shard policy {policy!r}")
    return tuple(tuple(blocks) for blocks in owners)


def build_dualpipe_context_parallel_plan(
    *,
    num_blocks: int,
    block_parallel_size: int,
    context_parallel_size: int | None = None,
    context_shard_policy: ContextShardPolicy = "round_robin",
) -> BlockParallelPlan:
    """Build a no-replication KV plan for block-parallel BDLM training."""

    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    if block_parallel_size <= 0:
        raise ValueError("block_parallel_size must be positive")
    cp_size = context_parallel_size if context_parallel_size is not None else block_parallel_size
    if cp_size <= 0:
        raise ValueError("context_parallel_size must be positive")
    plan = BlockParallelPlan(
        num_blocks=num_blocks,
        block_parallel_size=block_parallel_size,
        context_parallel_size=cp_size,
        active_blocks_by_worker=assign_active_blocks_dual_end(num_blocks, block_parallel_size),
        kv_blocks_by_context_rank=assign_context_kv_blocks(
            num_blocks,
            cp_size,
            policy=context_shard_policy,
        ),
    )
    plan.validate()
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a BDLM block/context-parallel execution plan.")
    parser.add_argument("--num-blocks", type=int, required=True)
    parser.add_argument("--block-parallel-size", type=int, required=True)
    parser.add_argument("--context-parallel-size", type=int)
    parser.add_argument("--context-shard-policy", choices=("round_robin", "contiguous"), default="round_robin")
    args = parser.parse_args()
    plan = build_dualpipe_context_parallel_plan(
        num_blocks=args.num_blocks,
        block_parallel_size=args.block_parallel_size,
        context_parallel_size=args.context_parallel_size,
        context_shard_policy=args.context_shard_policy,
    )
    print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
