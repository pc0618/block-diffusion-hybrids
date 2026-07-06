# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate MCQA eval JSONs into a markdown table.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    by_variant: dict[str, dict[str, float]] = defaultdict(dict)
    tasks: set[str] = set()
    for path in sorted(args.results_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if not isinstance(payload, dict):
            continue
        if "task" not in payload or "accuracy" not in payload or "checkpoint" not in payload:
            continue
        variant = Path(payload["checkpoint"]).parent.name
        task = payload["task"]
        by_variant[variant][task] = float(payload["accuracy"])
        tasks.add(task)

    ordered_tasks = sorted(tasks)
    lines = [
        "| Variant | " + " | ".join(ordered_tasks) + " | Average |",
        "| --- | " + " | ".join(["---:"] * len(ordered_tasks)) + " | ---: |",
    ]
    for variant in sorted(by_variant):
        scores = [by_variant[variant].get(task) for task in ordered_tasks]
        average = sum(score for score in scores if score is not None) / max(sum(score is not None for score in scores), 1)
        score_cells = [f"{score:.4f}" if score is not None else "" for score in scores]
        lines.append(f"| {variant} | " + " | ".join(score_cells) + f" | {average:.4f} |")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
