# src/upryaga/benchmark/datasets.py
from __future__ import annotations

import re
from typing import Any

from datasets import load_dataset  # pyright: ignore

from upryaga.types import Problem


def load_dataset_problems(
    name: str, split: str = "test", limit: int | None = None
) -> list[Problem]:
    if name == "gsm8k":
        return _load_gsm8k(split, limit)
    elif name == "math":
        return _load_math(split, limit)
    else:
        raise ValueError(f"Unknown dataset: {name}. Supported: gsm8k, math")


def _load_gsm8k(split: str, limit: int | None) -> list[Problem]:
    ds = load_dataset("openai/gsm8k", "main", split=split)  # pyright: ignore
    problems: list[Problem] = []
    for _row in ds:  # pyright: ignore
        row: dict[str, Any] = _row  # pyright: ignore
        # GSM8K answer format: "#### <number>"
        answer_text: str = row["answer"]
        match = re.search(r"####\s*(.+)", answer_text)
        ground_truth = match.group(1).strip() if match else answer_text.strip()

        problems.append(
            Problem(
                question=row["question"],
                metadata={
                    "ground_truth": ground_truth,
                    "dataset": "gsm8k",
                    "full_answer": answer_text,
                },
            )
        )
        if limit and len(problems) >= limit:
            break
    return problems


def _load_math(split: str, limit: int | None) -> list[Problem]:
    ds = load_dataset("hendrycks/competition_math", split=split)  # pyright: ignore
    problems: list[Problem] = []
    for _row in ds:  # pyright: ignore
        row: dict[str, Any] = _row  # pyright: ignore
        # MATH answer is in \boxed{...}
        solution_text: str = row["solution"]
        match = re.search(r"\\boxed\{([^}]+)\}", solution_text)
        ground_truth = match.group(1).strip() if match else solution_text.strip()

        problems.append(
            Problem(
                question=row["problem"],
                metadata={
                    "ground_truth": ground_truth,
                    "dataset": "math",
                    "level": row.get("level", ""),
                    "type": row.get("type", ""),
                    "full_solution": solution_text,
                },
            )
        )
        if limit and len(problems) >= limit:
            break
    return problems
