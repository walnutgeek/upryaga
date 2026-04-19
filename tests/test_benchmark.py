# tests/test_benchmark.py
from __future__ import annotations

import pytest

from upryaga.benchmark.datasets import load_dataset_problems


@pytest.mark.slow
def test_load_gsm8k():
    problems = load_dataset_problems("gsm8k", split="test", limit=5)
    assert len(problems) == 5
    for p in problems:
        assert p.question
        assert "ground_truth" in p.metadata


@pytest.mark.slow
def test_load_math():
    problems = load_dataset_problems("math", split="test", limit=5)
    assert len(problems) == 5
    for p in problems:
        assert p.question
        assert "ground_truth" in p.metadata
