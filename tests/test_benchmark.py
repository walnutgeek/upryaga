# tests/test_benchmark.py
from __future__ import annotations

import pytest

from upryaga.benchmark.datasets import load_dataset_problems
from upryaga.benchmark.metrics import BenchmarkResult, ProblemResult
from upryaga.benchmark.runner import BenchmarkRunner
from upryaga.types import Problem, Solution, TokenUsage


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


def test_benchmark_result_summary():
    results = [
        ProblemResult(
            question="Q1",
            correct=True,
            answer="4",
            ground_truth="4",
            iterations=1,
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        ),
        ProblemResult(
            question="Q2",
            correct=False,
            answer="5",
            ground_truth="6",
            iterations=3,
            usage=TokenUsage(input_tokens=200, output_tokens=100),
        ),
    ]
    br = BenchmarkResult(dataset="gsm8k", results=results)
    summary = br.summary()
    assert "1/2" in summary
    assert "50.0%" in summary


def test_benchmark_result_empty():
    br = BenchmarkResult(dataset="gsm8k", results=[])
    summary = br.summary()
    assert "0/0" in summary


class FakeHarnessForBenchmark:
    async def solve(self, problem: Problem) -> Solution:
        gt = problem.metadata.get("ground_truth", "0")
        return Solution(answer=str(gt), reasoning=f"The answer is {gt}")


@pytest.mark.asyncio
async def test_runner_with_fake_harness():
    from upryaga.verifier import MathVerifier

    problems = [
        Problem(question="What is 2+2?", metadata={"ground_truth": "4"}),
        Problem(question="What is 3+3?", metadata={"ground_truth": "6"}),
    ]

    harness = FakeHarnessForBenchmark()
    verifier = MathVerifier()
    runner = BenchmarkRunner(harness=harness, verifier=verifier)
    result = await runner.run_problems(problems)

    assert len(result.results) == 2
    assert all(r.correct for r in result.results)
