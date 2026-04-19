# src/upryaga/benchmark/runner.py
from __future__ import annotations

from pathlib import Path
from typing import Any

from upryaga.benchmark.datasets import load_dataset_problems
from upryaga.benchmark.metrics import BenchmarkResult, ProblemResult
from upryaga.protocols import Verifier
from upryaga.types import Problem, TokenUsage


class BenchmarkRunner:
    harness: Any
    verifier: Verifier | None

    def __init__(self, harness: Any, verifier: Verifier | None = None):
        self.harness = harness
        self.verifier = verifier

    async def run(
        self,
        dataset: str,
        split: str = "test",
        limit: int | None = None,
        output_path: str | None = None,
    ) -> BenchmarkResult:
        problems = load_dataset_problems(dataset, split=split, limit=limit)
        result = await self.run_problems(problems, dataset_name=dataset)

        if output_path:
            Path(output_path).write_text(result.model_dump_json(indent=2))

        return result

    async def run_problems(
        self,
        problems: list[Problem],
        dataset_name: str = "custom",
    ) -> BenchmarkResult:
        results: list[ProblemResult] = []

        for problem in problems:
            solution = await self.harness.solve(problem)
            ground_truth = problem.metadata.get("ground_truth", "")

            correct = False
            if self.verifier and ground_truth:
                verification = self.verifier.verify(solution, ground_truth)
                correct = verification.correct

            usage = TokenUsage()

            results.append(
                ProblemResult(
                    question=problem.question,
                    correct=correct,
                    answer=solution.answer,
                    ground_truth=str(ground_truth),
                    iterations=1,
                    usage=usage,
                    reasoning=solution.reasoning,
                )
            )

        return BenchmarkResult(dataset=dataset_name, results=results)
