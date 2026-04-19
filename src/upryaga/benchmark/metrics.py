# src/upryaga/benchmark/metrics.py
from __future__ import annotations

from pydantic import BaseModel, Field

from upryaga.types import TokenUsage


class ProblemResult(BaseModel):
    question: str
    correct: bool
    answer: str
    ground_truth: str
    iterations: int
    usage: TokenUsage = Field(default_factory=TokenUsage)
    reasoning: str = ""


class BenchmarkResult(BaseModel):
    dataset: str
    results: list[ProblemResult] = Field(default_factory=list)

    def summary(self) -> str:
        total = len(self.results)
        correct = sum(1 for r in self.results if r.correct)
        pct = (correct / total * 100) if total > 0 else 0

        total_usage = TokenUsage()
        for r in self.results:
            total_usage = total_usage + r.usage

        avg_iterations = sum(r.iterations for r in self.results) / total if total > 0 else 0
        avg_tokens = (
            (total_usage.input_tokens + total_usage.output_tokens) / total if total > 0 else 0
        )
        cost = total_usage.cost()

        lines = [
            f"Dataset: {self.dataset}",
            f"Accuracy: {correct}/{total} ({pct:.1f}%)",
            f"Avg iterations: {avg_iterations:.1f}",
            f"Avg tokens/problem: {avg_tokens:,.0f}",
            f"Total cost: ${cost:.2f}",
        ]
        return "\n".join(lines)
