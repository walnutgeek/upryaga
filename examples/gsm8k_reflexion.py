# examples/gsm8k_reflexion.py
"""
End-to-end example: run the upryaga harness on GSM8K problems with
Reflexion-style memory.

Usage:
    uv run python examples/gsm8k_reflexion.py [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio

from upryaga import Harness, Problem
from upryaga.benchmark.runner import BenchmarkRunner
from upryaga.critic import ClaudeCritic
from upryaga.memory import ReflexionMemory
from upryaga.model import ClaudeModel
from upryaga.reasoner import ClaudeReasoner
from upryaga.verifier import MathVerifier


async def main(limit: int = 10) -> None:
    harness = Harness(
        reasoner=ClaudeReasoner(model="claude-sonnet-4-6"),
        critic=ClaudeCritic(model="claude-haiku-4-5-20251001"),
        memory=ReflexionMemory(path="./memory"),
        verifier=MathVerifier(),
        max_iterations=3,
        reflection_model=ClaudeModel(model="claude-haiku-4-5-20251001", max_tokens=1024),
    )

    runner = BenchmarkRunner(harness=harness, verifier=MathVerifier())
    results = await runner.run(
        "gsm8k",
        split="test",
        limit=limit,
        output_path="./results.json",
    )
    print(results.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run upryaga on GSM8K")
    parser.add_argument("--limit", type=int, default=10, help="Number of problems")
    args = parser.parse_args()
    asyncio.run(main(limit=args.limit))
