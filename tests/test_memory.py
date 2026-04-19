# tests/test_memory.py
from __future__ import annotations

from pathlib import Path

import pytest

from upryaga.memory import ReflexionMemory
from upryaga.types import Experience, Problem, Solution


def _make_experience(
    question: str, answer: str, correct: bool, reflection: str | None = None
) -> Experience:
    return Experience(
        problem=Problem(question=question),
        solution=Solution(answer=answer, reasoning=f"Because {answer}"),
        correct=correct,
        iterations=1,
        reflection=reflection,
    )


@pytest.fixture
def memory(tmp_path: Path) -> ReflexionMemory:
    return ReflexionMemory(path=str(tmp_path / "memory"))


@pytest.mark.asyncio
async def test_store_and_retrieve(memory: ReflexionMemory):
    exp = _make_experience("What is 2 + 2?", "4", True)
    await memory.store(exp)

    results = await memory.retrieve(Problem(question="What is 3 + 3?"))
    assert len(results) == 1
    assert results[0].problem.question == "What is 2 + 2?"


@pytest.mark.asyncio
async def test_empty_memory_returns_empty(memory: ReflexionMemory):
    results = await memory.retrieve(Problem(question="What is 2 + 2?"))
    assert results == []


@pytest.mark.asyncio
async def test_failures_prioritized(memory: ReflexionMemory):
    success = _make_experience("What is 2 + 2?", "4", True)
    failure = _make_experience(
        "What is 2 + 2?",
        "5",
        False,
        reflection="I added wrong",
    )
    await memory.store(success)
    await memory.store(failure)

    results = await memory.retrieve(Problem(question="What is 3 + 3?"))
    # Failure with reflection should come first
    assert len(results) == 2
    assert results[0].correct is False


@pytest.mark.asyncio
async def test_top_k_limit(memory: ReflexionMemory):
    for i in range(10):
        exp = _make_experience(f"What is {i} + {i}?", str(i * 2), True)
        await memory.store(exp)

    results = await memory.retrieve(Problem(question="What is 5 + 5?"), k=3)
    assert len(results) == 3


@pytest.mark.asyncio
async def test_persistence(tmp_path: Path):
    path = str(tmp_path / "memory")
    mem1 = ReflexionMemory(path=path)
    exp = _make_experience("What is 2 + 2?", "4", True)
    await mem1.store(exp)

    mem2 = ReflexionMemory(path=path)
    results = await mem2.retrieve(Problem(question="What is 2 + 2?"))
    assert len(results) == 1
