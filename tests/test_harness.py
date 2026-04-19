# tests/test_harness.py
from __future__ import annotations

import pytest

from upryaga.harness import Harness
from upryaga.types import Critique, Experience, Problem, ReasoningContext, Solution


class FakeReasoner:
    answers: list[str]
    call_count: int

    def __init__(self, answers: list[str]):
        self.answers = answers
        self.call_count = 0

    async def reason(self, problem: Problem, context: ReasoningContext) -> Solution:  # pyright: ignore[reportUnusedParameter]
        answer = self.answers[min(self.call_count, len(self.answers) - 1)]
        self.call_count += 1
        return Solution(answer=answer, reasoning=f"Because {answer}")


class FakeCritic:
    verdicts: list[bool]
    call_count: int

    def __init__(self, verdicts: list[bool]):
        self.verdicts = verdicts
        self.call_count = 0

    async def critique(self, problem: Problem, solution: Solution) -> Critique:  # pyright: ignore[reportUnusedParameter]
        verdict = self.verdicts[min(self.call_count, len(self.verdicts) - 1)]
        self.call_count += 1
        return Critique(
            is_satisfactory=verdict,
            feedback="Looks good" if verdict else "Try again",
            confidence=0.9 if verdict else 0.3,
        )


class FakeMemory:
    def __init__(self):
        self.stored: list[Experience] = []

    async def retrieve(self, problem: Problem) -> list[Experience]:  # pyright: ignore[reportUnusedParameter]
        return []

    async def store(self, experience: Experience) -> None:
        self.stored.append(experience)


@pytest.mark.asyncio
async def test_harness_single_iteration():
    reasoner = FakeReasoner(answers=["42"])
    critic = FakeCritic(verdicts=[True])
    memory = FakeMemory()

    harness = Harness(
        reasoner=reasoner,
        critic=critic,
        memory=memory,
        max_iterations=3,
    )

    solution = await harness.solve(Problem(question="What is 6 * 7?"))
    assert solution.answer == "42"
    assert reasoner.call_count == 1
    assert critic.call_count == 1


@pytest.mark.asyncio
async def test_harness_iterates_on_critique():
    reasoner = FakeReasoner(answers=["wrong", "still wrong", "42"])
    critic = FakeCritic(verdicts=[False, False, True])
    memory = FakeMemory()

    harness = Harness(
        reasoner=reasoner,
        critic=critic,
        memory=memory,
        max_iterations=3,
    )

    solution = await harness.solve(Problem(question="What is 6 * 7?"))
    assert solution.answer == "42"
    assert reasoner.call_count == 3
    assert critic.call_count == 3


@pytest.mark.asyncio
async def test_harness_stops_at_max_iterations():
    reasoner = FakeReasoner(answers=["wrong"])
    critic = FakeCritic(verdicts=[False])
    memory = FakeMemory()

    harness = Harness(
        reasoner=reasoner,
        critic=critic,
        memory=memory,
        max_iterations=2,
    )

    solution = await harness.solve(Problem(question="Impossible?"))
    assert solution.answer == "wrong"
    assert reasoner.call_count == 2
    assert critic.call_count == 2


@pytest.mark.asyncio
async def test_harness_stores_experience():
    reasoner = FakeReasoner(answers=["42"])
    critic = FakeCritic(verdicts=[True])
    memory = FakeMemory()

    harness = Harness(
        reasoner=reasoner,
        critic=critic,
        memory=memory,
        max_iterations=3,
    )

    problem = Problem(
        question="What is 6 * 7?",
        metadata={"ground_truth": "42"},
    )
    await harness.solve(problem)

    assert len(memory.stored) == 0  # No verifier, no storage by default


@pytest.mark.asyncio
async def test_harness_with_verifier():
    from upryaga.verifier import MathVerifier

    reasoner = FakeReasoner(answers=["42"])
    critic = FakeCritic(verdicts=[True])
    memory = FakeMemory()
    verifier = MathVerifier()

    harness = Harness(
        reasoner=reasoner,
        critic=critic,
        memory=memory,
        verifier=verifier,
        max_iterations=3,
    )

    problem = Problem(
        question="What is 6 * 7?",
        metadata={"ground_truth": "42"},
    )
    solution = await harness.solve(problem)
    assert solution.answer == "42"
    assert len(memory.stored) == 1
    assert memory.stored[0].correct is True
