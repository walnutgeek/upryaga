# tests/test_types.py
from __future__ import annotations

from upryaga.types import (
    Critique,
    Experience,
    Problem,
    ReasoningContext,
    Solution,
    TokenUsage,
    VerificationResult,
)


def test_problem_basic():
    p = Problem(question="What is 2 + 2?")
    assert p.question == "What is 2 + 2?"
    assert p.metadata == {}


def test_problem_with_metadata():
    p = Problem(
        question="What is 2 + 2?",
        metadata={"domain": "math", "ground_truth": "4"},
    )
    assert p.metadata["ground_truth"] == "4"


def test_solution():
    s = Solution(answer="4", reasoning="2 + 2 = 4")
    assert s.answer == "4"
    assert s.thinking is None


def test_solution_with_thinking():
    s = Solution(answer="4", reasoning="2 + 2 = 4", thinking="Let me think...")
    assert s.thinking == "Let me think..."


def test_critique_satisfactory():
    c = Critique(is_satisfactory=True, feedback="Correct", confidence=0.95)
    assert c.is_satisfactory is True
    assert c.confidence == 0.95


def test_critique_unsatisfactory():
    c = Critique(is_satisfactory=False, feedback="Wrong approach", confidence=0.8)
    assert c.is_satisfactory is False


def test_verification_result():
    v = VerificationResult(correct=True, parsed_answer="4")
    assert v.correct is True


def test_experience_without_reflection():
    p = Problem(question="What is 2 + 2?")
    s = Solution(answer="4", reasoning="2 + 2 = 4")
    e = Experience(problem=p, solution=s, correct=True, iterations=1)
    assert e.reflection is None


def test_experience_with_reflection():
    p = Problem(question="What is 13 * 17?")
    s = Solution(answer="200", reasoning="13 * 17 ~ 200")
    e = Experience(
        problem=p,
        solution=s,
        correct=False,
        iterations=2,
        reflection="I estimated instead of computing exactly. 13*17 = 221.",
    )
    assert e.reflection is not None
    assert e.correct is False


def test_reasoning_context_empty():
    ctx = ReasoningContext()
    assert ctx.memories == []
    assert ctx.prior_critiques == []


def test_reasoning_context_with_data():
    c = Critique(is_satisfactory=False, feedback="Try again", confidence=0.5)
    ctx = ReasoningContext(prior_critiques=[c])
    assert len(ctx.prior_critiques) == 1


def test_token_usage_add():
    a = TokenUsage(input_tokens=100, output_tokens=50)
    b = TokenUsage(input_tokens=200, output_tokens=100)
    total = a + b
    assert total.input_tokens == 300
    assert total.output_tokens == 150


def test_token_usage_cost():
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = usage.cost()
    assert cost > 0
