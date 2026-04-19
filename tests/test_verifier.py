# tests/test_verifier.py
from __future__ import annotations

from upryaga.types import Solution
from upryaga.verifier import MathVerifier


def test_exact_integer_match():
    v = MathVerifier()
    sol = Solution(answer="42", reasoning="The answer is 42")
    result = v.verify(sol, ground_truth="42")
    assert result.correct is True
    assert result.parsed_answer == 42.0


def test_integer_mismatch():
    v = MathVerifier()
    sol = Solution(answer="43", reasoning="The answer is 43")
    result = v.verify(sol, ground_truth="42")
    assert result.correct is False


def test_float_equivalence():
    v = MathVerifier()
    sol = Solution(answer="0.5", reasoning="1/2 = 0.5")
    result = v.verify(sol, ground_truth="1/2")
    assert result.correct is True


def test_fraction_match():
    v = MathVerifier()
    sol = Solution(answer="1/2", reasoning="The answer is 1/2")
    result = v.verify(sol, ground_truth="0.5")
    assert result.correct is True


def test_answer_extraction_from_text():
    v = MathVerifier()
    sol = Solution(
        answer="After careful calculation, the answer is 42.",
        reasoning="Step by step...",
    )
    result = v.verify(sol, ground_truth="42")
    assert result.correct is True


def test_boxed_answer_extraction():
    v = MathVerifier()
    sol = Solution(
        answer="Therefore \\boxed{42}",
        reasoning="Working...",
    )
    result = v.verify(sol, ground_truth="42")
    assert result.correct is True


def test_negative_number():
    v = MathVerifier()
    sol = Solution(answer="-7", reasoning="The answer is -7")
    result = v.verify(sol, ground_truth="-7")
    assert result.correct is True


def test_unparseable_answer():
    v = MathVerifier()
    sol = Solution(answer="I don't know", reasoning="No idea")
    result = v.verify(sol, ground_truth="42")
    assert result.correct is False
    assert result.parsed_answer is None


def test_close_float():
    v = MathVerifier()
    sol = Solution(answer="3.14159", reasoning="Pi")
    result = v.verify(sol, ground_truth="3.14159265")
    assert result.correct is True


def test_comma_separated_number():
    v = MathVerifier()
    sol = Solution(answer="1,234", reasoning="One thousand two hundred thirty four")
    result = v.verify(sol, ground_truth="1234")
    assert result.correct is True
