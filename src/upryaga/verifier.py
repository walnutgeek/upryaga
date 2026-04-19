# src/upryaga/verifier.py
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from upryaga.types import Solution, VerificationResult


class MathVerifier:
    """
    Deterministic math answer verifier. Parses numeric answers from model
    output and compares to ground truth with tolerance for representation
    differences (fractions, floats, commas, boxed notation).
    """

    rel_tol: float

    def __init__(self, rel_tol: float = 1e-4):
        self.rel_tol = rel_tol

    def verify(self, solution: Solution, ground_truth: Any) -> VerificationResult:
        parsed = self._parse_number(str(solution.answer))
        expected = self._parse_number(str(ground_truth))

        if parsed is None:
            return VerificationResult(correct=False, parsed_answer=None)
        if expected is None:
            return VerificationResult(correct=False, parsed_answer=parsed)

        correct = self._numbers_equal(parsed, expected)
        return VerificationResult(correct=correct, parsed_answer=parsed)

    def _parse_number(self, text: str) -> float | None:
        text = text.strip()

        # Try extracting from \boxed{...}
        boxed = re.search(r"\\boxed\{([^}]+)\}", text)
        if boxed:
            text = boxed.group(1).strip()

        # Try the last number in the text as a fallback
        candidates = [text]

        # Also try extracting the last number-like substring
        numbers_in_text = re.findall(r"-?\d[\d,]*\.?\d*(?:/\d+)?", text)
        if numbers_in_text:
            candidates.append(numbers_in_text[-1])

        for candidate in candidates:
            result = self._try_parse(candidate)
            if result is not None:
                return result

        return None

    def _try_parse(self, text: str) -> float | None:
        text = text.strip().rstrip(".")
        # Remove commas from numbers like 1,234
        text = text.replace(",", "")

        # Try as fraction (e.g., "1/2")
        if "/" in text:
            try:
                return float(Fraction(text))
            except (ValueError, ZeroDivisionError):
                pass

        # Try as float
        try:
            return float(text)
        except ValueError:
            return None

    def _numbers_equal(self, a: float, b: float) -> bool:
        if a == b:
            return True
        if b == 0:
            return abs(a) < self.rel_tol
        return abs(a - b) / max(abs(a), abs(b)) < self.rel_tol
