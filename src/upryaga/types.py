# src/upryaga/types.py
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Problem(BaseModel):
    question: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Solution(BaseModel):
    answer: str
    reasoning: str
    thinking: str | None = None


class Critique(BaseModel):
    is_satisfactory: bool
    feedback: str
    confidence: float = Field(ge=0.0, le=1.0)


class VerificationResult(BaseModel):
    correct: bool
    parsed_answer: Any = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
        )

    def cost(self, input_price: float = 3.0, output_price: float = 15.0) -> float:
        """
        Estimate cost in USD. Default prices are per million tokens for
        Claude Sonnet. Adjust for other models.
        """
        return (
            self.input_tokens * input_price / 1_000_000
            + self.output_tokens * output_price / 1_000_000
        )


class Experience(BaseModel):
    problem: Problem
    solution: Solution
    correct: bool
    iterations: int
    reflection: str | None = None


class ReasoningContext(BaseModel):
    memories: list[Experience] = Field(default_factory=list)
    prior_critiques: list[Critique] = Field(default_factory=list)


class ModelResponse(BaseModel):
    content: str
    thinking: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
