# src/upryaga/protocols.py
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from upryaga.types import (
    Critique,
    Experience,
    Problem,
    ReasoningContext,
    Solution,
    VerificationResult,
)


@runtime_checkable
class Reasoner(Protocol):
    async def reason(self, problem: Problem, context: ReasoningContext) -> Solution: ...


@runtime_checkable
class Critic(Protocol):
    async def critique(self, problem: Problem, solution: Solution) -> Critique: ...


@runtime_checkable
class Memory(Protocol):
    async def retrieve(self, problem: Problem) -> list[Experience]: ...
    async def store(self, experience: Experience) -> None: ...


@runtime_checkable
class Verifier(Protocol):
    def verify(self, solution: Solution, ground_truth: Any) -> VerificationResult: ...
