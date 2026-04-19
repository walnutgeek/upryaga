# src/upryaga/harness.py
from __future__ import annotations

from textwrap import dedent

from upryaga.model import ClaudeModel
from upryaga.protocols import Critic, Memory, Reasoner, Verifier
from upryaga.types import Experience, Problem, ReasoningContext, Solution


class Harness:
    """
    Orchestrates the Propose-Critique-Refine-Verify reasoning loop.
    """

    reasoner: Reasoner
    critic: Critic
    memory: Memory
    verifier: Verifier | None
    max_iterations: int
    reflection_model: ClaudeModel | None

    def __init__(
        self,
        reasoner: Reasoner,
        critic: Critic,
        memory: Memory,
        verifier: Verifier | None = None,
        max_iterations: int = 3,
        reflection_model: ClaudeModel | None = None,
    ):
        self.reasoner = reasoner
        self.critic = critic
        self.memory = memory
        self.verifier = verifier
        self.max_iterations = max_iterations
        self.reflection_model = reflection_model

    async def solve(self, problem: Problem) -> Solution:
        # Retrieve relevant past experiences
        memories = await self.memory.retrieve(problem)
        context = ReasoningContext(memories=memories)

        solution: Solution | None = None

        for _ in range(self.max_iterations):
            solution = await self.reasoner.reason(problem, context)
            critique = await self.critic.critique(problem, solution)

            if critique.is_satisfactory:
                break

            context.prior_critiques.append(critique)

        assert solution is not None

        # Verify and store experience if verifier is configured
        if self.verifier and "ground_truth" in problem.metadata:
            verification = self.verifier.verify(solution, problem.metadata["ground_truth"])
            reflection = None
            if not verification.correct and self.reflection_model:
                reflection = await self._generate_reflection(problem, solution)

            experience = Experience(
                problem=problem,
                solution=solution,
                correct=verification.correct,
                iterations=len(context.prior_critiques) + 1,
                reflection=reflection,
            )
            await self.memory.store(experience)

        return solution

    async def _generate_reflection(self, problem: Problem, solution: Solution) -> str:
        assert self.reflection_model is not None
        prompt = dedent(f"""
            The following solution to a math problem was incorrect.

            Problem: {problem.question}
            Expected answer: {problem.metadata.get("ground_truth", "unknown")}
            Given answer: {solution.answer}
            Reasoning: {solution.reasoning}

            Write a brief reflection (2-3 sentences) on what went wrong
            and what approach should be tried instead. Be specific.
        """).strip()

        response = await self.reflection_model.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return response.content
