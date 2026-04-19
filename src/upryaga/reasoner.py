# src/upryaga/reasoner.py
from __future__ import annotations

from textwrap import dedent

from upryaga.model import ClaudeModel
from upryaga.types import Problem, ReasoningContext, Solution

REASONER_SYSTEM_PROMPT = dedent("""
    You are a precise mathematical reasoning agent. Solve the given problem
    step by step, showing your work clearly.

    Rules:
    - Think through each step carefully before proceeding
    - Show all intermediate calculations
    - State your final answer clearly at the end
    - Format your final answer as: ANSWER: <your answer>
""").strip()


class ClaudeReasoner:
    claude: ClaudeModel
    use_thinking: bool
    thinking_budget: int

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 4096,
        use_thinking: bool = False,
        thinking_budget: int = 8192,
    ):
        self.claude = ClaudeModel(model=model, max_tokens=max_tokens)
        self.use_thinking = use_thinking
        self.thinking_budget = thinking_budget

    async def reason(self, problem: Problem, context: ReasoningContext) -> Solution:
        user_content = self._build_prompt(problem, context)
        messages = [{"role": "user", "content": user_content}]

        if self.use_thinking:
            response = await self.claude.generate_with_thinking(
                messages=messages,
                system=REASONER_SYSTEM_PROMPT,
                budget_tokens=self.thinking_budget,
            )
        else:
            response = await self.claude.generate(
                messages=messages,
                system=REASONER_SYSTEM_PROMPT,
                temperature=0.2,
            )

        answer = self._extract_answer(response.content)

        return Solution(
            answer=answer,
            reasoning=response.content,
            thinking=response.thinking,
        )

    def _build_prompt(self, problem: Problem, context: ReasoningContext) -> str:
        parts: list[str] = []

        if context.memories:
            parts.append("Relevant past experiences:")
            for mem in context.memories:
                status = "correct" if mem.correct else "incorrect"
                parts.append(f"- Problem: {mem.problem.question}")
                parts.append(f"  Answer: {mem.solution.answer} ({status})")
                if mem.reflection:
                    parts.append(f"  Lesson: {mem.reflection}")
            parts.append("")

        if context.prior_critiques:
            parts.append("Previous attempts and feedback:")
            for critique in context.prior_critiques:
                parts.append(f"- Feedback: {critique.feedback}")
            parts.append("")

        parts.append(f"Problem: {problem.question}")

        return "\n".join(parts)

    def _extract_answer(self, text: str) -> str:
        # Look for "ANSWER: <answer>" pattern
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.upper().startswith("ANSWER:"):
                return line[len("ANSWER:") :].strip()
        # Fallback: return last non-empty line
        for line in reversed(text.splitlines()):
            if line.strip():
                return line.strip()
        return text.strip()
