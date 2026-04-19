# src/upryaga/critic.py
from __future__ import annotations

import json
from textwrap import dedent

from upryaga.model import ClaudeModel
from upryaga.types import Critique, Problem, Solution

CRITIC_SYSTEM_PROMPT = dedent("""
    You are a mathematical reasoning critic. Your job is to evaluate a
    proposed solution to a math problem.

    Analyze the solution for:
    1. Logical errors in reasoning steps
    2. Arithmetic mistakes
    3. Missing steps or unjustified leaps
    4. Whether the final answer follows from the reasoning

    Respond in JSON format:
    {
        "is_satisfactory": true/false,
        "feedback": "your detailed feedback",
        "confidence": 0.0 to 1.0
    }

    Be rigorous but fair. If the reasoning and answer are correct, mark as
    satisfactory. If you find errors, explain them clearly so the solver
    can fix them on the next attempt.
""").strip()


class ClaudeCritic:
    claude: ClaudeModel

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        max_tokens: int = 2048,
    ):
        self.claude = ClaudeModel(model=model, max_tokens=max_tokens)

    async def critique(self, problem: Problem, solution: Solution) -> Critique:
        user_content = dedent(f"""
            Problem: {problem.question}

            Proposed solution:
            {solution.reasoning}

            Final answer: {solution.answer}
        """).strip()

        messages = [{"role": "user", "content": user_content}]

        response = await self.claude.generate(
            messages=messages,
            system=CRITIC_SYSTEM_PROMPT,
            temperature=0.1,
        )

        return self._parse_critique(response.content)

    def _parse_critique(self, text: str) -> Critique:
        # Try to parse JSON from the response
        try:
            # Handle markdown code blocks
            cleaned = text.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                # Remove first and last lines (```json and ```)
                cleaned = "\n".join(lines[1:-1])

            data = json.loads(cleaned)
            return Critique(
                is_satisfactory=bool(data.get("is_satisfactory", False)),
                feedback=str(data.get("feedback", "")),
                confidence=float(data.get("confidence", 0.5)),
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback: treat as unsatisfactory with the raw text as feedback
            return Critique(
                is_satisfactory=False,
                feedback=text,
                confidence=0.5,
            )
