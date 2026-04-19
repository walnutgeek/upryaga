# Upryaga Reasoning Harness Framework — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pip-installable Python library that runs a Propose-Critique-Refine-Verify reasoning loop around Anthropic Claude, with Reflexion-style memory and benchmark evaluation against GSM8K and MATH.

**Architecture:** Pluggable component system — Reasoner, Critic, Memory, Verifier components connected through Python Protocols. A Harness orchestrates the loop. A BenchmarkRunner evaluates harness configurations against math datasets. ClaudeModel wraps the Anthropic API with token tracking.

**Tech Stack:** Python 3.11+, uv, hatchling, anthropic SDK, pydantic, datasets (HuggingFace), scikit-learn, pytest, ruff, basedpyright

**Reference project:** `/Users/sergeyk/w/lythonic` — copy project scaffolding patterns (pyproject.toml, Makefile, devtools/lint.py, .github/workflows/, .claude/skills/do_release/)

---

## File Map

| File | Responsibility |
|------|---------------|
| `pyproject.toml` | Package metadata, dependencies, tool config |
| `Makefile` | Dev workflow shortcuts (install, lint, test, build) |
| `.python-version` | Pin Python 3.11 |
| `.gitignore` | Standard Python gitignore |
| `devtools/lint.py` | Lint runner: codespell + ruff + basedpyright |
| `.github/workflows/ci.yml` | CI matrix: Python 3.11-3.13, ubuntu/macos/windows |
| `.github/workflows/publish.yml` | PyPI publish on GitHub release |
| `.claude/skills/do_release/SKILL.md` | Release preparation skill |
| `src/upryaga/__init__.py` | Package root, exports Harness |
| `src/upryaga/types.py` | Pydantic data models: Problem, Solution, Critique, Experience, etc. |
| `src/upryaga/protocols.py` | Protocol definitions: Reasoner, Critic, Memory, Verifier |
| `src/upryaga/model.py` | ClaudeModel: Anthropic API wrapper with token tracking |
| `src/upryaga/reasoner.py` | ClaudeReasoner implementation |
| `src/upryaga/critic.py` | ClaudeCritic implementation |
| `src/upryaga/memory.py` | ReflexionMemory: file-based TF-IDF memory |
| `src/upryaga/verifier.py` | MathVerifier: deterministic answer checking |
| `src/upryaga/harness.py` | Harness: main reasoning loop orchestrator |
| `src/upryaga/benchmark/__init__.py` | Benchmark subpackage |
| `src/upryaga/benchmark/datasets.py` | Dataset loaders for GSM8K and MATH |
| `src/upryaga/benchmark/metrics.py` | BenchmarkResult and summary metrics |
| `src/upryaga/benchmark/runner.py` | BenchmarkRunner |
| `tests/test_types.py` | Tests for data models |
| `tests/test_model.py` | Tests for ClaudeModel |
| `tests/test_verifier.py` | Tests for MathVerifier |
| `tests/test_memory.py` | Tests for ReflexionMemory |
| `tests/test_harness.py` | Tests for Harness loop |
| `tests/test_benchmark.py` | Tests for BenchmarkRunner + datasets |
| `examples/gsm8k_reflexion.py` | End-to-end usage example |

**Note on structure:** The spec shows a `components/` subdirectory. Flattened here to keep imports simple (`from upryaga.reasoner import ClaudeReasoner` vs `from upryaga.components.reasoner import ClaudeReasoner`). The protocols and types are small enough to live at the package root.

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`, `Makefile`, `.python-version`, `.gitignore`, `devtools/lint.py`
- Create: `.github/workflows/ci.yml`, `.github/workflows/publish.yml`
- Create: `.claude/skills/do_release/SKILL.md`
- Create: `src/upryaga/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

Adapt from `/Users/sergeyk/w/lythonic/pyproject.toml`. Key changes: package name is `upryaga`, dependencies are `anthropic`, `pydantic`, `datasets`, `scikit-learn`. No script entry points yet.

```python
# pyproject.toml content — see lythonic for full structure
# [project]
# name = "upryaga"
# description = "Reasoning harness framework for Anthropic Claude"
# requires-python = ">=3.11,<4.0"
# dependencies = ["anthropic", "pydantic", "datasets", "scikit-learn"]
#
# [build-system]
# requires = ["hatchling", "uv-dynamic-versioning"]
# build-backend = "hatchling.build"
#
# [tool.hatch.build.targets.wheel]
# packages = ["src/upryaga"]
```

Copy the full `pyproject.toml` from lythonic, replacing:
- `name` → `"upryaga"`
- `description` → `"Reasoning harness framework for Anthropic Claude"`
- `project.urls.Repository` → `"https://github.com/walnutgeek/upryaga"`
- `dependencies` → `["anthropic", "pydantic", "datasets", "scikit-learn"]`
- `tool.hatch.build.targets.wheel.packages` → `["src/upryaga"]`
- Remove `project.scripts` section (no CLI yet)
- Remove lythonic-specific imports from `tool.basedpyright.include` if present
- Keep all dev dependencies, ruff config, pytest config, basedpyright config as-is
- In `testpaths`, keep `["src", "tests"]`

- [ ] **Step 2: Create supporting files**

Copy from lythonic:
- `.python-version` → contents: `3.11`
- `.gitignore` → copy as-is from lythonic
- `Makefile` → copy as-is from lythonic
- `devtools/lint.py` → copy as-is from lythonic

- [ ] **Step 3: Create GitHub Actions workflows**

Copy from lythonic:
- `.github/workflows/ci.yml` → copy as-is
- `.github/workflows/publish.yml` → copy as-is

- [ ] **Step 4: Create do_release skill**

Copy `.claude/skills/do_release/SKILL.md` from lythonic, replacing all occurrences of `lythonic` with `upryaga` and `walnutgeek/lythonic` with `walnutgeek/upryaga`.

- [ ] **Step 5: Create package init**

```python
# src/upryaga/__init__.py
from __future__ import annotations
```

- [ ] **Step 6: Install and verify**

Run:
```bash
uv sync --all-extras
uv run python -c "import upryaga; print('ok')"
```
Expected: prints `ok`

- [ ] **Step 7: Run lint**

Run: `make lint`
Expected: passes with zero errors

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml Makefile .python-version .gitignore devtools/ .github/ .claude/ src/upryaga/__init__.py
git commit -m "feat: project scaffolding — uv, hatchling, CI, linting"
```

---

### Task 2: Data Types (Pydantic Models)

**Files:**
- Create: `src/upryaga/types.py`
- Create: `tests/test_types.py`

- [ ] **Step 1: Write tests for data types**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'upryaga.types'`

- [ ] **Step 3: Implement data types**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_types.py -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/types.py tests/test_types.py
git commit -m "feat: pydantic data models — Problem, Solution, Critique, Experience, etc."
```

---

### Task 3: Protocols

**Files:**
- Create: `src/upryaga/protocols.py`

- [ ] **Step 1: Write protocols**

```python
# src/upryaga/protocols.py
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from upryaga.types import Critique, Experience, Problem, ReasoningContext, Solution, VerificationResult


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
```

- [ ] **Step 2: Verify import works**

Run: `uv run python -c "from upryaga.protocols import Reasoner, Critic, Memory, Verifier; print('ok')"`
Expected: prints `ok`

- [ ] **Step 3: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 4: Commit**

```bash
git add src/upryaga/protocols.py
git commit -m "feat: protocol definitions — Reasoner, Critic, Memory, Verifier"
```

---

### Task 4: ClaudeModel (API Wrapper)

**Files:**
- Create: `src/upryaga/model.py`
- Create: `tests/test_model.py`

- [ ] **Step 1: Write tests for ClaudeModel**

These tests mock the Anthropic client so no API key is needed.

```python
# tests/test_model.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from upryaga.model import ClaudeModel
from upryaga.types import TokenUsage


@pytest.fixture
def model():
    with patch("upryaga.model.anthropic.AsyncAnthropic"):
        return ClaudeModel(model="claude-sonnet-4-6", max_tokens=1024)


def test_model_init(model: ClaudeModel):
    assert model.model == "claude-sonnet-4-6"
    assert model.max_tokens == 1024
    assert model.total_usage == TokenUsage()


def test_token_usage_accumulates():
    usage = TokenUsage()
    usage2 = TokenUsage(input_tokens=100, output_tokens=50)
    total = usage + usage2
    assert total.input_tokens == 100


@pytest.mark.asyncio
async def test_generate(model: ClaudeModel):
    mock_response = MagicMock()
    mock_response.content = [MagicMock(type="text", text="Hello world")]
    mock_response.usage.input_tokens = 10
    mock_response.usage.output_tokens = 5
    mock_response.usage.cache_read_input_tokens = 0
    mock_response.usage.cache_creation_input_tokens = 0
    model.client.messages.create = AsyncMock(return_value=mock_response)

    response = await model.generate(
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert response.content == "Hello world"
    assert response.thinking is None
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 5
    assert model.total_usage.input_tokens == 10


@pytest.mark.asyncio
async def test_generate_with_thinking(model: ClaudeModel):
    mock_response = MagicMock()
    mock_response.content = [
        MagicMock(type="thinking", thinking="Let me think..."),
        MagicMock(type="text", text="The answer is 4"),
    ]
    mock_response.usage.input_tokens = 20
    mock_response.usage.output_tokens = 30
    mock_response.usage.cache_read_input_tokens = 0
    mock_response.usage.cache_creation_input_tokens = 0
    model.client.messages.create = AsyncMock(return_value=mock_response)

    response = await model.generate_with_thinking(
        messages=[{"role": "user", "content": "What is 2+2?"}],
        budget_tokens=4096,
    )

    assert response.content == "The answer is 4"
    assert response.thinking == "Let me think..."
    assert model.total_usage.input_tokens == 20
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_model.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'upryaga.model'`

- [ ] **Step 3: Implement ClaudeModel**

```python
# src/upryaga/model.py
from __future__ import annotations

from typing import Any

import anthropic

from upryaga.types import ModelResponse, TokenUsage


class ClaudeModel:
    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 4096):
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.total_usage = TokenUsage()

    def _extract_usage(self, response: Any) -> TokenUsage:
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
        )
        self.total_usage = self.total_usage + usage
        return usage

    def _extract_content(self, response: Any) -> tuple[str, str | None]:
        text = ""
        thinking = None
        for block in response.content:
            if block.type == "thinking":
                thinking = block.thinking
            elif block.type == "text":
                text = block.text
        return text, thinking

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
        temperature: float = 1.0,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system

        response = await self.client.messages.create(**kwargs)
        content, thinking = self._extract_content(response)
        usage = self._extract_usage(response)

        return ModelResponse(content=content, thinking=thinking, usage=usage)

    async def generate_with_thinking(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
        budget_tokens: int = 8192,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
            "temperature": 1.0,
        }
        if system:
            kwargs["system"] = system

        response = await self.client.messages.create(**kwargs)
        content, thinking = self._extract_content(response)
        usage = self._extract_usage(response)

        return ModelResponse(content=content, thinking=thinking, usage=usage)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_model.py -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/model.py tests/test_model.py
git commit -m "feat: ClaudeModel — Anthropic API wrapper with token tracking"
```

---

### Task 5: MathVerifier

**Files:**
- Create: `src/upryaga/verifier.py`
- Create: `tests/test_verifier.py`

- [ ] **Step 1: Write tests for MathVerifier**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_verifier.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement MathVerifier**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_verifier.py -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/verifier.py tests/test_verifier.py
git commit -m "feat: MathVerifier — deterministic answer parsing and comparison"
```

---

### Task 6: ReflexionMemory

**Files:**
- Create: `src/upryaga/memory.py`
- Create: `tests/test_memory.py`

- [ ] **Step 1: Write tests for ReflexionMemory**

```python
# tests/test_memory.py
from __future__ import annotations

import pytest

from upryaga.memory import ReflexionMemory
from upryaga.types import Experience, Problem, Solution


def _make_experience(question: str, answer: str, correct: bool, reflection: str | None = None) -> Experience:
    return Experience(
        problem=Problem(question=question),
        solution=Solution(answer=answer, reasoning=f"Because {answer}"),
        correct=correct,
        iterations=1,
        reflection=reflection,
    )


@pytest.fixture
def memory(tmp_path):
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
async def test_persistence(tmp_path):
    path = str(tmp_path / "memory")
    mem1 = ReflexionMemory(path=path)
    exp = _make_experience("What is 2 + 2?", "4", True)
    await mem1.store(exp)

    mem2 = ReflexionMemory(path=path)
    results = await mem2.retrieve(Problem(question="What is 2 + 2?"))
    assert len(results) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_memory.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement ReflexionMemory**

```python
# src/upryaga/memory.py
from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from upryaga.types import Experience, Problem


class ReflexionMemory:
    """
    File-based episodic memory using TF-IDF similarity for retrieval.
    Prioritizes failure experiences with reflections over successes.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._experiences: list[Experience] = []
        self._load()

    def _storage_file(self) -> Path:
        return self.path / "experiences.jsonl"

    def _load(self) -> None:
        storage = self._storage_file()
        if not storage.exists():
            return
        for line in storage.read_text().splitlines():
            if line.strip():
                self._experiences.append(Experience.model_validate_json(line))

    async def store(self, experience: Experience) -> None:
        self._experiences.append(experience)
        with open(self._storage_file(), "a") as f:
            f.write(experience.model_dump_json() + "\n")

    async def retrieve(self, problem: Problem, k: int = 3) -> list[Experience]:
        if not self._experiences:
            return []

        corpus = [exp.problem.question for exp in self._experiences]
        corpus.append(problem.question)

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)

        query_vec = tfidf_matrix[-1]
        doc_vecs = tfidf_matrix[:-1]

        similarities = cosine_similarity(query_vec, doc_vecs).flatten()

        # Build scored list: boost failures with reflections
        scored: list[tuple[float, int]] = []
        for idx, sim in enumerate(similarities):
            exp = self._experiences[idx]
            boost = 1.5 if (not exp.correct and exp.reflection) else 1.0
            scored.append((sim * boost, idx))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for _, idx in scored[:k]:
            results.append(self._experiences[idx])

        return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_memory.py -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/memory.py tests/test_memory.py
git commit -m "feat: ReflexionMemory — file-based episodic memory with TF-IDF retrieval"
```

---

### Task 7: ClaudeReasoner

**Files:**
- Create: `src/upryaga/reasoner.py`

- [ ] **Step 1: Implement ClaudeReasoner**

```python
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
        parts = []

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
                return line[len("ANSWER:"):].strip()
        # Fallback: return last non-empty line
        for line in reversed(text.splitlines()):
            if line.strip():
                return line.strip()
        return text.strip()
```

- [ ] **Step 2: Verify import works**

Run: `uv run python -c "from upryaga.reasoner import ClaudeReasoner; print('ok')"`
Expected: prints `ok`

- [ ] **Step 3: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 4: Commit**

```bash
git add src/upryaga/reasoner.py
git commit -m "feat: ClaudeReasoner — LLM-based reasoning with memory context"
```

---

### Task 8: ClaudeCritic

**Files:**
- Create: `src/upryaga/critic.py`

- [ ] **Step 1: Implement ClaudeCritic**

```python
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
```

- [ ] **Step 2: Verify import works**

Run: `uv run python -c "from upryaga.critic import ClaudeCritic; print('ok')"`
Expected: prints `ok`

- [ ] **Step 3: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 4: Commit**

```bash
git add src/upryaga/critic.py
git commit -m "feat: ClaudeCritic — LLM-based solution evaluation with JSON output"
```

---

### Task 9: Harness (Main Loop)

**Files:**
- Create: `src/upryaga/harness.py`
- Create: `tests/test_harness.py`

- [ ] **Step 1: Write tests for Harness**

```python
# tests/test_harness.py
from __future__ import annotations

import pytest

from upryaga.harness import Harness
from upryaga.types import Critique, Experience, Problem, ReasoningContext, Solution


class FakeReasoner:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.call_count = 0

    async def reason(self, problem: Problem, context: ReasoningContext) -> Solution:
        answer = self.answers[min(self.call_count, len(self.answers) - 1)]
        self.call_count += 1
        return Solution(answer=answer, reasoning=f"Because {answer}")


class FakeCritic:
    def __init__(self, verdicts: list[bool]):
        self.verdicts = verdicts
        self.call_count = 0

    async def critique(self, problem: Problem, solution: Solution) -> Critique:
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

    async def retrieve(self, problem: Problem) -> list[Experience]:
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_harness.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement Harness**

```python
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

        for iteration in range(self.max_iterations):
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_harness.py -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/harness.py tests/test_harness.py
git commit -m "feat: Harness — main Propose-Critique-Refine-Verify reasoning loop"
```

---

### Task 10: Benchmark — Dataset Loaders

**Files:**
- Create: `src/upryaga/benchmark/__init__.py`
- Create: `src/upryaga/benchmark/datasets.py`
- Create: `tests/test_benchmark.py`

- [ ] **Step 1: Write tests for dataset loaders**

```python
# tests/test_benchmark.py
from __future__ import annotations

import pytest

from upryaga.benchmark.datasets import load_dataset_problems


@pytest.mark.slow
def test_load_gsm8k():
    problems = load_dataset_problems("gsm8k", split="test", limit=5)
    assert len(problems) == 5
    for p in problems:
        assert p.question
        assert "ground_truth" in p.metadata


@pytest.mark.slow
def test_load_math():
    problems = load_dataset_problems("math", split="test", limit=5)
    assert len(problems) == 5
    for p in problems:
        assert p.question
        assert "ground_truth" in p.metadata
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_benchmark.py -v -m slow`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement dataset loaders**

```python
# src/upryaga/benchmark/__init__.py
from __future__ import annotations

# src/upryaga/benchmark/datasets.py
from __future__ import annotations

import re

from datasets import load_dataset

from upryaga.types import Problem


def load_dataset_problems(name: str, split: str = "test", limit: int | None = None) -> list[Problem]:
    if name == "gsm8k":
        return _load_gsm8k(split, limit)
    elif name == "math":
        return _load_math(split, limit)
    else:
        raise ValueError(f"Unknown dataset: {name}. Supported: gsm8k, math")


def _load_gsm8k(split: str, limit: int | None) -> list[Problem]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    problems = []
    for row in ds:
        # GSM8K answer format: "#### <number>"
        answer_text = row["answer"]
        match = re.search(r"####\s*(.+)", answer_text)
        ground_truth = match.group(1).strip() if match else answer_text.strip()

        problems.append(Problem(
            question=row["question"],
            metadata={
                "ground_truth": ground_truth,
                "dataset": "gsm8k",
                "full_answer": answer_text,
            },
        ))
        if limit and len(problems) >= limit:
            break
    return problems


def _load_math(split: str, limit: int | None) -> list[Problem]:
    ds = load_dataset("hendrycks/competition_math", split=split)
    problems = []
    for row in ds:
        # MATH answer is in \boxed{...}
        solution_text = row["solution"]
        match = re.search(r"\\boxed\{([^}]+)\}", solution_text)
        ground_truth = match.group(1).strip() if match else solution_text.strip()

        problems.append(Problem(
            question=row["problem"],
            metadata={
                "ground_truth": ground_truth,
                "dataset": "math",
                "level": row.get("level", ""),
                "type": row.get("type", ""),
                "full_solution": solution_text,
            },
        ))
        if limit and len(problems) >= limit:
            break
    return problems
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_benchmark.py -v -m slow`
Expected: PASS (requires internet to download datasets on first run)

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/benchmark/ tests/test_benchmark.py
git commit -m "feat: dataset loaders for GSM8K and MATH benchmarks"
```

---

### Task 11: Benchmark — Metrics and Runner

**Files:**
- Create: `src/upryaga/benchmark/metrics.py`
- Create: `src/upryaga/benchmark/runner.py`
- Modify: `tests/test_benchmark.py` (add runner tests)

- [ ] **Step 1: Write tests for metrics and runner**

Append to `tests/test_benchmark.py`:

```python
from upryaga.benchmark.metrics import BenchmarkResult, ProblemResult
from upryaga.benchmark.runner import BenchmarkRunner
from upryaga.types import Solution, TokenUsage


def test_benchmark_result_summary():
    results = [
        ProblemResult(
            question="Q1",
            correct=True,
            answer="4",
            ground_truth="4",
            iterations=1,
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        ),
        ProblemResult(
            question="Q2",
            correct=False,
            answer="5",
            ground_truth="6",
            iterations=3,
            usage=TokenUsage(input_tokens=200, output_tokens=100),
        ),
    ]
    br = BenchmarkResult(dataset="gsm8k", results=results)
    summary = br.summary()
    assert "1/2" in summary
    assert "50.0%" in summary


def test_benchmark_result_empty():
    br = BenchmarkResult(dataset="gsm8k", results=[])
    summary = br.summary()
    assert "0/0" in summary


class FakeHarnessForBenchmark:
    async def solve(self, problem):
        # Always returns the ground truth
        gt = problem.metadata.get("ground_truth", "0")
        return Solution(answer=gt, reasoning=f"The answer is {gt}")


@pytest.mark.asyncio
async def test_runner_with_fake_harness():
    from upryaga.benchmark.datasets import load_dataset_problems
    from upryaga.verifier import MathVerifier

    problems = [
        Problem(question="What is 2+2?", metadata={"ground_truth": "4"}),
        Problem(question="What is 3+3?", metadata={"ground_truth": "6"}),
    ]

    harness = FakeHarnessForBenchmark()
    verifier = MathVerifier()
    runner = BenchmarkRunner(harness=harness, verifier=verifier)
    result = await runner.run_problems(problems)

    assert len(result.results) == 2
    assert all(r.correct for r in result.results)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_benchmark.py::test_benchmark_result_summary -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement metrics**

```python
# src/upryaga/benchmark/metrics.py
from __future__ import annotations

from pydantic import BaseModel, Field

from upryaga.types import TokenUsage


class ProblemResult(BaseModel):
    question: str
    correct: bool
    answer: str
    ground_truth: str
    iterations: int
    usage: TokenUsage = Field(default_factory=TokenUsage)
    reasoning: str = ""


class BenchmarkResult(BaseModel):
    dataset: str
    results: list[ProblemResult] = Field(default_factory=list)

    def summary(self) -> str:
        total = len(self.results)
        correct = sum(1 for r in self.results if r.correct)
        pct = (correct / total * 100) if total > 0 else 0

        total_usage = TokenUsage()
        for r in self.results:
            total_usage = total_usage + r.usage

        avg_iterations = (
            sum(r.iterations for r in self.results) / total if total > 0 else 0
        )
        avg_tokens = (
            (total_usage.input_tokens + total_usage.output_tokens) / total
            if total > 0
            else 0
        )
        cost = total_usage.cost()

        lines = [
            f"Dataset: {self.dataset}",
            f"Accuracy: {correct}/{total} ({pct:.1f}%)",
            f"Avg iterations: {avg_iterations:.1f}",
            f"Avg tokens/problem: {avg_tokens:,.0f}",
            f"Total cost: ${cost:.2f}",
        ]
        return "\n".join(lines)
```

- [ ] **Step 4: Implement runner**

```python
# src/upryaga/benchmark/runner.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from upryaga.benchmark.datasets import load_dataset_problems
from upryaga.benchmark.metrics import BenchmarkResult, ProblemResult
from upryaga.protocols import Verifier
from upryaga.types import Problem, TokenUsage


class BenchmarkRunner:
    def __init__(self, harness: Any, verifier: Verifier | None = None):
        self.harness = harness
        self.verifier = verifier

    async def run(
        self,
        dataset: str,
        split: str = "test",
        limit: int | None = None,
        output_path: str | None = None,
    ) -> BenchmarkResult:
        problems = load_dataset_problems(dataset, split=split, limit=limit)
        result = await self.run_problems(problems, dataset_name=dataset)

        if output_path:
            Path(output_path).write_text(
                result.model_dump_json(indent=2)
            )

        return result

    async def run_problems(
        self,
        problems: list[Problem],
        dataset_name: str = "custom",
    ) -> BenchmarkResult:
        results: list[ProblemResult] = []

        for i, problem in enumerate(problems):
            solution = await self.harness.solve(problem)
            ground_truth = problem.metadata.get("ground_truth", "")

            correct = False
            if self.verifier and ground_truth:
                verification = self.verifier.verify(solution, ground_truth)
                correct = verification.correct

            # Try to get token usage from harness model if available
            usage = TokenUsage()

            results.append(ProblemResult(
                question=problem.question,
                correct=correct,
                answer=solution.answer,
                ground_truth=ground_truth,
                iterations=1,
                usage=usage,
                reasoning=solution.reasoning,
            ))

        return BenchmarkResult(dataset=dataset_name, results=results)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_benchmark.py -v -m "not slow"`
Expected: all non-slow tests PASS

- [ ] **Step 6: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 7: Commit**

```bash
git add src/upryaga/benchmark/metrics.py src/upryaga/benchmark/runner.py tests/test_benchmark.py
git commit -m "feat: BenchmarkRunner with metrics and summary reporting"
```

---

### Task 12: Package Exports and Example

**Files:**
- Modify: `src/upryaga/__init__.py`
- Create: `examples/gsm8k_reflexion.py`

- [ ] **Step 1: Update package init with exports**

```python
# src/upryaga/__init__.py
from __future__ import annotations

from upryaga.harness import Harness
from upryaga.types import (
    Critique,
    Experience,
    ModelResponse,
    Problem,
    ReasoningContext,
    Solution,
    TokenUsage,
    VerificationResult,
)

__all__ = [
    "Harness",
    "Critique",
    "Experience",
    "ModelResponse",
    "Problem",
    "ReasoningContext",
    "Solution",
    "TokenUsage",
    "VerificationResult",
]
```

- [ ] **Step 2: Create example script**

```python
# examples/gsm8k_reflexion.py
"""
End-to-end example: run the upryaga harness on GSM8K problems with
Reflexion-style memory.

Usage:
    uv run python examples/gsm8k_reflexion.py [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio

from upryaga import Harness, Problem
from upryaga.benchmark.runner import BenchmarkRunner
from upryaga.critic import ClaudeCritic
from upryaga.memory import ReflexionMemory
from upryaga.model import ClaudeModel
from upryaga.reasoner import ClaudeReasoner
from upryaga.verifier import MathVerifier


async def main(limit: int = 10) -> None:
    harness = Harness(
        reasoner=ClaudeReasoner(model="claude-sonnet-4-6"),
        critic=ClaudeCritic(model="claude-haiku-4-5-20251001"),
        memory=ReflexionMemory(path="./memory"),
        verifier=MathVerifier(),
        max_iterations=3,
        reflection_model=ClaudeModel(model="claude-haiku-4-5-20251001", max_tokens=1024),
    )

    runner = BenchmarkRunner(harness=harness, verifier=MathVerifier())
    results = await runner.run(
        "gsm8k",
        split="test",
        limit=limit,
        output_path="./results.json",
    )
    print(results.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run upryaga on GSM8K")
    parser.add_argument("--limit", type=int, default=10, help="Number of problems")
    args = parser.parse_args()
    asyncio.run(main(limit=args.limit))
```

- [ ] **Step 3: Verify import chain works**

Run: `uv run python -c "from upryaga import Harness, Problem, Solution; print('ok')"`
Expected: prints `ok`

- [ ] **Step 4: Run full test suite**

Run: `uv run pytest -m "not slow" -v`
Expected: all tests PASS

- [ ] **Step 5: Run lint**

Run: `make lint`
Expected: passes

- [ ] **Step 6: Commit**

```bash
git add src/upryaga/__init__.py examples/
git commit -m "feat: package exports and GSM8K example script"
```
